"""Evaluate fixed single-model offsets on the frozen Task 10 models."""

import argparse
from pathlib import Path

import torch
import numpy as np

from experiments.alpha.replay import load_base
from experiments.alpha.weight_roles.run import REGISTRATION, ShiftedModel, source_cases
from experiments.baselines.paired_benchmark.search import run_search
from experiments.baselines.paired_benchmark.training import invert_model
from experiments.baselines.round2_followups.common import ROOT, execute, finish_search, read
from experiments.shared.solver_policy import apply_solver_policy


PROTOCOL = Path(__file__).with_name("protocol.json")


def local_proposal(agent, target, seed, steps):
    inverse = invert_model(agent.model, target, seed * 100 + agent.agent_id, starts=1, steps=steps)
    if inverse["X"] is None:
        return dict(agent_id=agent.agent_id, inverse=inverse, residual=None)
    prediction = agent.api_predict(np.asarray(inverse["X"]))[0]
    residual = float(abs(prediction - target))
    return dict(agent_id=agent.agent_id, inverse=inverse, residual=residual if np.isfinite(residual) else None)


def evaluate(job):
    index, seed, source, artifact, spec = job
    server, _, loaded = load_base(source, "reference_clean", seed)
    agents = server.trusted_agents
    if loaded != artifact or [a.agent_id for a in agents] != [1, 2, 20]:
        raise ValueError("Unexpected model or member binding")
    steps = spec["inversion"]["steps"]
    models = [a.model for a in agents]
    before = np.column_stack([a.api_predict(server.test_X) for a in agents])
    if not np.isfinite(before).all() or len(server.test_y) != 20:
        raise ValueError("Invalid blind panel")
    owner = index % len(agents)
    offsets = []
    for bias in spec["offsets"]:
        for rank, agent in enumerate(agents):
            agent.model = ShiftedModel(models[rank], bias) if rank == owner else models[rank]
        blind = np.column_stack([a.api_predict(server.test_X) for a in agents])
        observed = np.zeros(len(agents))
        observed[owner] = bias
        if np.max(abs(blind - before - observed)) > 2e-6:
            raise ValueError("API offset differs from protocol")
        mse = np.mean((blind-server.test_y[:, None])**2, axis=0)
        # Also audit zero-target inversions of rejected owners, and record the additional diagnostic cost.
        gate = [local_proposal(a, 0, seed, steps) for a in agents]
        qualified = [float(err) <= .1 and g["residual"] is not None and g["residual"] <= .1
                     for err, g in zip(mse, gate)]
        quality = 1 / (mse + 1e-5)
        quality /= quality.sum()
        uniform = np.full(len(agents), 1 / len(agents))
        conditions = []
        for target in spec["targets"]:
            proposals = [local_proposal(a, target, seed, steps) for a in agents]
            server.I_list = [p["inverse"]["X"] for p in proposals]
            server.target_T = target
            apply_solver_policy(server, "float32_slsqp_v1")
            rows = {}
            for label, weights in [("U", uniform), ("Q", quality)]:
                if any(point is None for point in server.I_list):
                    rows[label] = dict(status="invalid_proposal", truth_error=None,
                                       model_queries=0, panel_evaluations=0, alpha=weights)
                else:
                    server.alphas = weights.tolist()
                    rows[label] = dict(finish_search(server, "best_of", spec["search"]["panels"], target, run_search),
                                       alpha=weights)
            conditions.append(dict(target=target, proposals=proposals, rows=rows, anchors=server.I_list))
        offsets.append(dict(bias=bias, owner_id=agents[owner].agent_id, mse=mse, blind=blind,
                            qualification=gate, qualified=qualified, targets=conditions,
                            qualification_mse_pass=(mse <= .1),
                            blind_requests=len(agents), blind_samples=blind.size))
    return dict(seed=seed, dimension=2, ids=[a.agent_id for a in agents],
                source_artifact=str(artifact.relative_to(ROOT)), baseline_blind=before, blind_y=server.test_y,
                baseline_blind_requests=len(agents), baseline_blind_samples=before.size, offsets=offsets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    cases = source_cases(a.smoke)
    spec = read(PROTOCOL)
    jobs = [(f"seed{seed}", (i, seed, source, artifact, spec))
            for i, (seed, source, artifact, _) in enumerate(cases)]
    paths = [REGISTRATION]
    for _, _, artifact, shared in cases:
        paths.extend([artifact / "local_models.pt", shared])
    code = [Path(__file__), ROOT/"experiments/alpha/weight_roles/run.py",
            ROOT/"experiments/alpha/replay.py", ROOT/"experiments/alpha/compare_initializations.py",
            ROOT/"experiments/baselines/nonzero_subspace/run.py"]
    execute(a.output_dir, PROTOCOL, "small_shifts", jobs, evaluate, paths, code, a.workers, a.resume, a.smoke)


if __name__ == "__main__":
    main()
