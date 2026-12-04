"""Run approved Round 2 paired decision extensions on frozen Task 8 models."""

import argparse
from contextlib import redirect_stdout
import io
import json
from itertools import product
from pathlib import Path

import torch
import numpy as np

from core.host_server import HostServer
from experiments.alpha.methods.unified_alpha_methods import initial_alpha
from experiments.baselines.nonzero_subspace.run import h
from experiments.baselines.paired_benchmark.run import Node, make_model, sha
from experiments.baselines.paired_benchmark.search import BudgetExhausted, PanelOracle, run_search
from experiments.baselines.paired_benchmark.training import invert_model, train_fedavg
from experiments.baselines.round2_followups.common import ROOT, execute, finish_search, read
from experiments.shared.solver_policy import apply_solver_policy

PROTOCOL = Path(__file__).with_name("protocol.json")
TASKS = {"stage0_off", "nonzero_full", "d10_initializers", "slsqp_steps"}


def configure(case, states, target):
    seed, dimension = case["seed"], case["dimension"]
    server = HostServer(target, dimension, test_seed=seed + 910000, n_test=20,
                        constraint_mode="box_constrained", coefficient_eps=1e-5)
    if not (np.array_equal(server.test_X, case["blind_X"])
            and np.array_equal(server.test_y, case["blind_y"])):
        raise ValueError("Frozen qualification panel mismatch")
    agents = [Node(i, state, dimension, seed * 100 + i, 500)
              for i, state in enumerate(states["local_states"], 1)]
    return server, agents


def rank_info(anchors):
    if not len(anchors):
        return dict(linear_rank=None, affine_rank=None)
    anchors = np.asarray(anchors)
    return dict(linear_rank=int(np.linalg.matrix_rank(anchors)),
                affine_rank=int(np.linalg.matrix_rank(anchors[1:] - anchors[0])) if len(anchors) > 1 else 0)


def qualification(server, agents, case, target, off, control):
    reports = {r["agent_id"]: r for r in case["qualified_reports"]}
    error = None
    try:
        with redirect_stdout(io.StringIO()):
            server.phase1_filter_agents(
                agents, mse_threshold=np.inf if off else control["mse"],
                budget_fraction=control["budget_fraction"], diversity_eta=control["diversity_eta"],
                enable_inverse_check=not off, inverse_target=target, inverse_steps=500,
                inverse_loss_threshold=control["inverse_absolute_error"])
    except ValueError as exc:
        if not str(exc).startswith("No agents"):
            raise
        error = str(exc)
    if len(server.phase1_report) != len(agents):
        raise ValueError("Qualification ledger is incomplete")
    raw_scores = [1 / (r["mse"] + 1e-5) for r in server.phase1_report]
    for row, raw_score in zip(server.phase1_report, raw_scores):
        original = reports[row["agent_id"]]
        if not (np.isclose(row["mse"], original["mse"], rtol=0, atol=1e-8)
                and row["bid"] == original["bid"]):
            raise ValueError("Stage 1 blind-quality information or bid changed")
        if off and not np.isclose(row["alpha_pre"], raw_score / sum(raw_scores), rtol=1e-13):
            raise ValueError("Stage 0-off Stage 1 raw quality score changed")
    ready = server.trusted_agents
    if off:
        for agent in ready:
            agent.infer_parameters_D(target, steps=500, n_features=case["dimension"])
    server.I_list = [a.inverse["X"] for a in ready]
    server.alphas = [1 / len(ready)] * len(ready) if ready else []
    valid = bool(ready) and all(p is not None for p in server.I_list)
    apply_solver_policy(server, "float32_slsqp_v1")
    ownership = [a.agent_id for a in ready]
    inverse = [dict(agent=a.agent_id, record=a.inverse) for a in agents if a.inverse is not None]
    samples = sum(a.remote_samples for a in agents)
    transmitted = 4 * (server.n_features + 1) * samples + 4 * server.n_features * len(inverse) + 8 * len(agents)
    return dict(status="valid" if valid else ("invalid_proposal" if ready else "no_coalition"),
                selection_error=error, selected_ids=ownership, source_selected_ids=case["selected_ids"],
                marked_selected=sum(i > 20 - round(20 * case["rho"]) for i in ownership),
                anchors=server.I_list, qualification=server.phase1_report, inversions=inverse,
                host_requests=sum(a.remote_calls for a in agents), host_samples=samples,
                preparation_payload_bytes=transmitted, **rank_info(server.I_list if valid else []))


def empty_row(method, status):
    return dict(method=method, X=None, status=status, truth_error=None, model_queries=0,
                requests=0, transmitted_bytes=0, panel_evaluations=0)


def saved_method(rows, method, budget):
    return next(r for r in rows if r["method"] == method and r["panel_budget"] == budget)


def coefficient_with_step(server, method, budget, eps):
    oracle = PanelOracle(server, budget, method)
    server.coefficient_eps = eps
    success = False
    try:
        result = server._solve_subspace_bfgs(np.asarray(server.I_list), oracle, history_metric=oracle)
        success = bool(result["success"])
        why = str(result["message"])
    except BudgetExhausted:
        why = "budget_exhausted"
    best = oracle.best
    return dict(method=method, X=best["X"] if best else None, loss=best["loss"] if best else None,
                optimizer_success=success, stop_reason=why, status="valid" if best else "no_valid_endpoint",
                panel_evaluations=oracle.panel_evaluations, model_queries=oracle.model_queries, events=oracle.events)


def evaluate(job):
    task, path, spec = job
    case, accepted = read(path / "case.json"), read(path / "completion.json")
    if not all(sha(path / file) == checksum for file, checksum in (
        ("case.json", accepted["case_sha256"]), ("results.jsonl", accepted["result_sha256"]),
        ("models.pt", case["models_sha256"]), ("data.npz", case["data_sha256"]))):
        raise ValueError(f"Frozen input checksum mismatch: {path.name}")
    saved = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    states = torch.load(path / "models.pt", map_location="cpu", weights_only=True)
    sub = spec[task]
    target = sub["target"]
    server, agents = configure(case, states, target)
    result = {key: case[key] for key in ("seed", "dimension", "rho")}
    result.update(target=target, rows={})
    if task in {"stage0_off", "nonzero_full"}:
        off = task == "stage0_off"
        prep = qualification(server, agents, case, target, off, spec["qualification"])
        result.update(prep)
        methods = ["best_of"] if off else sub["methods"][:-2]
        for method in methods:
            simple = method in {"anchor_mean", "origin", "best_anchor"}
            allowance = len(server.I_list) if method == "best_anchor" else 1 if simple else sub["panel_budget"]
            row = (finish_search(server, method, allowance, target, run_search)
                   if prep["status"] == "valid" else empty_row(method, prep["status"]))
            result["rows"][method] = row
        if off:
            result["rows"]["on"] = saved_method(saved, "best_of", 400)
            result["on_preparation_payload_bytes"] = case["qualification_payload_bytes"]
        else:
            ids = set(prep["selected_ids"])
            retrained = bool(ids) and ids != set(case["selected_ids"])
            result["matched_fedavg_retrained"] = retrained
            matched = states["fedavg_selected_state"] if ids else None
            if retrained:
                with np.load(path / "data.npz") as data:
                    records = [dict(agent_id=i, X=data["X"][i-1], observed_y=data["observed_y"][i-1])
                               for i in sorted(ids)]
                retrain = train_fedavg(records, case["seed"], states["initial_state"], epochs=30)
                matched = retrain["state"]
                result["matched_training_metrics"] = retrain["metrics"]
            for label, state, n in [("fedavg_all", states["fedavg_state"], 20), ("fedavg_selected", matched, len(ids))]:
                row = (invert_model(make_model(state, case["dimension"]), target, case["seed"] * 100 + 77,
                                    starts=5, steps=spec["inversion"]["steps"])
                       if state is not None else empty_row(label, "no_coalition"))
                row["truth_error"] = abs(h(row["X"]) - target) if row["X"] is not None else None
                row.update(method=label, training_communication_bytes=2 * n * 30 * case["parameter_scalars"] * 4,
                           model_queries=0, panel_evaluations=0, transmitted_bytes=0)
                result["rows"][label] = row
    else:
        ids = case["selected_ids"]
        server.trusted_agents = [agents[i-1] for i in ids]
        server.I_list, server.alphas = case["anchors"], case["alpha"]
        apply_solver_policy(server, "float32_slsqp_v1")
        result.update(selected_ids=ids, anchors=server.I_list, **rank_info(server.I_list))
        if task == "d10_initializers":
            predictions = np.column_stack([a.api_predict(server.test_X) for a in server.trusted_agents])
            mse = np.mean((predictions - server.test_y[:, None])**2, axis=0)
            reports = {r["agent_id"]: r["mse"] for r in case["qualified_reports"]}
            if not np.allclose(mse, [reports[i] for i in ids], rtol=0, atol=1e-8):
                raise ValueError("Initializer blind MSE differs from its frozen input")
            quality = 1 / (mse + 1e-5)
            quality /= quality.sum()
            ensemble, audit = initial_alpha("stacked_full", server.trusted_agents, mse, server.test_X,
                                            server.test_y, server.I_list, target, cached_blind_predictions=predictions)
            uniform = np.asarray(case["alpha"])
            result.update(mse=mse, blind_predictions=predictions, ensemble_audit=audit,
                          initialization_verification_requests=len(ids), initialization_verification_samples=20*len(ids))
            result["rows"]["U"] = dict(saved_method(saved, "best_of", 400), alpha=uniform, reused=True)
            for label, alpha in [("Q", quality), ("EU", (ensemble + uniform) / 2)]:
                server.alphas = alpha.tolist()
                result["rows"][label] = dict(finish_search(server, "best_of", sub["panel_budget"], target, run_search),
                                              alpha=alpha, reused=False)
        else:
            for eps in sub["eps"]:
                row = finish_search(server, "coefficient", sub["panel_budget"], target,
                                    lambda s, m, b: coefficient_with_step(s, m, b, eps))
                events = [event for event in row["events"] if event.get("loss") is not None]
                initial = events[0] if events else None
                row.update(eps=eps, initial_loss=initial["loss"] if initial else None,
                           objective_drop=initial["loss"]-row["loss"] if initial and row["X"] else None,
                           initial_distance=float(np.max(abs(np.asarray(row["X"])-initial["X"])))
                           if initial and row["X"] else None)
                if eps == sub["reference"]:
                    original = saved_method(saved, "coefficient", 200)
                    row["matched_frozen_eps"] = row["X"] == original["X"] and row["model_queries"] == original["model_queries"]
                result["rows"][f"{eps:g}"] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    spec = read(PROTOCOL)
    source = ROOT / spec["source"]
    if read(source / "manifest.json")["status"] != "complete" or not read(source / "acceptance.json")["passed"]:
        raise ValueError("Frozen paired benchmark has no valid acceptance record")
    sub = spec[a.task]
    seeds = range(spec["seeds"]["start_inclusive"], spec["seeds"]["stop_exclusive"])
    if a.task == "slsqp_steps":
        seeds = list(seeds)[:sub["seeds_per_cell"]]
    dims = [sub["dimension"]] if "dimension" in sub else spec["dimensions"]
    keys = [f"seed{s}_d{d}_rho{r:g}" for s, d, r in product(seeds, dims, sub.get("rhos", spec["rhos"]))]
    if a.smoke:
        keys = keys[:1]
    inputs = [source / f for f in ("manifest.json", "acceptance.json")]
    inputs.extend(source / key / name for key in keys
                  for name in ("case.json", "models.pt", "data.npz", "results.jsonl", "completion.json"))
    execute(a.output_dir, PROTOCOL, a.task, [(key, (a.task, source / key, spec)) for key in keys],
            evaluate, inputs, [Path(__file__), ROOT/"experiments/baselines/nonzero_subspace/run.py"],
            a.workers, a.resume, a.smoke)


if __name__ == "__main__":
    main()
