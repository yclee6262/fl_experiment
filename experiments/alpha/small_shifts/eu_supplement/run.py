"""Bind the original trial archive and run only its EU supplement."""

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from types import SimpleNamespace

import torch
import numpy as np
import scipy

from experiments.alpha.methods.initial_alpha_methods import initial_alpha
from experiments.alpha.methods.unified_alpha_methods import CachedAgent
from experiments.alpha.replay import load_base
from experiments.alpha.weight_roles.run import ShiftedModel, source_cases
from experiments.baselines.nonzero_subspace.run import h
from experiments.baselines.paired_benchmark.run import sha
from experiments.baselines.paired_benchmark.search import run_search
from experiments.baselines.round2_followups.analyze import comparison, small_shifts
from experiments.baselines.round2_followups.common import ROOT, atomic_json, execute, finish_search, read
from experiments.shared.solver_policy import apply_solver_policy

PROTOCOL = Path(__file__).with_name("protocol.json")
HOST = "core/host_server.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hashes(bindings):
    for path, checksum in bindings.items():
        require(sha(ROOT / path) == checksum, f"Source changed: {path}")


def host_binding(manifest):
    """Verify that the sole core change is the unused explicit warm start."""
    original = subprocess.check_output(["git", "show", f'{manifest["git_head"]}:{HOST}'])
    require(hashlib.sha256(original).hexdigest() == manifest["code"][HOST], "Archived solver hash mismatch")
    historical = ast.parse(original)
    active = ast.parse((ROOT / HOST).read_bytes())
    host = next(node for node in active.body if isinstance(node, ast.ClassDef) and node.name == "HostServer")
    coefficient = next(node for node in host.body if isinstance(node, ast.FunctionDef)
                       and node.name == "_solve_subspace_bfgs")
    argument = coefficient.args.args.pop()
    default = coefficient.args.defaults.pop()
    require(argument.arg == "initial_coefficients" and isinstance(default, ast.Constant)
            and default.value is None, "Unexpected warm-start signature")
    position = next(i for i, item in enumerate(coefficient.body)
                    if isinstance(item, ast.If) and ast.unparse(item.test) == "initial_coefficients is not None")
    coefficient.body[position] = coefficient.body[position].orelse[0]
    require(ast.dump(active) == ast.dump(historical), "Changes beyond the unused warm-start branch")


def paired_archives(spec):
    source = ROOT / spec["original_run"]
    manifest_file = source / "manifest.json"
    require(sha(manifest_file) == spec["original_manifest_sha256"], "Original manifest changed")
    manifest = read(manifest_file)
    require(manifest["status"] == "complete" and not manifest["smoke"]
            and manifest["protocol_sha256"] == spec["original_protocol_sha256"], "Original run is not the complete registered batch")
    require(set(manifest["jobs"]) == set(manifest["completed"]) and len(manifest["jobs"]) == 90,
            "Incomplete roster")
    runtime = [platform.python_version(), np.__version__, scipy.__version__, torch.__version__, platform.platform()]
    require(runtime == [manifest["environment"][key] for key in ("python", "numpy", "scipy", "torch", "platform")],
            f"Runtime differs from original: {runtime}")
    verify_hashes(manifest["sources"])
    verify_hashes({path: digest for path, digest in manifest["code"].items() if path != HOST})
    host_binding(manifest)
    inputs = {str(manifest_file.relative_to(ROOT)): sha(manifest_file), **manifest["sources"]}
    original_analysis = ROOT / spec["original_analysis"]
    acceptance = read(original_analysis / "acceptance.json")
    require(acceptance["source_manifest_sha256"] == spec["original_manifest_sha256"],
            "Original analysis manifest binding differs")
    original_analyzer = Path(small_shifts.__code__.co_filename).resolve()
    require(sha(original_analyzer) == acceptance["code_sha256"], "Original analysis implementation differs")
    inputs[str((original_analysis / "acceptance.json").relative_to(ROOT))] = sha(original_analysis / "acceptance.json")
    inputs.update({str((original_analysis / path).relative_to(ROOT)): checksum
                   for path, checksum in acceptance["results_sha256"].items()})
    for name, checksum in manifest["completed"].items():
        inputs[str((source / f"{name}.json").relative_to(ROOT))] = checksum
    verify_hashes(inputs)
    return source, manifest, inputs


def archive_arm(arm, target, anchors, weights):
    require(arm["status"] == "valid" and arm["method"] == "best_of"
            and arm["panel_budget"] == 400 and arm["per_engine_budget"] == 200, "Original arm is not valid best-of")
    require(np.allclose(weights, arm["alpha"], rtol=0, atol=1e-14), "Original weight mismatch")
    require(arm["truth_error"] == abs(h(arm["X"]) - target), "Saved truth differs")
    first_panels = {}
    for branch in ("coefficient", "custom"):
        event = next(e for e in arm["events"] if e["engine"] == branch and e.get("counted"))
        expected = np.full(len(weights), 1 / len(weights)) @ anchors if branch == "coefficient" else anchors.mean(axis=0)
        require(np.allclose(event["X"], expected, rtol=0, atol=1e-15), "Saved solver start differs")
        first_panels[branch] = {key: event[key] for key in ("X", "wire_X", "predictions")}
    return first_panels


def cache_only(_):
    raise RuntimeError("Initializer requested values outside the saved blind panel")


def eu_weights(ids, x, labels, blind, mse, anchors, target):
    stash = [CachedAgent(SimpleNamespace(agent_id=ident, api_predict=cache_only), x, blind[:, i])
             for i, ident in enumerate(ids)]
    eu, audit = initial_alpha("ensemble_shrink", stash, mse, x, labels, anchors, target)
    u = np.full(len(ids), 1 / len(ids))
    q = 1 / (mse + 1e-5)
    q /= q.sum()
    success = not audit["fallback_reason"]
    e = np.asarray(audit["raw_scores"]) if success else q
    for value in (u, q, e, eu):
        require(np.all(np.isfinite(value)) and np.all(value >= 0) and abs(value.sum() - 1) <= 1e-12,
                "Invalid simplex weight vector")
    require(np.all(eu >= 0.5 / len(ids) - 1e-12) and np.all(eu <= 0.5 + 0.5 / len(ids) + 1e-12),
            "EU weight bound violated")
    if success:
        require(np.allclose(eu, 0.5 * (e + u), rtol=0, atol=1e-12), "EU blend differs")
    else:
        require(np.array_equal(eu, u), "Unexpected formal EU fallback")
    return dict(U=u, Q=q, E=e, EU=eu), audit


def preflight(output, spec):
    source, manifest, inputs = paired_archives(spec)
    cases, prep = [], []
    qualified = Counter()
    costs = []
    for index, (seed, base, artifact, shared) in enumerate(source_cases(False)):
        name = manifest["jobs"][index]
        case = read(source / f"{name}.json")
        item = next(row for row in map(json.loads, shared.read_text().splitlines()) if row["seed"] == seed)
        require(name == f"seed{seed}" and case["seed"] == seed and case["dimension"] == 2
                and case["source_artifact"] == str(artifact.relative_to(ROOT))
                and case["ids"] == item["coalition_ids"] == [1, 2, 20]
                and case["blind_y"] == item["blind_test_y"], f"Source binding differs for {seed}")
        x = np.asarray(item["blind_test_X"], dtype=float)
        labels = np.asarray(case["blind_y"], dtype=float)
        conditions = []
        require(len(case["offsets"]) == len(spec["offsets"]), "Offset count changed")
        for offset, block in zip(spec["offsets"], case["offsets"]):
            owner = index % len(case["ids"])
            require(block["bias"] == offset and block["owner_id"] == case["ids"][owner], "Offset binding differs")
            blind = np.asarray(block["blind"], dtype=np.float32)
            shifted = np.asarray(case["baseline_blind"], dtype=np.float32)
            shifted[:, owner] += np.float32(offset)
            require(blind.shape == (20, 3) and x.shape == (20, 2) and np.isfinite(blind).all()
                    and np.array_equal(blind, shifted), "Saved blind panel or float32 shift differs")
            mse = ((blind - labels[:, None]) ** 2).mean(axis=0)
            require(np.allclose(mse, block["mse"], rtol=0, atol=1e-15)
                    and ((mse <= 0.1).tolist() == block["qualification_mse_pass"]), "MSE gate differs")
            eligible = [err <= 0.1 and gate["residual"] is not None and gate["residual"] <= 0.1
                        for err, gate in zip(mse, block["qualification"])]
            require(eligible == block["qualified"], "Qualification flags differ")
            qualified[offset] += all(eligible)
            require([t["target"] for t in block["targets"]] == spec["targets"], "Unexpected targets")
            first = block["targets"][0]
            weights, audit = eu_weights(case["ids"], x, labels, blind, mse, first["anchors"], first["target"])
            require(not audit["fallback_reason"], "An ensemble fit failed; preflight cannot verify pure E/EU blend")
            for task in block["targets"]:
                anchors = np.asarray(task["anchors"], float)
                require(anchors.shape == (3, 2) and np.isfinite(anchors).all() and np.max(np.abs(anchors)) <= 1
                        and task["anchors"] == [p["inverse"]["X"] for p in task["proposals"]]
                        and [p["agent_id"] for p in task["proposals"]] == case["ids"], "Anchor binding differs")
                starts = [archive_arm(task["rows"][method], task["target"], anchors, weights[method]) for method in ("U", "Q")]
                require(starts[0] == starts[1], "U and Q first-panel inputs or responses differ")
                require(all(task["rows"][m]["transmitted_bytes"] == task["rows"][m]["model_queries"] * 12
                            for m in ("U", "Q")), "Unexpected original numerical payload")
                costs.extend(task["rows"][m]["seconds"] for m in ("U", "Q"))
            conditions.append(dict(offset=offset, eligible=all(eligible), owner_id=block["owner_id"],
                                   weights=weights, eu_audit=audit,
                                   ensemble_mse={m: float(np.mean((blind.astype(float) @ w - labels) ** 2))
                                                 for m, w in weights.items()}))
        prep.append(dict(seed=seed, base=str(base.relative_to(ROOT)), artifact=case["source_artifact"],
                         offsets=conditions))
        cases.append(case)
    require([qualified[b] for b in spec["offsets"]] == spec["qualified_counts"], "Qualified count changed")
    original_csv = ROOT / spec["original_analysis"] / "comparisons.csv"
    with original_csv.open() as handle:
        original = {(float(x["bias"]), float(x["target"]), x["population"]): x for x in csv.DictReader(handle)}
    comparisons, _, _, _ = small_shifts(cases)
    stats = manifest["protocol"]["analysis"]
    require(all(stats[key] == spec["analysis"][key] for key in ("replicates", "seed")), "Bootstrap setting changed")
    reproduced = []
    for (bias, target, population, _), pairs in sorted(comparisons.items()):
        actual = comparison(pairs, 6, stats)
        saved = original[bias, target, population]
        require(all(value == float(saved[key]) for key, value in actual.items()), "Original Q-U analysis does not reproduce")
        reproduced.append(dict(bias=bias, target=target, population=population, **actual))
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "preflight.json", dict(
        protocol=spec, protocol_sha256=sha(PROTOCOL), sources=inputs, cases=prep,
        qualified_counts=qualified, original_comparisons=reproduced, new_model_queries=0,
        expected_searches=540, qualified_searches=502, diagnostic_extra=38,
        original_mean_seconds_per_search=float(np.mean(costs)),
        estimated_serial_search_seconds=float(np.mean(costs) * 540),
        hard_caps=dict(panels=216000, model_queries=648000, search_numeric_bytes=7776000),
        ensemble_fits=270, ensemble_failures=0, bootstrap_expected_per_extreme_tail=200000 * 0.025 / 18))
    print("Preflight passed: 540 archived paired tasks, 502 qualified, 38 diagnostic-only, all 12 original intervals exact.")


def evaluate(job):
    prepared, source_file = job
    case = read(source_file)
    server, _, artifact = load_base(ROOT / prepared["base"], "reference_clean", case["seed"])
    require(artifact == ROOT / prepared["artifact"]
            and [agent.agent_id for agent in server.trusted_agents] == case["ids"], "Loaded model binding differs")
    models = [agent.model for agent in server.trusted_agents]
    blocks = []
    for saved, prep in zip(case["offsets"], prepared["offsets"]):
        for index, agent in enumerate(server.trusted_agents):
            agent.model = (ShiftedModel(models[index], prep["offset"]) if agent.agent_id == prep["owner_id"] else models[index])
        searches = []
        for task in saved["targets"]:
            server.I_list = task["anchors"]
            server.target_T = task["target"]
            server.alphas = prep["weights"]["EU"]
            apply_solver_policy(server, "float32_slsqp_v1")
            start = time.perf_counter()
            row = finish_search(server, "best_of", 400, task["target"], run_search)
            row["elapsed_seconds"] = time.perf_counter() - start
            for branch in ("coefficient", "custom"):
                prior = next(e for e in task["rows"]["U"]["events"] if e["engine"] == branch and e.get("counted"))
                current = next((e for e in row["events"] if e["engine"] == branch and e.get("counted")), None)
                require(current is not None and all(prior[k] == current[k] for k in ("X", "wire_X", "predictions")),
                        f"Original model replies or start not reproduced at {case['seed']}, {prep['offset']}, {task['target']}, {branch}")
            searches.append(dict(target=task["target"], **row))
        blocks.append(dict(**prep, searches=searches))
    return dict(seed=case["seed"], ids=case["ids"], source_artifact=case["source_artifact"],
                original_case_sha256=sha(source_file), offsets=blocks)


def main():
    driver = argparse.ArgumentParser(description=__doc__)
    sub = driver.add_subparsers(dest="command", required=True)
    for command in ("preflight", "search"):
        args = sub.add_parser(command)
        args.add_argument("--output-dir", type=Path, required=True)
        if command == "search":
            args.add_argument("--workers", type=int, default=4)
            args.add_argument("--resume", action="store_true")
    args = driver.parse_args()
    spec = read(PROTOCOL)
    if args.command == "preflight":
        preflight(args.output_dir, spec)
        return
    preflight_path = args.output_dir / "preflight.json"
    saved = read(preflight_path)
    require(saved["protocol_sha256"] == sha(PROTOCOL), "Frozen spec changed after preflight")
    source, _, sources = paired_archives(spec)
    require(sources == saved["sources"], "Bindings changed after preflight")
    jobs = [(f"seed{case['seed']}", (case, source / f"seed{case['seed']}.json")) for case in saved["cases"]]
    code = [Path(__file__), ROOT / "experiments/alpha/replay.py", ROOT / "experiments/alpha/weight_roles/run.py"]
    execute(args.output_dir / "search", PROTOCOL, "rq2_small_offset_eu", jobs, evaluate,
            [preflight_path, *(ROOT / name for name in sources)], code, args.workers, args.resume, False)


if __name__ == "__main__":
    main()
