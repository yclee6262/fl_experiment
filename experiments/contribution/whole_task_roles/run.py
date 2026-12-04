"""Run the frozen fixed-branch pilot on original Task 8 model checkpoints."""

import argparse
import gzip
import json
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
import numpy as np
import scipy

from experiments.baselines.paired_benchmark.run import Node, sha
from experiments.baselines.round2_followups.common import ROOT, atomic_json, read
from experiments.contribution.whole_task_roles.method import assess_case
from experiments.contribution.whole_task_roles.report import summarize


PROTOCOL = Path(__file__).with_name("protocol.json")


def verified(path, checksum):
    if sha(path) != checksum:
        raise ValueError(f"Frozen source checksum mismatch: {path}")
    return path


def benchmark_inventory(source, audit):
    source_manifest = read(source / "manifest.json")
    if source_manifest["status"] != "complete" or not read(source / "acceptance.json")["passed"]:
        raise ValueError("Task 8 baseline did not pass acceptance")
    audit_meta = read(audit / "manifest.json")
    verified(source / "manifest.json", audit_meta["source_manifest_sha256"])
    verified(audit / "cases.json", audit_meta["cases_sha256"])
    direction = {row["case"]: row for row in read(audit / "cases.json")}
    inventory, bindings = {}, {}
    for path in sorted(source.glob("seed*")):
        archive = read(path / "completion.json")
        data = read(verified(path / "case.json", archive["case_sha256"]))
        rows_path = verified(path / "results.jsonl", archive["result_sha256"])
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        best = next(r for r in rows if r["method"] == "best_of" and r["panel_budget"] == 400)
        engine = best["chosen_engine"]
        if best["status"] != "valid" or engine not in ("coefficient", "custom"):
            raise ValueError(f"Invalid original delivery selection: {path.name}")
        branch = next(d for d in best["engine_details"] if d["method"] == engine)
        if branch["X"] != best["X"] or branch["loss"] != best["loss"]:
            raise ValueError("Baseline winner and archived delivery disagree")
        if best["per_engine_budget"] != 200 or branch["panel_budget"] != 200:
            raise ValueError("Unexpected original budget")
        if engine == "custom":
            audit_row = direction[path.name]
            if audit_row["endpoint"] != best["X"] or audit_row["trace_sha256"] != best["trace_sha256"]:
                raise ValueError(f"Direction source identity mismatch: {path.name}")
            if audit_row["endpoint_terminal_accepted"]:
                delivery = "direction_accepted"
            elif audit_row["first_source"] == "anchor_scoring":
                delivery = "direction_anchor"
            elif audit_row["first_source"] == "other_probe":
                delivery = "direction_probe"
            else:
                raise ValueError(f"Unhandled direction delivery class: {path.name}")
        else:
            delivery = "coefficient"
        inventory[path.name] = dict(key=path.name, seed=data["seed"], dimension=data["dimension"],
            rho=data["rho"], k=data["selected_count"], engine=engine, delivery=delivery,
            historical_winner_queries=branch["model_queries"], historical_dual_queries=best["model_queries"])
        bindings[path.name] = dict(case=data, delivery=best, branch=branch)
    if len(inventory) != 180 or sum(v["engine"]=="custom" for v in inventory.values()) != len(direction) or len(direction) != 34:
        raise ValueError("Unexpected Task 8 population")
    return list(inventory.values()), bindings


def select_cases(population, protocol):
    chosen = []
    for dimension in protocol["dimensions"]:
        for rho in protocol["rhos"]:
            block = sorted((r for r in population if (r["dimension"],r["rho"]) == (dimension,rho)),
                           key=lambda r: r["seed"])
            base = next(r for r in block if r["engine"] == "coefficient")
            directional = [r for r in block if r["engine"] == "custom"]
            first = directional[0]
            chosen.extend([dict(**base, selection="first_coefficient"), dict(**first, selection="first_direction")])
            extra = next((r for r in directional if r["delivery"] != first["delivery"]), None)
            if extra is not None:
                chosen.append(dict(**extra, selection="first_other_direction_category"))
    if len(chosen) > 12 or len({r["delivery"] for r in chosen}) != 4 or len({r["key"] for r in chosen}) != len(chosen):
        raise ValueError("Pilot cannot cover the four registered classes")
    return chosen


def evaluate(row, source, binding, protocol):
    started = perf_counter()
    path = source / row["key"]
    case, best, branch = (binding[k] for k in ("case","delivery","branch"))
    model_path = verified(path / "models.pt", case["models_sha256"])
    models = torch.load(model_path, weights_only=True, map_location="cpu")
    ids = case["selected_ids"]
    agents = [Node(i, models["local_states"][i-1], row["dimension"], row["seed"]*100+i, 500) for i in ids]
    path = verified(path / best["trace_path"], best["trace_sha256"])
    with gzip.open(path, "rt") as f:
        events = [r for r in json.load(f) if r["engine"] == row["engine"]]
    result = assess_case(agents, np.asarray(case["anchors"],float), np.asarray(case["alpha"],float),
                         protocol["target"], row["engine"], protocol["budget"]["winning_branch_replay"],
                         branch, events)
    return dict(**row, target=protocol["target"], roster=ids, anchors=case["anchors"], alpha=case["alpha"],
                archived_endpoint=best["X"], archived_loss=best["loss"], source_trace_sha256=best["trace_sha256"],
                seconds=perf_counter()-started, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = read(PROTOCOL)
    source, audit = ROOT/spec["source"], ROOT/spec["direction_audit"]
    population, bindings = benchmark_inventory(source, audit)
    chosen = select_cases(population, spec)
    inputs = [source/"manifest.json", source/"acceptance.json", audit/"manifest.json", audit/"cases.json"]
    for item in population:
        case_source = source/item["key"]
        inputs.extend(case_source/f for f in ("case.json","results.jsonl","completion.json"))
    for item in chosen:
        path = source/item["key"]
        dest = bindings[item["key"]]
        inputs.extend([verified(path/"models.pt", dest["case"]["models_sha256"]),
                       verified(path/dest["delivery"]["trace_path"], dest["delivery"]["trace_sha256"])])
    code = list(PROTOCOL.parent.glob("*.py")) + [PROTOCOL, ROOT/"core/host_server.py", ROOT/"core/agent_client.py",
        ROOT/"core/models.py", ROOT/"experiments/baselines/paired_benchmark/search.py",
        ROOT/"experiments/baselines/paired_benchmark/run.py", ROOT/"experiments/baselines/round2_followups/common.py"]
    dependencies = {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(inputs+code))}
    archived_environment = read(source/"manifest.json")["versions"]
    actual = dict(numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(status="running", protocol=spec, protocol_sha256=sha(PROTOCOL), frozen_files=dependencies,
                    selected=chosen, results_sha256={}, original_environment=archived_environment,
                    actual_environment=dict(**actual, python=platform.python_version(), platform=platform.platform(),
                                            torch_threads=torch.get_num_threads(), executable=sys.executable),
                    git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    atomic_json(directory/"manifest.json", manifest)
    atomic_json(directory/"population.json", population)
    try:
        cases = []
        for row in chosen:
            record = evaluate(row, source, bindings[row["key"]], spec)
            out = directory/f'{row["key"]}.json'
            atomic_json(out, record)
            manifest["results_sha256"][out.name] = sha(out)
            atomic_json(directory/"manifest.json", manifest)
            cases.append(record)
            print(row["key"], row["delivery"], record["status"], flush=True)
        for name, checksum in dependencies.items():
            verified(ROOT/name, checksum)
        summary = summarize(cases, population, directory)
        manifest.update(status="complete", technical_acceptance=summary["complete_cases"]==len(chosen),
                        derived_sha256={p.name:sha(p) for p in directory.iterdir()
                                        if p.name not in {"manifest.json",*manifest["results_sha256"]}})
    except BaseException as exc:
        manifest.update(status="interrupted", error=repr(exc))
        raise
    finally:
        atomic_json(directory/"manifest.json", manifest)


if __name__ == "__main__":
    main()
