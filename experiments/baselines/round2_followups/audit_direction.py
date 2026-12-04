"""Replay the saved custom control flow with a read-only objective oracle."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import torch
import numpy as np

from core.host_server import HostServer
from experiments.baselines.paired_benchmark.run import sha
from experiments.baselines.paired_benchmark.search import BudgetExhausted, PENALTY
from experiments.baselines.round2_followups.common import read, atomic_json


def replay(info, events, endpoint):
    custom = [event for event in events if event["engine"] == "custom"]
    position = 0
    budget = 200
    panels = 0
    anchor_count = len(info["anchors"])
    states = []
    alpha = np.asarray(info["alpha"], float)
    alpha /= alpha.sum()

    def evaluate(x):
        nonlocal position, panels
        if position == len(custom):
            if panels == budget:
                raise BudgetExhausted("Saved budget boundary")
            raise ValueError("Replay asked for an unsaved panel below the limit")
        item = custom[position]
        position += 1
        if item["X"] is None or max(abs(x - item["X"])) > 1e-12:
            raise ValueError(f"Saved query position differs at event {position}")
        if not item["counted"]:
            return PENALTY
        panels += 1
        if item["loss"] is None:
            raise ValueError(f"Encountered invalid saved panel {position}")
        value = float(alpha @ abs(np.asarray(item["predictions"])))
        if abs(value - item["loss"]) > 1e-13:
            raise ValueError(f"Saved objective arithmetic differs at event {position}")
        return item["loss"]

    def history(x):
        # The first history call is the start. Later calls observe the accepted
        # state or an unchanged point at transition to tangent mode. At a
        # budget boundary the state was set before the optional history read.
        states.append(dict(X=x.copy().tolist(), event_before_history=position,
                           observed_at_history_call=False))
        value = evaluate(x)
        states[-1]["observed_at_history_call"] = True
        return value

    server = HostServer(0, info["dimension"], constraint_mode="box_constrained")
    stop = "completed"
    try:
        result = server._solve_subspace_custom(np.asarray(info["anchors"], float), evaluate,
                                               num_iterations=30, direction_weights=alpha,
                                               history_metric=history)
        returned = result["solution"]
    except BudgetExhausted:
        returned = None
        stop = "budget_exhausted"
    if position != len(custom):
        raise ValueError(f"Replayed {position}, expected {len(custom)} events")
    initial = np.asarray(states[0]["X"])
    accepted = []
    for row in states[1:]:
        if np.max(abs(np.asarray(row["X"]) - initial)) > 1e-12:
            accepted.append(row)
            initial = np.asarray(row["X"])
    x = np.asarray(endpoint)
    matches = [i + 1 for i, row in enumerate(accepted) if np.max(abs(np.asarray(row["X"]) - x)) <= 1e-10]
    on_anchor = min(np.max(abs(np.asarray(info["anchors"])-x), axis=1)) <= 1e-10
    endpoint_event = next(i + 1 for i, e in enumerate(custom)
                          if e["X"] is not None and np.max(abs(np.asarray(e["X"])-x)) <= 1e-10)
    origin = ("initial" if endpoint_event == 1 else "anchor_scoring" if endpoint_event <= anchor_count + 1
              else "accepted_state" if matches else "other_probe")
    return dict(stop=stop, events=position, panels=panels, accepted_updates=len(accepted),
                endpoint_on_anchor=bool(on_anchor), endpoint_first_event=endpoint_event,
                first_source=origin, endpoint_accepted=bool(matches),
                endpoint_terminal_accepted=bool(matches and matches[-1] == len(accepted)),
                matches_returned_solution=None if returned is None else bool(max(abs(returned - x)) <= 1e-10),
                acceptance_matches=matches, accepted_states=accepted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    rows = []
    cases = sorted(a.source.glob("seed*"))
    if len(cases) != 180 or not read(a.source / "acceptance.json")["passed"]:
        raise ValueError("Requires the accepted 180-case archive")
    for path in cases:
        complete = read(path / "completion.json")
        if sha(path / "results.jsonl") != complete["result_sha256"] or sha(path / "case.json") != complete["case_sha256"]:
            raise ValueError(f"Checksum mismatch {path}")
        info = read(path / "case.json")
        selected = next(r for r in map(json.loads, (path / "results.jsonl").read_text().splitlines())
                        if r["method"] == "best_of" and r["panel_budget"] == 400)
        if selected["chosen_engine"] != "custom":
            continue
        trace = path / selected["trace_path"]
        trace_hash = sha(trace)
        if trace_hash != selected["trace_sha256"]:
            raise ValueError(f"Trace checksum mismatch {path}")
        with gzip.open(trace, "rt") as gz:
            audit = replay(info, json.load(gz), selected["X"])
        rows.append(dict(case=path.name, seed=info["seed"], dimension=info["dimension"], rho=info["rho"],
                         endpoint=selected["X"], trace_sha256=trace_hash, **audit))
    a.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(a.output_dir/"cases.json", rows)
    cols = [k for k in rows[0] if k not in ("endpoint", "accepted_states", "acceptance_matches")]
    with (a.output_dir/"cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(a.output_dir/"manifest.json", dict(source=str(a.source.resolve()), cases=len(rows),
        source_manifest_sha256=sha(a.source/"manifest.json"), code_sha256=sha(Path(__file__)),
        custom_source_sha256=sha(Path("core/host_server.py")), model_calls=0,
        summary={field: sum(row[field] for row in rows) for field in
                 ("endpoint_on_anchor", "endpoint_accepted", "endpoint_terminal_accepted")},
        cases_sha256=sha(a.output_dir/"cases.json")))
    print(read(a.output_dir/"manifest.json")["summary"])


if __name__ == "__main__":
    main()
