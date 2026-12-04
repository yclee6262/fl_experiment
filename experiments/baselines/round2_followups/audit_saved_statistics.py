"""Preserve original pairs and intervals, add post-hoc bounds and payload scenarios."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from experiments.contribution.settlement_policy.replay import digest, write_csv, read


PAIRED = Path("outputs/paired_benchmark/task8_formal_v1")
ALPHA = Path("outputs/alpha_initialization_revised/task5_20261123/analysis_verified")
HISTORY = Path("outputs/contribution_start_stability/task11_historical_v1")
GRID = (.05, .10, .25, .50, 1.)
TASKS = (1, 10, 25, 50, 60, 100, 150, 250, 400, 1000)
BASELINES = {"anchor_mean": 0, "best_anchor": 0, "fedavg_all": 0, "fedavg_selected": 0, "nelder_mead": 400}
LABELS = {"A_uniform": "U", "B_stage0": "Q", "stacked_full": "E", "pure_support": "S",
          "ensemble_shrink": "EU", "B_stacked_half": "EQ", "peer_support_shrink": "SU",
          "support_quality_mix50": "SQ", "support_ensemble_mix50": "SE", "quality_uniform_mix50": "QU"}


def csv_rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def raw_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def rq1():
    records, costs, checksums = {}, defaultdict(list), {}
    for directory in sorted(PAIRED.glob("seed*")):
        case = read(directory / "case.json")
        receipt = read(directory / "completion.json")
        for name, key in (("case.json", "case_sha256"), ("results.jsonl", "result_sha256")):
            path = directory/name
            checksums[str(path)] = digest(path)
            if checksums[str(path)] != receipt[key]:
                raise ValueError(path)
        values = {(r["method"], r["panel_budget"]):r for r in raw_rows(directory/"results.jsonl")}
        group = (case["dimension"], case["rho"])
        records[group, case["seed"]] = values
        # Blind panel: 20 models receive 20 inputs each and each returns one scalar.
        blind = 20*20*4*(case["dimension"]+1)
        p, s = case["qualification_payload_bytes"], values["best_of",400]["transmitted_bytes"]
        costs[group].append((p, s, blind, values["fedavg_all",0]["training_communication_bytes"],
                             values["fedavg_selected",0]["training_communication_bytes"]))
    result = []
    primary = []
    for row in csv_rows(PAIRED/"analysis_final/primary_comparisons.csv"):
        d, rho = int(row["dimension"]), float(row["rho"])
        base = row["contrast"].split(" - ")[1]
        differences, refs = [], []
        for seed in json.loads(row["valid_seeds"]):
            rec = records[(d,rho),seed]
            ours, other = rec["best_of",400]["truth_error"], rec[base,BASELINES[base]]["truth_error"]
            differences.append(ours-other)
            refs.append(other)
            result.append(dict(dimension=d,rho=rho,seed=seed,method="best_of@400",reference=base,
                               method_error=ours,reference_error=other,delta=ours-other))
        if not np.isclose(np.mean(differences), float(row["mean"]), rtol=0, atol=1e-12):
            raise ValueError("Saved RQ1 estimate disagrees with its original differences")
        reference = float(np.mean(refs))
        primary.append(dict(**row, reference=base,reference_average=reference,
                            lower_rel=float(row["family_low"])/reference,upper_rel=float(row["family_high"])/reference))
    assert len(result) == 900 and len(primary) == 30
    return result, primary, costs, checksums


def rq2():
    records = raw_rows(ALPHA/"derived_records.jsonl")
    lookup = {}
    labels = {r["method"] for r in records}
    if set(LABELS) != labels:
        from experiments.alpha.analysis.analyze_revised_initializers import LABELS as canonical
        mapping = canonical
    else:
        mapping = LABELS
    for r in records:
        k = (r["seed"], r["scenario"], mapping[r["method"]])
        if k in lookup or r["status"] != "valid":
            raise ValueError("Unexpected RQ2 archive status/duplicates")
        lookup[k] = r["truth_error"]
    seeds, cases = sorted({k[0] for k in lookup}), sorted({k[1] for k in lookup})
    summary, pairs = [], []
    for row in csv_rows(ALPHA/"comparisons.csv"):
        if (row["endpoint"], row["scenario"], row["family"]) != ("truth_error", "equal_scenario_mean", "exploratory_all_45"):
            continue
        method, reference = row["contrast"].split(" - ")
        flip = method == "U"
        if flip:
            method, reference = reference, method
        all_deltas, refs = [], []
        for seed in seeds:
            l, r = [[lookup[seed,case,label] for case in cases] for label in (method,reference)]
            a, b = float(np.mean(l)), float(np.mean(r))
            refs.append(b)
            all_deltas.append(a-b)
            pairs.append(dict(seed=seed,method=method,reference=reference,method_error=a,reference_error=b,delta=a-b,
                method_scenarios=dict(zip(cases,l)),reference_scenarios=dict(zip(cases,r))))
        low, high = float(row["family_low"]), float(row["family_high"])
        mean, ave = float(row["mean_delta"]), float(np.mean(refs))
        if flip:
            low, high, mean = -high, -low, -mean
        assert np.isclose(mean, np.mean(all_deltas), rtol=0, atol=1e-12)
        summary.append(dict(method=method,reference=reference,n=len(seeds),mean=mean,
                            lower=low,upper=high,reference_average=ave,lower_rel=low/ave,upper_rel=high/ave))
    assert len(summary) == 45 and len(pairs) == 4050
    return pairs, summary


def payload(costs):
    detail, crossover = [], []
    for (d,rho), rows in sorted(costs.items()):
        p,s,b,fa,fm = map(float,np.mean(rows,axis=0))
        for label, initial, marginal in (("redo",0.,p+s),("reuse_blind_only",b,p-b+s),("reuse_all_preparation",p,s)):
            for kind, fixed in (("FedAvg_all",fa),("FedAvg_matched",p+fm)):
                t = max(1, math.ceil((fixed-initial)/marginal))
                assert initial+t*marginal >= fixed and (t == 1 or initial+(t-1)*marginal < fixed)
                crossover.append(dict(dimension=d,rho=rho,n=len(rows),assumption=label,reference=kind,
                    collaborative_one_time_bytes=initial,collaborative_per_task_bytes=marginal,
                    fedavg_training_bytes=fa if kind == "FedAvg_all" else fm,
                    fedavg_fixed_qualification_bytes=0. if kind == "FedAvg_all" else p,
                    fedavg_reference_bytes=fixed,break_even_tasks=t))
            for t in TASKS:
                detail.append(dict(dimension=d,rho=rho,n=len(rows),assumption=label,tasks=t,
                    collaborative_cumulative_bytes=initial+t*marginal,
                    fedavg_all_cumulative_bytes=fa,fedavg_matched_cumulative_bytes=p+fm))
    return detail,crossover


def historical():
    audit = read(HISTORY/"audit.json")
    for name, expected in audit["files_sha256"].items():
        if digest(HISTORY/name) != expected:
            raise ValueError(f"Historical file checksum mismatch {name}")
    games = csv_rows(HISTORY/"games.csv")
    by_seed = defaultdict(list)
    for row in games:
        by_seed[row["seed"]].append(row)
    assert len(by_seed) == 5 and all(len(v)==120 for v in by_seed.values())
    summary = csv_rows(HISTORY/"summary.csv")
    seeds = csv_rows(HISTORY/"seed_summary.csv")
    for row in summary:
        name = row["metric"]
        if not np.isclose(np.mean([float(x[name]) for x in seeds]), float(row["mean"]), rtol=0, atol=1e-12):
            raise ValueError("Archive and seed-mean disagree")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    out = p.parse_args().output_dir
    r1, s1, costs, checksum = rq1()
    r2, s2 = rq2()
    g = [("RQ1_Nelder_Mead", [r for r in s1 if r["reference"]=="nelder_mead"]),
         ("RQ2_versus_U", [r for r in s2 if r["reference"]=="U"])]
    sensitivity = [
        dict(family=name,relative_bound=margin,comparisons=len(records),
             upper_at_most_margin=sum(r["upper_rel"]<=margin for r in records),
             both_endpoints_within_margin=sum(max(abs(r["lower_rel"]),abs(r["upper_rel"]))<=margin for r in records),
             interpretation="post_hoc_sensitivity_only")
        for (name,records),margin in product(g,GRID)
    ]
    payloads, breaks = payload(costs)
    historical_summary = historical()
    out.mkdir(parents=True,exist_ok=False)
    for name, rows in (("rq1_pairs",r1),("rq1_intervals",s1),("rq2_all45_pairs",r2),("rq2_all45_intervals",s2),
                       ("posthoc_bounds",sensitivity),("payload",payloads),("break_even",breaks),("historical_shapley",historical_summary)):
        write_csv(out/f"{name}.csv",rows)
    sources = [PAIRED/"manifest.json",PAIRED/"analysis_final/primary_comparisons.csv",ALPHA/"derived_records.jsonl",
               ALPHA/"comparisons.csv",HISTORY/"audit.json",HISTORY/"summary.csv"]
    manifest = dict(analyst_code_sha256=digest(Path(__file__)), new_model_queries=0,
                    authoritative_intervals="frozen corrected bootstrap intervals, mean revalidated from exported pairs",
                    sources={str(path):digest(path) for path in sources}|checksum,
                    outputs={p.name:digest(p) for p in out.glob("*.csv")})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
