"""Analyze accepted crossed starts without performing any model query."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from experiments.contribution.settlement_policy.replay import digest, read, reprice

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "multistart_protocol.json"
REGISTRY = Path("contribution_analysis/combined_contribution_layer2_experiment_v1_20261021/cases.json")


def collect(source, spec):
    checksums = {}
    metadata = {}
    for case in read(REGISTRY)["development"]:
        p = Path(case["models"]).with_name("metadata.json")
        marked = {s["agent_id"] for s in read(p)["agent_data_profile"] if s["is_poisoned"]}
        flags = [owner in marked for owner in case["ids"]]
        if sum(flags) != int(case["scenario"] == "controlled_poison"):
            raise ValueError("Unexpected experimental marking")
        metadata[case["key"]] = (case["ids"], case["scenario"], flags)
        checksums[str(p)] = digest(p)
    if not read(source / "acceptance.json")["passed"]:
        raise ValueError("Requires accepted archive")
    groups = defaultdict(dict)
    for ref in read(source / "index.json"):
        path = source / ref["file"]
        if digest(path) != ref["sha256"]:
            raise ValueError(path)
        with gzip.open(path, "rt") as gz:
            run = json.load(gz)
        prep = source / run["preparation_file"]
        if digest(prep) != run["preparation_sha256"]:
            raise ValueError(prep)
        ids, cohort, flags = metadata[run["key"]]
        if run["ids"] != ids or run["scenario"] != cohort or run["status"] != "valid":
            raise ValueError("Invalid archived run binding")
        if not np.allclose(run["alpha"], 1/len(ids), atol=1e-13, rtol=0):
            raise ValueError("Fminus requires uniform weights for equal-peer equivalence")
        policy = reprice(run, dict(basic_per_completed_service_bundle=100, anchor_pool=500, model_pool=500))
        key = (run["key"], run["target"], cohort)
        cross = (run["r"], run["w"])
        if cross in groups[key]:
            raise ValueError("Duplicate start")
        groups[key][cross] = dict(thresholds=[[p["tauA"], spec["thresholds"]["M"]] for p in run["participants"]],
            Fminus=[[p["scores"]["Fminus"][r] for r in ("A", "M")] for p in run["participants"]],
            F=[[p["scores"]["F"][r] for r in ("A", "M")] for p in run["participants"]],
            marks=flags, role_misses=run["role_cache_misses"], role_requests=run["role_requests"],
            prep_forward=read(prep)["inversion_forward_samples"], prep_backward=read(prep)["inversion_backward_steps"],
            archived_unlocked=policy["unlocked"], formal=policy["main"])
    if len(groups) != 40 or not all(set(g) == set(product(range(5), range(3))) for g in groups.values()):
        raise ValueError("Unexpected task coverage")
    return groups, checksums


def subsets(m):
    indices = np.array(list(combinations(range(15), m)))
    first, second = np.triu_indices(len(indices), k=1)
    masks = (1 << indices).sum(axis=1)
    keep = masks[first] & masks[second] == 0
    return indices, (first, second), (first[keep], second[keep])


def allocations(scores, thresholds):
    positive = np.where(scores > thresholds, scores, 0)
    denominators = positive.sum(axis=-1, keepdims=True)
    shares = np.divide(positive, denominators, out=np.zeros_like(positive), where=denominators > 0)
    return np.concatenate([shares, denominators == 0], axis=-1)


def tv_pair(values, pairs, sign=False):
    a, b = pairs
    if not len(a):
        return None
    total = 0.
    for start in range(0, len(a), 150000):
        left, right = values[a[start:start+150000]], values[b[start:start+150000]]
        total += np.count_nonzero(left != right) / values.shape[-1] if sign else np.abs(left-right).sum()/2
    return total / len(a)


def collect_metrics(values, ref, marked, all_pairs, disjoint):
    reserve = values[:, -1]
    marked_share = values[:, :-1] @ marked
    released = 1 - reserve
    fractions = marked_share[released > 0] / released[released > 0]
    if not np.allclose(values.sum(-1), 1, atol=1e-12, rtol=0):
        raise ValueError("Allocation and reserve fail to conserve the total")
    return dict(tv_disjoint=tv_pair(values, disjoint), tv_distinct=tv_pair(values, all_pairs),
                tv_to_full15=float(np.abs(values-ref).sum(-1).mean()/2),
                full_pool_reserve=float(np.mean(reserve >= 1-1e-12)), mean_reserve=float(reserve.mean()),
                marked_share=float(marked_share.mean()), marked_share_conditional=float(fractions.mean()) if len(fractions) else None,
                marked_conditional_subsets=len(fractions))


def analyze(team, target, cohort, runs, grid, sizes):
    result = []
    ordered = [runs[r, w] for r, w in product(range(5), range(3))]
    tau = np.array([r["thresholds"] for r in ordered]).transpose(0, 2, 1)
    if not np.all(tau == tau[0]) or not np.all(tau[:, 0] == 1e-8):
        raise ValueError("Threshold not fixed over starts")
    marked = np.array(ordered[0]["marks"], dtype=float)
    name = dict(team=team, target=target, cohort=cohort)
    cost = []
    for m in sizes:
        ix, every, distinct = grid[m]
        count = len(ix)
        misses = np.array([r["role_misses"] for r in ordered])
        requests = np.array([r["role_requests"] for r in ordered])
        used_prep = np.stack([(ix//3 == r).any(1) for r in range(5)], axis=1)
        cost.append(dict(**name, m=m, subsets=count, disjoint_pairs=len(distinct[0]), all_distinct_pairs=len(every[0]),
            study_calls=float(misses[ix].sum(1).mean()), extra_study_calls=float(misses[ix].sum(1).mean()-misses.mean()),
            study_requests=float(requests[ix].sum(1).mean()),
            local_preparations=float(used_prep.sum(1).mean()),
            inversion_forward=float((used_prep @ np.array([ordered[3*r]["prep_forward"] for r in range(5)])).mean()),
            inversion_backward=float((used_prep @ np.array([ordered[3*r]["prep_backward"] for r in range(5)])).mean())))
        for judge in ("Fminus", "F"):
            scores = np.asarray([r[judge] for r in ordered]).transpose(0, 2, 1)
            existing = allocations(scores, tau[0])
            averaged = scores[ix].mean(1)
            sign = (averaged > tau[0]).astype(int) - (averaged < -tau[0]).astype(int)
            for approach, vectors, reference in (
                ("mean_signed_then_allocate", allocations(averaged, tau[0]), allocations(scores.mean(0), tau[0])),
                ("mean_existing_allocations", existing[ix].mean(1), existing.mean(0)),
            ):
                for component, role in enumerate(("anchor", "model")):
                    vals = collect_metrics(vectors[:, component], reference[component], marked, every, distinct)
                    if approach == "mean_signed_then_allocate":
                        signs = sign[:, component]
                        vals.update(sign_flip_disjoint=tv_pair(signs, distinct, sign=True),
                                    sign_flip_distinct=tv_pair(signs, every, sign=True))
                    else:
                        vals.update(sign_flip_disjoint=None, sign_flip_distinct=None)
                    if m == 15:
                        if vals["tv_to_full15"] > 1e-12 or vals["tv_disjoint"] is not None:
                            raise ValueError("Invalid full-grid identity")
                        vals["tv_to_full15"] = 0.
                    result.append(dict(**name, judge=judge, approach=approach, role=role, m=m, **vals))
                # In this total, each verified service fee is constant.
                k = len(marked)
                fees = np.r_[np.full(k, 100), 0]
                total = (500*vectors.sum(1) + fees)/(1000+100*k)
                full_total = (500*reference.sum(0) + fees)/(1000+100*k)
                tvals = collect_metrics(total, full_total, marked, every, distinct)
                # Conditional release for the total ledger is undefined; reservation is in the individual pools.
                tvals.update(full_pool_reserve=None, marked_share_conditional=None, marked_conditional_subsets=None,
                             sign_flip_disjoint=None, sign_flip_distinct=None)
                result.append(dict(**name, judge=judge, approach=approach, role="total_budget", m=m, **tvals))
    return result, cost


def summaries(rows, keys, boot):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    result = []
    for identity, block in sorted(groups.items()):
        if len({r["team"] for r in block}) != len(block):
            raise ValueError("Team rows are not unique")
        for metric in (set(block[0]) - set(keys) - {"team"}):
            raw = np.array([r[metric] for r in block if r[metric] is not None])
            if not len(raw):
                estimate, low, high = None, None, None
            else:
                estimate = raw.mean()
                low, high = np.quantile(boot[len(raw)] @ raw / len(raw), [.025, .975])
            result.append(dict(**dict(zip(keys, identity)), metric=metric, n=len(raw),
                               estimate=estimate, low=low, high=high))
    return sorted(result, key=lambda row: tuple(row[k] for k in [*keys, "metric"]))


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    spec = read(PROTOCOL)
    groups, meta_hash = collect(args.source, spec)
    sizes = spec["subset_sizes"]
    grid = {m: subsets(m) for m in sizes}
    metrics, cost = [], []
    for (team, target, cohort), runs in sorted(groups.items()):
        team_metrics, team_cost = analyze(team, target, cohort, runs, grid, sizes)
        metrics.extend(team_metrics)
        cost.extend(team_cost)
    rng = np.random.default_rng(spec["statistics"]["seed"])
    boot = {n: rng.multinomial(n, np.full(n, 1/n), spec["statistics"]["replicates"]) for n in range(1, 11)}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    write(out/"team_metrics.csv", metrics)
    write(out/"team_costs.csv", cost)
    write(out/"summary.csv", summaries(metrics, ["cohort", "target", "judge", "approach", "role", "m"], boot))
    write(out/"cost_summary.csv", summaries(cost, ["cohort", "target", "m"], boot))
    manifest = dict(status="complete", protocol=spec, protocol_sha256=digest(PROTOCOL),
        implementation_sha256=digest(Path(__file__)), study_model_calls_added=0, solver_calls_added=0,
        source={str(args.source/f):digest(args.source/f) for f in ("manifest.json", "index.json", "acceptance.json")},
        metadata_sha256=meta_hash, registry_sha256=digest(REGISTRY),
        source_task_count=sum(map(len, groups.values())), team_targets=len(groups),
        outputs={p.name:digest(p) for p in out.glob("*.csv")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("Complete: 600 runs, 40 team-target grids")


if __name__ == "__main__":
    main()
