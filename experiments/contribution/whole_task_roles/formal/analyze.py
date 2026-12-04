"""E6 projection records and offline analysis of all accepted formal packages."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.baselines.nonzero_subspace.run import h
from experiments.contribution.whole_task_roles.formal.run import read, sha, zipped_read
from experiments.contribution.whole_task_roles.formal.statistics import (
    METHODS, PARTS, ROLES, allocate, avg, components, descriptive, sign, stability,
    summaries, tv, write_csv,
)

HERE = Path(__file__).resolve().parent


def accepted(root, package):
    path = root / package
    manifest = read(path / "manifest.json")
    receipt = read(path / "independent_acceptance.json")
    if not receipt["passed"] or receipt["manifest_sha256"] != sha(path / "manifest.json"):
        raise ValueError(f"{package} is missing a matching technical receipt")
    return path, manifest


def jobs(root, package):
    path, manifest = accepted(root, package)
    for case in manifest["registration"]["cases"]:
        key = case["key"]
        file = path / (key + ".json.gz")
        if sha(file) != manifest["outputs"][key]:
            raise ValueError(f"Changed output {file}")
        yield zipped_read(file)


def truth(point, target):
    return None if point is None else abs(h(point) - target)


def score(arm, judge="peer"):
    return arm.get("scores", {}).get(judge + "_delta")


def calls(search):
    return search.get("model_queries", 0)


def costs(job, package):
    if package == "E3":
        delivery = job["dual"]
        replay = job["dual_replay"]
    else:
        delivery = job["original"]["engine_details"]
        replay = [job["replay"]]
    c = Counter(original_calls=sum(map(calls, delivery)),
                original_panels=sum(r["panel_evaluations"] for r in delivery),
                original_seconds=sum(r.get("seconds", 0) for r in delivery),
                replay_calls=sum(map(calls, replay)),
                replay_panels=sum(r["panel_evaluations"] for r in replay),
                replay_seconds=sum(r["seconds"] for r in replay),
                role_am_score_calls=len(job["original_evaluation"]))
    preparation = job["preparation"]
    for field in ("local_forward", "local_backward", "host_samples", "payload"):
        if field in preparation:
            c[field] = preparation[field]
    for owner in job["roles"]:
        for role, arm in owner["roles"].items():
            bucket = "joint" if role == "joint" else "role_am"
            search = arm.get("search", {})
            c[bucket + "_calls"] += calls(search)
            c[bucket + "_panels"] += search.get("panel_evaluations", 0)
            c[bucket + "_seconds"] += arm.get("setup_seconds", 0) + search.get("seconds", 0)
            c[bucket + "_score_calls"] += len(arm.get("endpoint_peer", ()))
            c[bucket + "_scoring_seconds"] += arm.get("scoring_seconds", 0)
            c["owner_diagnostic_calls"] += len(arm.get("endpoint_owner_diagnostic", ()))
    c["candidate_total_calls"] = c["original_calls"] + c["role_am_calls"] + c["role_am_score_calls"]
    amount = 4 * (job["dimension"] + 1)
    for key, value in list(c.items()):
        if key.endswith("_calls"):
            c[key.removesuffix("_calls") + "_estimated_bytes"] = value * amount
    c["local_wall_seconds"] = job["seconds"]
    return c


def identity(job, package):
    return dict(package=package, key=job["key"], target=job["target"], dimension=job["dimension"],
                rho=job["rho"], engine=job["engine"], k=len(job["roster"]), marked=len(job["marked"]),
                team=job.get("team", ""), seed=job["seed"])


def projection(arm, job, ref):
    start = arm.get("start")
    if not start:
        return {}
    search = arm.get("search", {})
    first = next((e for e in search.get("events", ()) if e["counted"]), {})
    pre = None
    if ref.get("wire_X") == np.asarray(start["original"], dtype=np.float32).tolist():
        replies = dict(zip(job["roster"], ref.get("predictions", ())))
        if all(r in replies for r in arm["model_ids"]):
            pre = float(np.abs(np.array([replies[r] for r in arm["model_ids"]]) - job["target"]) @ arm["alpha"])
    post = first.get("loss")
    start_losses = dict(before_loss=pre, after_loss=post,
                        loss_change=post - pre if post is not None and pre is not None else None)
    anchors = np.asarray([job["anchors"][job["roster"].index(i)] for i in arm["anchor_ids"]])
    base = np.zeros(job["dimension"]) if job["engine"] == "coefficient" else anchors[0]
    basis = anchors.T if job["engine"] == "coefficient" else (anchors - base).T
    delta = np.array([start["original"], start["supplied"]]) - base
    fit = (basis @ np.linalg.lstsq(basis, delta.T, rcond=None)[0]).T
    feasible = (abs(delta - fit).max(axis=1) <= 1e-8) & (abs(delta + base).max(axis=1) <= 1)
    return dict(moved=int(start["moved"]), distance=start["projection_distance"],
                projection_kind=start["projection_kind"], before_feasible=int(feasible[0]),
                after_feasible=int(feasible[1]), start_before=json.dumps(start["original"]),
                start_after=json.dumps(start["supplied"]), projected=json.dumps(start["projection"]),
                span_rank=int(start["rank"]), **start_losses)


def main_rows(job, package):
    labels = identity(job, package)
    fixed = job["dual"] if package == "E3" else [job["replay"]]
    baseline = next(r for r in fixed if r["method"] == job["engine"])
    first = next(e for e in baseline["events"] if e["counted"])
    target = job["target"]
    original_truth = truth(job["endpoint"], target)
    arms = []
    for owner in job["roles"]:
        vals = owner["roles"]
        peer = np.array([score(vals[role]) for role in ROLES], float)
        remainder = peer[2] - peer[:2].sum()
        for role, arm in vals.items():
            s = arm.get("search", {})
            a, b = score(arm), score(arm, "full")
            delta = sign(np.asarray(a)) != sign(np.asarray(b)) if a is not None and b is not None else None
            arms.append(dict(**labels, owner=owner["owner"], owner_marked=int(owner["owner"] in job["marked"]),
                role=role, status=arm["status"], reason=arm.get("reason", ""),
                peer=a, full=b, full_minus_peer=b-a if delta is not None else None,
                sign_changed=int(delta) if delta is not None else None,
                positive=int(a > 1e-10) if a is not None else None,
                negative=int(a < -1e-10) if a is not None else None,
                nonadditivity=float(remainder) if role=="joint" and np.isfinite(remainder) else None,
                true_error=truth(s.get("X"),target) if arm["status"]=="valid" else None,
                raw_candidate_true_error=truth(s.get("X"),target), original_true_error=original_truth,
                calls=calls(s), panels=s.get("panel_evaluations", 0),
                **projection(arm, job, first)))
    signed = np.array([[score(o["roles"][r]) for o in job["roles"]] for r in ROLES[:2]], float)
    full = np.array([[score(o["roles"][r], "full") for o in job["roles"]] for r in ROLES[:2]], float)
    vectors = components(allocate(signed))
    comparison = components(allocate(full))
    marked = np.isin(job["roster"], job["marked"])
    pools = []
    for part, peer_vector, full_vector in zip(PARTS, vectors, comparison, strict=True):
        pools.append(dict(**labels, part=part, complete=int(np.isfinite(peer_vector).all()),
                          full_peer_tv=avg(tv(peer_vector,full_vector)), reserve=avg(peer_vector[-1:]),
                          fully_held=int(peer_vector[-1] >= 1-1e-12) if np.isfinite(peer_vector[-1]) else None,
                          marked_share=avg([peer_vector[:-1] @ marked]),
                          peer=json.dumps(peer_vector.tolist()) if np.isfinite(peer_vector).all() else "",
                          full=json.dumps(full_vector.tolist()) if np.isfinite(full_vector).all() else ""))
    return labels, original_truth, arms, pools, signed


def sensitivity_rows(root, package):
    for job in jobs(root, package):
        base = zipped_read(root / "E1" / (job["key"] + ".json.gz"))
        labels = identity(base, package)
        before, after, contrasts = [], [], []
        for old, row in zip(base["roles"], job["roles"], strict=True):
            first, second = [], []
            for role, detail in row["roles"].items():
                old_arm = old["roles"][role]
                new = detail.get("new", {})
                arm = old_arm if detail["selected"] == "fixed" else new
                first.append(score(old_arm))
                second.append(score(arm))
                a, b = first[-1], second[-1]
                old_s = old_arm.get("search", {})
                new_s = new.get("search", {})
                used = arm.get("search", {})
                contrasts.append(dict(**labels, role=role, owner=row["owner"],
                    old_score=a, new_score=b, delta=b-a if a is not None and b is not None else None,
                    sign_changed=int(sign(np.asarray(a)) != sign(np.asarray(b))) if a is not None and b is not None else None,
                    switched=int(detail["selected_engine"] != base["engine"]), selected=detail["selected"],
                    old_true_error=truth(old_s.get("X"), job["target"]), new_true_error=truth(used.get("X"), job["target"]),
                    old_search_calls=calls(old_s), extra_search_calls=calls(new_s),
                    extra_search_seconds=new_s.get("seconds", 0) + new.get("setup_seconds", 0),
                    total_search_calls=calls(new_s)+(calls(old_s) if package=="E4" or detail["selected"]=="fixed" else 0),
                    old_panels=old_s.get("panel_evaluations", 0), extra_panels=new_s.get("panel_evaluations",0),
                    total_panels=new_s.get("panel_evaluations",0)+
                    (old_s.get("panel_evaluations",0) if package=="E4" or detail["selected"]=="fixed" else 0),
                    extra_score_calls=len(new.get("endpoint_peer",[])),
                    extra_diagnostic_calls=len(new.get("endpoint_owner_diagnostic",[])),
                    extra_scoring_seconds=new.get("scoring_seconds",0)))
            before.append(first[:2])
            after.append(second[:2])
        pools = []
        for part, start, end in zip(PARTS, components(allocate(np.array(before,float).T)),
                                    components(allocate(np.array(after,float).T)), strict=True):
            pools.append(dict(**labels, part=part, allocation_tv=avg(tv(start, end)),
                              original_reserve=avg(start[-1:]), sensitivity_reserve=avg(end[-1:]),
                              reserve_change=avg(end[-1:]-start[-1:])))
        yield contrasts, pools, dict(**labels, research_replay_calls=calls(job.get("loser_replay", {})),
                                    research_replay_seconds=job.get("loser_replay", {}).get("seconds", 0),
                                    local_wall_seconds=job["seconds"])


def grouped_means(rows, keys, metrics, *, limit=None):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for group, block in groups.items():
        result = dict(zip(keys, group), observations=len(block))
        if limit:
            result[limit] = len({r[limit] for r in block})
        for metric in metrics:
            result[metric] = avg([r.get(metric) for r in block])
            result[metric+"_n"] = sum(r.get(metric) is not None for r in block)
        yield result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    a = cli.parse_args()
    out = a.root / "analysis"
    for package in ("E1", "E2", "E3", "E4", "E5"):
        accepted(a.root, package)
    out.mkdir()
    arms, case_rows, pool_rows = [], [], []
    start_rows, start_costs = [], []
    crosses = defaultdict(list)
    for package in ("E1","E2","E3"):
        for job in jobs(a.root, package):
            labels, error, records, pools, signed = main_rows(job, package)
            cost = costs(job,package)
            case_rows.append(dict(**labels,true_error=error,status=job["status"],**cost,
                                  source=job.get("endpoint_source","archived_best"),
                                  valid_scores=sum(r["peer"] is not None for r in records),
                                  role_arms=len(records),
                                  linear_rank=int(np.linalg.matrix_rank(job["anchors"])),
                                  affine_rank=int(np.linalg.matrix_rank(np.array(job["anchors"])[1:]-job["anchors"][0]))))
            arms.extend(records)
            pool_rows.extend(pools)
            if package=="E3":
                crosses[job["team"],job["target"]].append(
                    ({k:job[k] for k in ("team","target","roster","marked","engine","r","w","preparation")},signed,cost))
        print(package,"case statistics collected",flush=True)
    for key, block in sorted(crosses.items()):
        ordered = sorted(block, key=lambda row:(row[0]["r"],row[0]["w"]))
        group, mat, count = zip(*ordered,strict=True)
        assert len(ordered)==15 and all(j["roster"]==group[0]["roster"] for j in group)
        rows, cost_rows = stability(group,np.asarray(mat),count)
        start_rows.extend(rows)
        start_costs.extend(cost_rows)
    write_csv(out/"cases.csv",case_rows)
    write_csv(out/"arms.csv",arms)
    write_csv(out/"pools.csv",pool_rows)
    projection_metrics = ("distance","loss_change","peer","negative","positive","true_error","before_feasible","after_feasible")
    with_start=[r for r in arms if "moved" in r]
    write_csv(out/"E6_projection.csv",grouped_means(with_start,
        ("package","dimension","rho","target","engine","role","moved"), projection_metrics,limit="key"))
    projection_keys = ("package","dimension","rho","target","engine","role")
    write_csv(out/"E6_rates.csv",grouped_means(with_start,projection_keys,("moved",),limit="key"))
    projection_case = grouped_means(with_start,(*projection_keys,"key","moved"),projection_metrics)
    projection_metrics = (*projection_metrics,"distance_n","loss_change_n")
    write_csv(out/"E6_case_weighted.csv",grouped_means(projection_case,(*projection_keys,"moved"),
                                                     projection_metrics,limit="key"))
    arm_metrics=("peer","full","full_minus_peer","sign_changed","positive","negative","nonadditivity","true_error","calls","moved")
    normal_arms=[r for r in arms if r["package"]!="E3"]
    levels=("package","dimension","rho","role")
    case_means=list(grouped_means(normal_arms,(*levels,"key","engine"),arm_metrics))
    write_csv(out/"role_groups.csv",grouped_means(normal_arms,(*levels,"engine"), arm_metrics,limit="key"))
    distribution = defaultdict(list)
    for row in arms:
        group = tuple(row[k] for k in (*levels,"engine","owner_marked"))
        distribution[group].append(row)
    distributions = []
    for group, block in distribution.items():
        for metric in ("peer","full","nonadditivity","true_error"):
            vals = [r[metric] for r in block if r[metric] is not None]
            cut = np.quantile(vals,[0,.25,.5,.75,1]) if vals else [None]*5
            distributions.append(dict(zip((*levels,"engine","owner_marked"),group),
                metric=metric, total_arms=len(block), valid_arms=len(vals),
                minimum=cut[0], q1=cut[1], median=cut[2], q3=cut[3], maximum=cut[4]))
    write_csv(out/"role_distributions.csv",distributions)
    write_csv(out/"role_intervals.csv",summaries(case_means,levels,arm_metrics,"key"))
    matching=defaultdict(dict)
    for row in case_means:
        matching[row["dimension"],row["rho"],row["role"],row["key"]][row["package"]]=row
    paired=[]
    for (d,r,role,key), group in matching.items():
        if set(group)=={"E1","E2"}:
            metrics={v:group["E2"][v]-group["E1"][v] if all(group[e][v] is not None for e in group) else None
                     for v in arm_metrics}
            paired.append(dict(dimension=d,rho=r,role=role,key=key,**metrics))
    write_csv(out/"target_paired_intervals.csv",summaries(paired,("dimension","rho","role"),arm_metrics,"key"))
    write_csv(out/"start_team.csv",start_rows)
    stat_metrics=tuple(set().union(*(set(row) for row in start_rows))-{"team","target","cohort","m","method","part"})
    write_csv(out/"start_intervals.csv",summaries(start_rows,("cohort","target","m","method","part"),
                                                 sorted(stat_metrics),"team"))
    paired=defaultdict(dict)
    for row in start_rows:
        key=tuple(row[x] for x in ("team","cohort","target","m","part"))
        paired[key][row["method"]]=row
    diffs=[]
    for key, values in paired.items():
        data={}
        for metric in ("tv_disjoint","tv_common_release","marked_share","reserve_all","tv_to_full15"):
            lhs,rhs=(values[m][metric] for m in METHODS)
            data[metric]=lhs-rhs if lhs is not None and rhs is not None else None
        diffs.append(dict(zip(("team","cohort","target","m","part"),key),**data))
    write_csv(out/"start_paired_differences.csv",summaries(diffs,("cohort","target","m","part"),tuple(data),"team"))
    write_csv(out/"start_costs_team.csv",start_costs)
    cost_metrics=tuple(start_costs[0].keys()-{"team","target","cohort","m"})
    write_csv(out/"start_cost_intervals.csv",summaries(start_costs,("cohort","target","m"), sorted(cost_metrics),"team"))
    for package in ("E4","E5"):
        r,p,c=zip(*sensitivity_rows(a.root,package),strict=True)
        write_csv(out/(package+"_arms.csv"),[rec for group in r for rec in group])
        write_csv(out/(package+"_pools.csv"),[rec for group in p for rec in group])
        write_csv(out/(package+"_accounting.csv"),c)
        metrics=("delta","sign_changed","switched","old_true_error","new_true_error","extra_search_calls",
                 "total_search_calls","old_panels","total_panels")
        case_role=list(grouped_means([rec for group in r for rec in group],("key","role"),metrics))
        write_csv(out/(package+"_role_intervals.csv"),summaries(case_role,("role",),metrics,"key"))
        write_csv(out/(package+"_pool_intervals.csv"),summaries(
            [rec for group in p for rec in group],("part",),("allocation_tv","reserve_change"),"key"))
    receipt=dict(derived_cases=len(case_rows), derived_arms=len(arms),
        new_projection_model_calls=0, sources={k:sha(a.root/k/"independent_acceptance.json") for k in ("E1","E2","E3","E4","E5")},
        code={p.name:sha(p) for p in (Path(__file__),HERE/"statistics.py")},
        files={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    main()
