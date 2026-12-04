"""W2/W4 analysis of archived crossed starts, including monetary redistribution."""

from collections import defaultdict
from itertools import combinations, product
import numpy as np

from experiments.contribution.whole_task_roles.formal.statistics import (
    METHODS, PARTS, allocate, avg, components, descriptive, grid, summaries, tv,
)

SIZES = (1,3,5,15)
VALS = np.linspace(0,1,101)
SHOW = (10,20,50)
POOL_BUDGET = {"anchor":500,"model":500,"bonus":1000}
EXTRA_KEYS=("primary_incremental_calls","anchor_calls","model_calls","anchor_peer_calls","model_peer_calls",
            "original_endpoint_calls","original_delivery_calls","candidate_total_calls","anchor_panels","model_panels",
            "original_delivery_panels","candidate_total_numeric_bytes","primary_incremental_numeric_bytes")


def paired_distances(values, lo, hi):
    valid=np.isfinite(values).all(axis=1)
    if not np.allclose(values[valid].sum(axis=-1),1.,rtol=0,atol=1e-12):
        raise ValueError("Configuration loses budget")
    keep=valid[lo]&valid[hi]
    left,right=lo[keep],hi[keep]
    both=(values[left,-1]<1-1e-12)&(values[right,-1]<1-1e-12)
    held=(values[left,-1]>=1-1e-12)&(values[right,-1]>=1-1e-12)
    result=np.minimum(1.,tv(values[left],values[right]))
    return result,both,held,keep


def money(distance, budget):
    if budget<0 or not 0<=distance<=1:
        raise ValueError("TV or role budget outside its range")
    return budget*distance


def select_scale(candidates, delta_money, budget, excess_cap, cost_cap, *, shared=False):
    """Represent the rule on caller-supplied validation bounds, separate from empirical ECDFs."""
    budgets=tuple(budget) if shared else (budget,)
    if any(not np.isfinite(b) or b<0 for b in budgets):
        raise ValueError("Negative role budget")
    if all(b==0 for b in budgets):
        return {"state":"zero_budget","m":None,"role_bonus":"no_pool"}
    if shared and any(b==0 for b in budgets):
        return {"state":"single_positive_pool_required","m":None,"role_bonus":"reserve_positive_pool"}
    if delta_money is None or excess_cap is None or cost_cap is None:
        return {"state":"unconfigured","m":None,"role_bonus":"reserve"}
    money_caps=tuple(delta_money) if shared else (delta_money,)
    if (len(money_caps)!=len(budgets) or any(not np.isfinite(v) or v<0 for v in money_caps)
            or not 0<=excess_cap<=1 or not np.isfinite(cost_cap) or cost_cap<0):
        raise ValueError("Invalid contract terms")
    tolerance=tuple(a/b for a,b in zip(money_caps,budgets,strict=True))
    feasible=[]
    for row in candidates:
        # A shared configuration supplies the validated joint risk and combined cost.
        if row["m"] not in SIZES[:-1] or not row["independent_validation"]:
            continue
        if shared and not row.get("joint_risk_validated"):
            continue
        # A validated risk at a tighter threshold is an upper bound at the requested threshold.
        validated_tolerance=tuple(row["validated_tv_tolerances"])
        if (len(validated_tolerance)!=len(tolerance) or any(not 0<=t<=1 for t in validated_tolerance)
                or not 0<=row["validated_excess_upper"]<=1 or not np.isfinite(row["cost"]) or row["cost"]<0):
            raise ValueError("Risk validation scope differs from the role budget")
        if (all(v<=a for v,a in zip(validated_tolerance,tolerance,strict=True))
                and row["validated_excess_upper"]<=excess_cap and row["cost"]<=cost_cap):
            feasible.append(row)
    if not feasible:
        return {"state":"no_validated_configuration","m":None,"role_bonus":"reserve"}
    best=min(feasible,key=lambda r:(r["cost"],r["m"]))
    return {"state":"eligible_for_remaining_checks","m":best["m"],"role_bonus":"conditional"}


def team_results(group):
    ordered=sorted(group,key=lambda e:(e["r"],e["w"]))
    assert len(ordered)==15
    first=ordered[0]
    assert {(e["r"],e["w"]) for e in ordered}==set(product(range(5),range(3)))
    assert all(e["roster"]==first["roster"] and e["marked"]==first["marked"] for e in ordered)
    matrix=np.stack([e["scores"] for e in ordered])
    initial=allocate(matrix)
    k=matrix.shape[-1]
    labels=dict(team=first["team"],target=first["target"],cohort="marked" if first["marked"] else "clean")
    marked=np.isin(first["roster"],first["marked"])
    refs=(components(allocate(matrix.mean(axis=0))),components(initial.mean(axis=0)))
    team,cost,curves,shared_curves=[],[],[],[]
    for m in SIZES:
        sets,lo,hi=grid(m)
        means=matrix[sets].mean(axis=1)
        configs=(components(allocate(means)),components(initial[sets].mean(axis=1)))
        # A and M share the same starts and original evaluation. Count that work once.
        full_costs={key:np.array([e["cost"][key] for e in ordered])[sets].sum(axis=1)
                    for key in EXTRA_KEYS}
        prep=np.stack([(sets//3==i).any(axis=1) for i in range(5)],axis=-1)
        assert all(ordered[i*3]["cost"]["preparation_id"]==ordered[i*3+j]["cost"]["preparation_id"]
                   for i in range(5) for j in range(3))
        for metric in ("preparation_local_forward","preparation_local_backward"):
            full_costs[metric]=prep @ np.array([ordered[3*i]["cost"][metric] for i in range(5)])
        row=dict(**labels,k=k,m=m,subsets=len(sets),disjoint_pairs=len(lo),distinct_preparation_mean=float(prep.sum(-1).mean()))
        for met,x in full_costs.items():
            row.update({met:avg(x),met+"_min":int(x.min()),met+"_max":int(x.max())})
        cost.append(row)
        for method, parts, reference in zip(METHODS,configs,refs,strict=True):
            partial=[]
            for idx,(part,values,ref) in enumerate(zip(PARTS,parts,reference,strict=True)):
                distance,both,held,keep=paired_distances(values,lo,hi)
                valid=np.isfinite(values).all(axis=-1)
                reserve=values[valid,-1]
                positive=reserve<1-1e-12
                award=values[valid,:-1] @ marked
                ref_dist=tv(values[valid],ref) if m!=15 and np.isfinite(ref).all() else np.array([])
                common_other=configs[1][idx] if method==METHODS[0] else configs[0][idx]
                l,r=lo[keep],hi[keep]
                common_release=both & (common_other[l,-1]<1-1e-12)&(common_other[r,-1]<1-1e-12)
                labels2=dict(**labels,m=m,method=method,part=part)
                team.append(dict(**labels2,valid_subsets=int(valid.sum()),possible_subsets=len(sets),
                    available=avg(valid),valid_pairs=len(distance),possible_pairs=len(lo),
                    mean_tv=avg(distance),mean_tv_both_release=avg(distance[both]) if part!="budget" else None,
                    mean_tv_common_release=avg(distance[common_release]) if part!="budget" else None,
                    mean_tv_to_full15=avg(ref_dist),mean_reserve=avg(reserve),full_reserve=avg(~positive),
                    policy_reserve_or_incomplete=(int((~positive).sum())+int((~valid).sum()))/len(sets),
                    marked_unconditional=avg(award),
                    marked_conditional=avg(award[positive]/(1-reserve[positive])) if part!="budget" else None,
                    both_fully_held_pairs=int(held.sum()) if part!="budget" else None,
                    compared_to_full15=len(ref_dist),both_release_pairs=int(both.sum()) if part!="budget" else None))
                if m==15:
                    continue
                budget=1000+100*k if part=="budget" else POOL_BUDGET[part]
                samples={"all_valid":distance}
                if part!="budget":
                    samples["both_release"]=distance[both]
                    samples["both_held"]=distance[held]
                    samples["only_one_releases"]=distance[~(both|held)]
                for rule,data in samples.items():
                    levels=np.searchsorted(np.sort(data),VALS,side="right")
                    for percent,hits in enumerate(levels):
                        curves.append(dict(**labels2,scope=rule,tv_percent=percent,redistribution_amount=money(VALS[percent],budget),
                                           pairs=len(data),hits=int(hits),consistency=(hits/len(data)) if len(data) else None))
                if idx<2:
                    partial.append((distance,keep))
            if m!=15:
                aligned=partial[0][1]&partial[1][1]
                ar=partial[0][0][aligned[partial[0][1]]]
                mr=partial[1][0][aligned[partial[1][1]]]
                for a,b in product(SHOW,repeat=2):
                    passes=np.count_nonzero((ar<=VALS[a])&(mr<=VALS[b]))
                    shared_curves.append(dict(**labels,m=m,method=method,anchor_tv_percent=a,model_tv_percent=b,
                                               paired_valid=len(ar),joint_success=passes,consistency=passes/len(ar) if len(ar) else None))
    return team,cost,curves,shared_curves


def contrasts(team):
    indexed=defaultdict(dict)
    for row in team:
        fields=("team","cohort","target","part")
        indexed[tuple(row[k] for k in fields)][row["method"],row["m"]]=row
    for (team_id,cohort,target,part),lookup in indexed.items():
        for view in ("aggregation","scale"):
            combinations_to_compare=(
                [((METHODS[0],m),(METHODS[1],m)) for m in SIZES]
                if view=="aggregation" else
                [((method,b),(method,a)) for method in METHODS for a,b in combinations(SIZES[:-1],2)]
            )
            for (method,m),(refmethod,refm) in combinations_to_compare:
                fixed=dict(team=team_id,cohort=cohort,target=target,part=part,view=view,m=m,reference_m=refm,
                           method=method,reference_method=refmethod)
                a,b=lookup[method,m],lookup[refmethod,refm]
                fields=("mean_tv","mean_tv_both_release","mean_tv_common_release","mean_tv_to_full15",
                        "mean_reserve","full_reserve","available","marked_unconditional","marked_conditional")
                yield dict(**fixed,**{key:a[key]-b[key] if a[key] is not None and b[key] is not None else None for key in fields})


def curve_summaries(curves, group_fields, coordinates):
    grouped=defaultdict(list)
    for r in curves:
        grouped[tuple(r[k] for k in (*group_fields,*coordinates))].append(r)
    for labels, group in sorted(grouped.items()):
        assert len({r["team"] for r in group})==len(group)
        values=[r["consistency"] for r in group if r["consistency"] is not None]
        ids=dict(zip((*group_fields,*coordinates),labels))
        selected="tv_percent" not in ids or ids["tv_percent"] in SHOW
        mean=avg(values)
        n,_,low,high=descriptive(values) if selected else (len(values),0,None,None)
        yield dict(**ids,eligible_teams=n,total_teams=len(group),consistency=mean,
                   exceedance=1-mean if mean is not None else None,low=low,high=high)


def empirical_frontier(curves, costs):
    """Descriptive frontier of joint A/M evaluation costs and historical consistency."""
    cb=defaultdict(list)
    for r in costs:
        labels=(r["cohort"],r["target"],r["m"])
        cb[labels].append(r["primary_incremental_calls"])
    domain=defaultdict(list)
    for row in curves:
        if row["scope"]!="all_valid" or row["method"]!="signed_mean":
            continue
        domain[tuple(row[k] for k in ("cohort","target","part","tv_percent"))].append(row)
    for labels,block in sorted(domain.items()):
        if not all(r["consistency"] is not None for r in block):
            continue
        for r in block:
            def cost(row):
                return avg(cb[row["cohort"],row["target"],row["m"]])
            dominated=any(cost(a)<=cost(r) and a["consistency"]>=r["consistency"] and
                          (cost(a)<cost(r) or a["consistency"]>r["consistency"]) for a in block)
            yield dict(**r,mean_shared_incremental_calls=cost(r),empirically_dominated=int(dominated),
                        validation="descriptive_only")
