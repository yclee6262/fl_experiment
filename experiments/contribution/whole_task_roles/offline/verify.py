"""Independent numerical audit for the stage-four offline results."""

import argparse
from collections import defaultdict, Counter
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from .inputs import FORMAL, Sources, digest


def scalar_pool(scores):
    if any(not np.isfinite(x) for x in scores):
        return None
    pos=np.array([x if x>1e-10 else 0. for x in scores])
    total=sum(pos)
    return np.r_[pos/total,0.] if total>0 else np.r_[pos,1.]


def independent_pairs(m):
    subsets=list(combinations(range(15),m))
    index={v:i for i,v in enumerate(subsets)}
    pairs=[(i,index[t]) for i,s in enumerate(subsets)
           for t in combinations(tuple(p for p in range(15) if p not in s),m) if s<t]
    return subsets,np.asarray(pairs,int).reshape(-1,2)


def vectors(all_scores,subsets,m,method):
    result=[]
    k=all_scores.shape[-1]
    for s in subsets:
        selected=all_scores[list(s)]
        pools=[]
        for role in (0,1):
            data=selected[:,role]
            if not np.isfinite(data).all():
                v=np.full(k+1,np.nan)
            elif method=="signed_mean":
                v=scalar_pool(np.sum(data,axis=0)/m)
            else:
                v=sum(scalar_pool(row) for row in data)/m
            pools.append(v)
        combined=(pools[0]+pools[1])/2
        budget=(combined*1000+np.r_[np.repeat(100,k),0])/(1000+100*k)
        result.append([*pools,combined,budget])
    return np.array(result).transpose(1,0,2)


def match(actual, expected, tol=1e-12):
    if expected is None:
        assert actual=="",actual
    else:
        np.testing.assert_allclose(float(actual),expected,rtol=0,atol=tol)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    out=cli.parse_args().directory
    src=Sources()
    receipt=src.json(out/"manifest.json")
    assert receipt["new_model_queries"]==0
    for name,h in receipt["inputs"].items():
        if not Path(name).exists() and Path(name).name.endswith("n5_prior.txt"):
            src.record(out/"N5_terminal_audit_source.txt",h)
        else:
            src.record(name,h)
    for name,h in receipt["source_code"].items():
        src.record(name,h)
    for name,h in receipt["outputs"].items():
        src.record(out/name,h)

    costs=src.csv(out/"W3_totals.csv")
    for row in costs:
        pkg=row["package"]
        real=src.json(FORMAL/pkg/"independent_acceptance.json")["counts"]
        assert real["cases"]==int(row["cases"])
        for key,ref in (("anchor_calls","search_anchor"),("model_calls","search_model"),
                        ("joint_calls","search_joint"),("replay_calls","replay"),("original_endpoint_calls","base_queries")):
            assert int(row[key])==real[ref]
        orig=int(row["original_delivery_calls"])
        incremental=int(row["primary_incremental_calls"])
        assert incremental==real["search_anchor"]+real["search_model"]+int(row["anchor_peer_calls"])+int(row["model_peer_calls"])+real["base_queries"]
        assert (real["archived_delivery"] if pkg in ("E1","E2") else real["delivery"])==orig
        assert int(row["candidate_total_calls"])==orig+incremental
        match(row["ratio_of_total_candidate_to_delivery_calls"],(orig+incremental)/orig)
    for r in src.csv(out/"W3_crossings.csv"):
        s,q,f=(float(r[k]) for k in ("one_time_bytes","per_task_bytes","reference_once_bytes"))
        if r["first_at_or_above"]:
            t=int(r["first_at_or_above"])
            assert s+t*q>=f-1e-9 and (t==1 or s+(t-1)*q<f+1e-9)
        else:
            assert s+q<f and q<=float(r["reference_per_task_bytes"])

    # Independent allocation arithmetic operates on stored signed scores, never a solver.
    teams=defaultdict(list)
    weights={row["package"]+" "+row["key"]:row for row in src.csv(out/"W1_per_case.csv")}
    assertion_count=0
    for pkg in ("E1","E2","E3"):
        m=src.json(FORMAL/pkg/"manifest.json")
        for key in m["outputs"]:
            with gzip.open(FORMAL/pkg/(key+".json.gz"),"rt") as stream:
                job=json.load(stream)
            expected=[1/len(job["roster"])]*len(job["roster"])
            assert job["alpha"]==expected
            row=weights[pkg+" "+key]
            assert int(row["scored"])==sum(o["roles"][role].get("scores",{}).get("peer_delta") is not None
                                           for o in job["roles"] for role in ("anchor","model","joint"))
            if pkg=="E3":
                scores=[[o["roles"][role].get("scores",{}).get("peer_delta") for o in job["roles"]]
                         for role in ("anchor","model")]
                teams[job["team"],job["target"]].append((job["r"],job["w"],scores))
    summaries={(e["team"],float(e["target"]),int(e["m"]),e["method"],e["part"]):e for e in src.csv(out/"W2_team.csv")}
    cdf={(e["team"],float(e["target"]),int(e["m"]),e["method"],e["part"],e["scope"],int(e["tv_percent"])):e
         for e in src.csv(out/"W4_team_curve.csv")}
    group_check=defaultdict(list)
    grids={m:independent_pairs(m) for m in (1,3,5,15)}
    for key,team in teams.items():
        data=np.array([x[-1] for x in sorted(team)],float)
        assert len(data)==15
        for m,(subsets,grid) in grids.items():
            for method in ("signed_mean","allocation_mean"):
                parts=vectors(data,subsets,m,method)
                for part,x in zip(("anchor","model","bonus","budget"),parts,strict=True):
                    row=summaries[*key,m,method,part]
                    valid=np.isfinite(x).all(axis=1)
                    assert np.max(abs(x[valid].sum(axis=1)-1.),initial=0)<=1e-12
                    assert int(row["valid_subsets"])==int(valid.sum())
                    lo,hi=grid.T
                    usable=valid[lo]&valid[hi]
                    left,right=lo[usable],hi[usable]
                    d=np.minimum(1.,np.linalg.norm(x[left]-x[right],ord=1,axis=1)/2)
                    assert int(row["valid_pairs"])==len(d)
                    match(row["mean_tv"],d.mean() if len(d) else None)
                    reserve=x[valid,-1]>=1-1e-12
                    match(row["full_reserve"],reserve.mean() if len(reserve) else None)
                    if m==15:
                        assert len(grid)==0 and row["mean_tv_to_full15"]==""
                        continue
                    given=cdf[*key,m,method,part,"all_valid",0]
                    assert int(given["pairs"])==len(d)
                    for percentage in (0,10,20,33,50,90,100):
                        cut=np.linspace(0,1,101)[percentage]
                        prior=cdf[*key,m,method,part,"all_valid",percentage]
                        expected=int(np.count_nonzero(d<=cut))
                        # Different summation orders can cross a grid point at floating-point roundoff.
                        margins=np.count_nonzero(abs(d-cut)<=5e-15)
                        assert abs(int(prior["hits"])-expected)<=margins
                        k=data.shape[-1]
                        budget=1000+100*k if part=="budget" else 1000 if part=="bonus" else 500
                        match(prior["redistribution_amount"],cut*budget)
                        if percentage in (10,20,50):
                            group_check[(row["cohort"],*key[1:],m,method,part,percentage)].append(float(prior["consistency"]) if len(d) else None)
                        assertion_count+=1
    assert len(teams)==40 and all(r[2]!=15 for r in cdf)
    for r in src.csv(out/"W4_cdf.csv"):
        if r["scope"]!="all_valid" or int(r["tv_percent"]) not in (10,20,50):
            continue
        ids=(r["cohort"],float(r["target"]),int(r["m"]),r["method"],r["part"],int(r["tv_percent"]))
        points=[value for value in group_check[ids] if value is not None]
        assert len(points)==int(r["eligible_teams"])
        match(r["consistency"],np.mean(points) if points else None)
    team_index=summaries
    for r in src.csv(out/"W2_paired_team.csv"):
        ids=(r["team"],float(r["target"]))
        lhs=team_index[*ids,int(r["m"]),r["method"],r["part"]]
        rhs=team_index[*ids,int(r["reference_m"]),r["reference_method"],r["part"]]
        a,b=lhs["mean_tv"],rhs["mean_tv"]
        match(r["mean_tv"],float(a)-float(b) if a and b else None)
    readiness=src.json(out/"W4_policy_readiness.json")
    assert readiness["validated_candidates"]==0
    assert readiness["formal_eligibility"]["state"]=="unconfigured"
    assert readiness["no_validated_candidates_example"]["role_bonus"]=="reserve"
    expected={"N3_T0":30,"N3_T0p5":30,"N4_comparisons":12,"N5_cases":180,"N6_D10":4,"N6_historical_45":45}
    for stem,n in expected.items():
        assert len(src.csv(out/(stem+".csv")))==n
    accepted=dict(passed=True,new_model_queries=0,source_files=len(receipt["inputs"]),
                  accepted_manifests=3,crossed_team_targets=len(teams),allocation_and_m_comparisons=len(summaries),
                  independent_ecdf_checks=assertion_count,cost_crossings=len(src.csv(out/"W3_crossings.csv")),
                  benchmark_expected_rows=expected,manifest_sha256=digest(out/"manifest.json"),
                  validator_sha256=digest(Path(__file__)))
    with (out/"independent_acceptance.json").open("x") as handle:
        json.dump(accepted,handle,indent=2)
        handle.write("\n")
    print(accepted,flush=True)


if __name__=="__main__":
    main()
