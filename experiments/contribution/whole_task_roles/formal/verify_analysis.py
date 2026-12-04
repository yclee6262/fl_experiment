"""Rebuild key tables independently from verified formal artifacts."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.contribution.whole_task_roles.formal.run import read, sha, zipped_read


def csv_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def payout(scores):
    if any(value is None or not np.isfinite(value) for value in scores):
        return None
    positive = [v if v > 1e-10 else 0.0 for v in scores]
    total = sum(positive)
    return np.asarray([v/total for v in positive]+[0.]) if total else np.asarray([0.]*len(scores)+[1.])


def unit_vectors(job, judge):
    return [
        payout([owner["roles"][role].get("scores", {}).get(judge+"_delta") for owner in job["roles"]])
        for role in ("anchor","model")
    ]


def settle_parts(values, size):
    a,m=values
    if a is None or m is None:
        return [a,m,None,None]
    combined=(a+m)/2
    return [a,m,combined,np.r_[np.full(size,100),0]+1000*combined]


def optional(row, field, expected):
    if expected is None:
        assert row[field]=="",(field,row[field])
    else:
        np.testing.assert_allclose(float(row[field]),expected,rtol=0,atol=1e-11)


def projection_failure_count(rows):
    return sum(r["status"]=="missing" and r["reason"]=="panel_geometry_or_loss_mismatch" for r in rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    analysis=root/"analysis"
    report=read(analysis/"manifest.json")
    for name, expected in report["files"].items():
        assert sha(analysis/name)==expected
    pools={(row["package"],row["key"],row["part"]):row for row in csv_rows(analysis/"pools.csv")}
    teams=defaultdict(list)
    parts=("anchor","model","bonus","budget")
    counted=0
    for package in ("E1","E2","E3"):
        manifest=read(root/package/"manifest.json")
        case_path=root/package
        for key in manifest["outputs"]:
            job=zipped_read(case_path/(key+".json.gz"))
            k=len(job["roster"])
            for judge in ("peer","full"):
                vectors=settle_parts(unit_vectors(job,judge),k)
                for name, vector in zip(parts,vectors,strict=True):
                    actual=pools[package,key,name][judge]
                    if vector is None:
                        assert actual==""
                    else:
                        if name=="budget":
                            assert abs(vector.sum()-(100*k+1000))<=1e-10
                            vector=vector/(100*k+1000)
                        assert abs(sum(vector)-1)<=1e-12
                        np.testing.assert_allclose(json.loads(actual),vector,rtol=0,atol=1e-12)
            if package=="E3":
                scores=[[o["roles"][role].get("scores",{}).get("peer_delta") for o in job["roles"]] for role in parts[:2]]
                teams[job["team"],job["target"]].append((job["r"],job["w"],scores))
            counted+=1
    assert counted==960 and len(teams)==40
    start={(row["team"],float(row["target"]),int(row["m"]),row["method"],row["part"]):row
           for row in csv_rows(analysis/"start_team.csv")}
    grids={}
    for m in (1,3,5,15):
        subsets=list(combinations(range(15),m))
        index={s:i for i,s in enumerate(subsets)}
        left,right=[],[]
        if m<15:
            # Enumerate complements directly and keep the lexicographic half.
            for i,s in enumerate(subsets):
                complement=tuple(j for j in range(15) if j not in s)
                for v in combinations(complement,m):
                    if s<v:
                        left.append(i)
                        right.append(index[v])
        grids[m]=subsets,np.asarray(left,int),np.asarray(right,int)
    for key, group in teams.items():
        data=np.array([row[-1] for row in sorted(group)],float)
        assert len(data)==15
        k=data.shape[-1]
        for m,(subsets,left,right) in grids.items():
            for method in ("signed_mean","allocation_mean"):
                sample=[]
                for ids in subsets:
                    each=[]
                    for role in range(2):
                        vals=data[list(ids),role,:]
                        if not np.isfinite(vals).all():
                            each.append(None)
                        elif method=="allocation_mean":
                            each.append(sum(payout(v) for v in vals)/m)
                        else:
                            each.append(payout(vals.sum(axis=0)/m))
                    sample.append(settle_parts(each,k))
                for i,part in enumerate(parts):
                    vectors=np.array([v[i] if v[i] is not None else [np.nan]*(k+1) for v in sample])
                    if part=="budget":
                        vectors/=1000+100*k
                    valid=np.isfinite(vectors).all(axis=-1)
                    assert np.allclose(vectors[valid].sum(axis=-1),1,atol=1e-12,rtol=0)
                    paired=valid[left]&valid[right]
                    row=start[*key,m,method,part]
                    assert int(row["valid_subsets"])==sum(valid) and int(row["valid_pairs"])==sum(paired)
                    differences=np.linalg.norm(vectors[left[paired]]-vectors[right[paired]],ord=1,axis=1)
                    optional(row,"tv_disjoint",differences.mean()/2 if len(differences) else None)
                    optional(row,"reserve_all",np.mean(abs(1-vectors[valid,-1])<=1e-12) if any(valid) else None)
                    if m==15:
                        assert row["tv_to_full15"]==""
    # Rebuild all primary TV and reserve group estimates and percentile intervals.
    for row in csv_rows(analysis/"start_intervals.csv"):
        field=row["metric"]
        if field not in ("tv_disjoint","reserve_all"):
            continue
        records=sorted((r for r in start.values() if all(row[k]==r[k] for k in ("cohort","target","m","method","part"))),
                       key=lambda r:r["team"])
        values=np.asarray([float(r[field]) for r in records if r[field]!=""])
        n=len(values)
        assert n==int(row["n"])
        optional(row,"mean",values.mean() if n else None)
        if n:
            # Using the frozen multinomial resamples, reconstruct the interval with elementwise sums.
            distribution=(bootstrap(n)*values).sum(axis=1)/n
            expected=np.percentile(distribution,[2.5,97.5])
        else:
            expected=(None,None)
        optional(row,"low",expected[0])
        optional(row,"high",expected[1])
    arms=csv_rows(analysis/"arms.csv")
    assert len(arms)==report["derived_arms"]
    assert all(row["true_error"]=="" for row in arms if row["status"]!="valid")
    grouped=defaultdict(list)
    for row in arms:
        if row["moved"]!="":
            grouped[tuple(row[k] for k in ("package","dimension","rho","target","engine","role"))].append(row)
    for row in csv_rows(analysis/"E6_rates.csv"):
        group=grouped[tuple(row[k] for k in ("package","dimension","rho","target","engine","role"))]
        assert int(row["observations"])==len(group)
        optional(row,"moved",sum(int(v["moved"]) for v in group)/len(group))
    receipt=dict(passed=True,cases=960,crossed_teams=40,start_team_rows=len(start),pool_rows=len(pools),
        projection_groups=len(grouped),recorded_geometry_rejections=projection_failure_count(arms),
        manifest_sha256=sha(analysis/"manifest.json"),validator_sha256=sha(Path(__file__)),model_queries_added=0)
    with (analysis/"independent_acceptance.json").open("x") as handle:
        json.dump(receipt,handle,indent=2)
        handle.write("\n")
    print(receipt,flush=True)


from functools import lru_cache


@lru_cache
def bootstrap(n):
    return np.random.default_rng(20261130).multinomial(n,[1/n]*n,200000)


if __name__=="__main__":
    main()
