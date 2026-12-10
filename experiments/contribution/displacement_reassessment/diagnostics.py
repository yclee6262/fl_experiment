"""Analyze sensitivity and single-start allocation from completed I2-H-S outputs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .analyze import allocate, read, truth
from .geometry import feasible


def coefficient_diagnostics(revision, out):
    old = pd.read_csv(revision/"results/R2-anchor-supplement/anchor-scores.csv",
                      float_precision="round_trip").set_index(["package","key","owner"])
    arms, cases = [], []
    for case in read(out/"coefficient-cases.json"):
        pkg,key = case["package"],case["key"]
        t = float(old.loc[(pkg,key,case["arms"][0]["owner"]),"target"])
        original = truth(case["delivery"],t)
        vectors = []
        for a in case["arms"]:
            shifted = a["shifted_point"]
            shift_ok = None if shifted is None else feasible(np.asarray(shifted))
            s0 = truth(a["point"],t)-original if a["box_valid"] else np.nan
            s1 = truth(shifted,t)-original if shift_ok else np.nan
            score = float(old.loc[(pkg,key,a["owner"]),"truth"])
            vectors.append((s0,s1,score))
            arms.append(dict(package=pkg,key=key,owner=a["owner"],rank=case["rank"],K=case["K"],
                             identified=case["recovery"]=="identified",box_valid=a["box_valid"],
                             reduced_span_valid=a["reduced_span_valid"],shifted_box_valid=shift_ok,
                             anchor_role_score_truth=score,raw_subtraction_score_truth=s0,shifted_score_truth=s1))
        s0,s1,existing=np.asarray(vectors).T
        tv0 = np.abs(allocate(s0)-allocate(existing)).sum()/2 if np.isfinite([s0,existing]).all() else np.nan
        tv1 = np.abs(allocate(s0)-allocate(s1)).sum()/2 if np.isfinite([s0,s1]).all() else np.nan
        cases.append(dict(package=pkg,key=key,rank=case["rank"],K=case["K"],recovery=case["recovery"],
                          to_whole_truth_tv=tv0,unit_null_shift_truth_tv=tv1))
    return pd.DataFrame(arms),pd.DataFrame(cases)


def matched_stability(scored):
    df = scored[(scored.package=="E3") & (scored.role=="anchor")].copy()
    methods = ["whole","cumulative","projection","last_local"]
    complete=(df.groupby(["key","method"],as_index=False)
              .agg(count=("score_external","count"),truth=("score_truth","count"),K=("K","first")))
    coverage = complete[(complete["truth"]==complete.K)&(complete["count"]==complete.K)]
    intersections = {"all3":methods[:3],"all4":methods}
    out = []
    for name,selected in intersections.items():
        ok=set.intersection(*(set(coverage[coverage.method==m].key) for m in selected))
        for (team,t,method),g in df[df.key.isin(ok)&df.method.isin(selected)].groupby(["team","target","method"]):
            for judge in ("score_truth","score_external"):
                vec=g.pivot(index="key",columns="owner",values=judge).to_numpy()
                if len(vec)<2:
                    continue
                a,b=np.asarray(list(combinations(range(len(vec)),2))).T
                vectors=np.array([allocate(s) for s in vec])
                dist=np.abs(vectors[a]-vectors[b]).sum(1)/2
                out.append(dict(cohort=name,method=method,judge=judge,team=team,target=t,starts=len(vec),
                                pairs=len(dist),tv=float(dist.mean()),at20=float((dist<=.2).mean()),
                                at50=float((dist<=.5).mean()),
                                changed_set=((vec[a]>1e-10)!=(vec[b]>1e-10)).any(axis=1).mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision",type=Path,required=True)
    p.add_argument("--results",type=Path,required=True)
    a=p.parse_args()
    arms, cases = coefficient_diagnostics(a.revision,a.results)
    scores = pd.read_csv(a.results/"scores.csv")
    for name,table in [("coefficient-truth-arms",arms),("coefficient-truth-cases",cases),
                       ("common-single-start-stability",matched_stability(scores))]:
        with (a.results/(name+".csv")).open("x") as f:
            table.to_csv(f,index=False)
