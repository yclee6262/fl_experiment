"""Audit all empirical cost screens and frontier rows with separate predicates."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import math

from .inputs import Sources, digest


KEYS=("cohort","target","method","part","scope","anchor_or_pool_tv_percent","model_tv_percent")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    root=cli.parse_args().directory
    path=root/"requirements"
    src=Sources()
    m=src.json(path/"manifest.json")
    assert m["new_model_queries"]==0
    data={f:src.csv(path/f,m["outputs"][f]) for f in ("frontier.csv","selection.csv")}
    curves=src.csv(root/"W4_cdf.csv",m["inputs"][str(root/"W4_cdf.csv")])
    joints=src.csv(root/"W4_joint_intervals.csv",m["inputs"][str(root/"W4_joint_intervals.csv")])
    curve={(r["cohort"],r["target"],r["method"],r["part"],r["scope"],r["tv_percent"],"",r["m"]):r["consistency"] for r in curves}
    curve.update({(r["cohort"],r["target"],r["method"],"joint_acceptance","all_valid",r["anchor_tv_percent"],
                   r["model_tv_percent"],r["m"]):r["consistency"] for r in joints})
    groups=defaultdict(list)
    for r in data["frontier.csv"]:
        group=tuple(r[k] for k in KEYS)
        assert r["h"]==curve[*group,r["m"]]
        groups[group].append(r)
    selectable=Counter()
    for group,record in groups.items():
        defined=[r for r in record if r["h"]!=""]
        for r in defined:
            h,c=float(r["h"]),float(r["calls"])
            dominators=[a for a in defined if float(a["h"])>=h and float(a["calls"])<=c and
                        (float(a["h"])>h or float(a["calls"])<c)]
            assert bool(int(r["dominated"]))==bool(dominators)
    for r in data["selection.csv"]:
        group=groups[tuple(r[k] for k in KEYS)]
        cost,h=float(r["illustrative_cost_limit"]),float(r["minimum_empirical_consistency"])
        eligible=sorted((float(a["calls"]),int(a["m"])) for a in group
                        if float(a["calls"])<=cost and a["h"] and float(a["h"])>=h)
        if eligible:
            expected_cost, expected_scale=eligible[0]
            assert int(r["candidate_m"])==expected_scale
            assert math.isclose(float(r["candidate_calls"]),expected_cost,rel_tol=0,abs_tol=1e-12)
        else:
            assert not r["candidate_m"] and r["outcome"]=="no_descriptive_candidate"
        selectable[r["outcome"]]+=1
    assert len(data["selection.csv"])==m["screens"]
    with (path/"independent_acceptance.json").open("x") as stream:
        json.dump(dict(passed=True,new_model_queries=0,selection_counts=selectable,
                       frontier_rows=len(data["frontier.csv"]),manifest_sha256=digest(path/"manifest.json"),
                       validator_sha256=digest(Path(__file__))),stream,indent=2)
        stream.write("\n")


if __name__=="__main__":
    main()
