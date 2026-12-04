"""Summarize descriptive candidate scales under illustrative consistency and call limits."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

from experiments.contribution.whole_task_roles.formal.statistics import write_csv

from .inputs import Sources, digest


CONSISTENCY_LEVELS=(.10,.25,.50,.80,.95)
SHOWN_TV=(10,20,50)
COST_FIELDS={"anchor":("anchor_calls","anchor_peer_calls","original_endpoint_calls"),
             "model":("model_calls","model_peer_calls","original_endpoint_calls"),
             "bonus":("primary_incremental_calls",),
             "joint_acceptance":("primary_incremental_calls",)}


def descriptive_selection(options,min_consistency,max_cost):
    """An empirical screen only. Missing consistency cannot produce a candidate."""
    candidates=[r for r in options if r["h"] is not None and
                r["h"]>=min_consistency and r["calls"]<=max_cost]
    return min(candidates,key=lambda r:(r["calls"],r["m"]),default=None)


def rows_for_scopes(cdf,joint,costs):
    index=defaultdict(list)
    totals=defaultdict(list)
    for r in costs:
        totals[r["cohort"],r["target"],int(r["m"])].append(r)
    for r in cdf:
        if int(r["tv_percent"]) not in SHOWN_TV or r["part"] not in ("anchor","model","bonus"):
            continue
        if r["scope"] not in ("all_valid","both_release"):
            continue
        key=(r["cohort"],r["target"],r["method"],r["part"],r["scope"],r["tv_percent"],"")
        index[key].append(r)
    for r in joint:
        key=(r["cohort"],r["target"],r["method"],"joint_acceptance","all_valid",
             r["anchor_tv_percent"],r["model_tv_percent"])
        index[key].append(r)
    for fields,records in sorted(index.items()):
        assert {int(r["m"]) for r in records}=={1,3,5}
        cohort,target,method,part,scope,tv,model_tv=fields
        options=[]
        for r in records:
            m=int(r["m"])
            group=totals[cohort,target,m]
            calls=sum(sum(float(row[k]) for k in COST_FIELDS[part]) for row in group)/len(group)
            opts=dict(m=m,calls=calls,h=float(r["consistency"]) if r["consistency"] else None,
                      team_n=int(r["eligible_teams"]),lo=r["low"],hi=r["high"])
            options.append(opts)
        labels=dict(cohort=cohort,target=target,method=method,part=part,scope=scope,
                    anchor_or_pool_tv_percent=int(tv),model_tv_percent=int(model_tv) if model_tv else None,
                    evidence="descriptive_only")
        opts=[r for r in options if r["h"] is not None]
        for row in options:
            dominated=row["h"] is not None and any(
                other["h"]>=row["h"] and other["calls"]<=row["calls"] and
                (other["h"]>row["h"] or other["calls"]<row["calls"]) for other in opts)
            yield "frontier",dict(**labels,**row,dominated=int(dominated) if row["h"] is not None else None)
        for budget_option,required in product(options,CONSISTENCY_LEVELS):
            limit=budget_option["calls"]
            candidate=descriptive_selection(opts,required,limit)
            yield "selection",dict(**labels,minimum_empirical_consistency=required,
                                   illustrative_cost_limit=limit,limit_named_after_m=budget_option["m"],
                                   candidate_m=candidate["m"] if candidate else None,
                                   candidate_calls=candidate["calls"] if candidate else None,
                                   observed_consistency=candidate["h"] if candidate else None,
                                   eligible_teams=candidate["team_n"] if candidate else None,
                                   outcome="descriptive_candidate" if candidate else "no_descriptive_candidate")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    root=cli.parse_args().directory
    sources=Sources()
    receipt=sources.json(root/"independent_acceptance.json")
    manifest=sources.json(root/"manifest.json",receipt["manifest_sha256"])
    assert receipt["passed"] and receipt["new_model_queries"]==0
    cdf,joint,costs=[sources.csv(root/name,manifest["outputs"][name]) for name in
                     ("W4_cdf.csv","W4_joint_intervals.csv","W3_multistart_team.csv")]
    output=root/"requirements"
    output.mkdir()
    results=defaultdict(list)
    for kind,row in rows_for_scopes(cdf,joint,costs):
        results[kind].append(row)
    for key,value in results.items():
        write_csv(output/(key+".csv"),value)
    report=dict(new_model_queries=0,inputs=sources.hashes,code_sha256=digest(Path(__file__)),
                outputs={path.name:digest(path) for path in output.glob("*.csv")},
                screens=len(results["selection"]),
                state="illustrative_only_no_formal_acceptance_parameters")
    (output/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
