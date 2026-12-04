"""Run only derived statistics for round-two stage four (W1–W4 and N3–N6)."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from experiments.contribution.whole_task_roles.formal.statistics import summaries, write_csv

from .benchmarks import check_rq2, followup, historical, original_rq1, qualification
from .inputs import FORMAL, REVISION, Sources, digest
from .scale import contrasts, curve_summaries, empirical_frontier, select_scale, team_results
from .weights_cost import eval_and_cost, group_costs, transmissions


def dump(path,payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir",type=Path,required=True)
    cli.add_argument("--n5-receipt",type=Path,required=True)
    args=cli.parse_args()
    out=args.output_dir
    out.mkdir(exist_ok=False,parents=True)
    sources=Sources()
    sources.record(Path(__file__).with_name("protocol.json"))
    originals={key:(case,results) for key,case,results,_ in sources.task8()}
    r1=original_rq1(sources,originals)
    nz,nz_diagnostics,nz_cases=followup(sources,"nonzero_full")
    n4,n4_diag,_=followup(sources,"small_shifts")
    n6,n6_diag,_=followup(sources,"d10_initializers")
    q1,q2=qualification(sources,originals,args.n5_receipt)
    r2=check_rq2(sources)
    historic=historical(sources)
    previous=sources.record(args.n5_receipt).read_bytes()
    (out/"N5_terminal_audit_source.txt").write_bytes(previous)
    w10=Path("outputs/alpha_weight_roles/task10_formal_v1")
    sources.json(w10/"analysis"/"statistics_acceptance.json")
    historical_shifts=[r for r in sources.csv(w10/"analysis"/"condition_diagnostics.csv") if r["regime"]=="single_shift"]
    assert len(historical_shifts)==180
    for name,rows in (("N3_T0",r1),("N3_T0p5",nz),("N3_T0p5_geometry",nz_diagnostics),("N4_comparisons",n4),("N4_qualification",n4_diag),
                      ("N4_historical_plus_0p5",historical_shifts),("N5_cases",q1),("N5_summary",q2),("N6_D10",n6),
                      ("N6_D10_case_diagnostics",n6_diag),("N6_historical_45",r2),("historical_600_games",historic)):
        write_csv(out/(name+".csv"),rows)
    print("N3–N6 archived tables rebuilt",flush=True)
    inputs_by_team=defaultdict(list)
    weights,cost,scoring=[],[],[]
    for pkg in ("E1","E2","E3"):
        for case in sources.roles(pkg):
            w,c,s=eval_and_cost(case,pkg)
            weights.append(w)
            cost.append(c)
            for owner in case["roles"]:
                for role,arm in owner["roles"].items():
                    f=arm.get("scores",{})
                    scoring.append(dict(package=pkg,key=case["key"],team=case.get("team",""),target=case["target"],
                                        owner=owner["owner"],marked=int(owner["owner"] in case["marked"]),
                                        role=role,full=f.get("full_delta"),peer=f.get("peer_delta"),status=arm["status"]))
            if pkg=="E3":
                labels={key:case[key] for key in ("team","target","r","w","roster","marked")}
                inputs_by_team[case["team"],case["target"]].append(dict(**labels,scores=s,cost=c))
        subset=[r for r in weights if r["package"]==pkg]
        print(pkg, len(subset),sum(r["scored"] for r in subset),flush=True)
    assert len(inputs_by_team)==40
    # The actual package has uniform alpha. Materially nonuniform cases need the fixed endpoint factorial branch.
    if any(not r["peer_original_equals_equal"] for r in weights):
        raise ValueError("Nonuniform alpha invalidates the uniform-cohort report")
    write_csv(out/"W1_per_case.csv",weights)
    wm=[]
    for pkg in ("E1","E2","E3"):
        g=[r for r in weights if r["package"]==pkg]
        wm.append(dict(package=pkg,cases=len(g),all_uniform=True,expected_arms=sum(r["expected_arms"] for r in g),
                       matched_endpoint_pairs=sum(r["complete_endpoint_losses"] for r in g),
                       max_alpha_dev=max(r["max_alpha_deviation"] for r in g),
                       max_renormalized_peer_diff=max(r["max_peer_renormalized_difference"] for r in g),
                       max_independently_recomputed_score_diff=max(max(r["max_recomputed_peer_difference"],r["max_recomputed_full_difference"]) for r in g),
                       factorial="duplicate_weight_columns"))
    write_csv(out/"W1_summary.csv",wm)
    write_csv(out/"W1_score_pairs.csv",scoring)
    write_csv(out/"W3_per_case.csv",cost)
    write_csv(out/"W3_stratified_intervals.csv",group_costs(cost))
    totals=[]
    for pkg in ("E1","E2","E3"):
        group=[r for r in cost if r["package"]==pkg]
        row=dict(package=pkg,cases=len(group))
        for k in group[0]:
            if k.endswith(("_calls","_panels","_seconds","_numeric_bytes")) or k=="preparation_existing_payload":
                row[k]=sum(r[k] for r in group)
        prep={r["preparation_id"]:r for r in group}
        row["unique_preparations"]=len(prep)
        for key in ("preparation_local_forward","preparation_local_backward"):
            row[key]=sum(r[key] for r in prep.values())
        row["ratio_of_total_candidate_to_delivery_calls"]=row["candidate_total_calls"]/row["original_delivery_calls"]
        totals.append(row)
    write_csv(out/"W3_totals.csv",totals)
    breakdown,cumulative=transmissions(cost,originals,{c["key"]:c for c in nz_cases})
    write_csv(out/"W3_crossings.csv",breakdown)
    write_csv(out/"W3_cumulative.csv",cumulative)
    diag=[]
    for pkg in ("E4","E5","analysis"):
        root=FORMAL/pkg
        receipt=sources.json(root/"independent_acceptance.json")
        sources.json(root/"manifest.json",receipt["manifest_sha256"])
        counts=receipt.get("counts",{})
        search=sum(counts.get("search_"+r,0) for r in ("anchor","model","joint"))
        score=counts.get("peer_queries",0)+counts.get("diagnostic_queries",0)
        diag.append(dict(package=pkg if pkg!="analysis" else "E6",added_search_calls=search,
                         added_endpoint_calls=score,replay_calls=counts.get("replay",0)))
    write_csv(out/"W3_sensitivity_research_cost.csv",diag)
    teams,costs,curves,joints=[],[],[],[]
    for k,group in sorted(inputs_by_team.items()):
        a,b,c,d=team_results(group)
        teams.extend(a)
        costs.extend(b)
        curves.extend(c)
        joints.extend(d)
    write_csv(out/"W2_team.csv",teams)
    deltas=list(contrasts(teams))
    write_csv(out/"W2_paired_team.csv",deltas)
    fields=("cohort","target","m","method","part")
    paired_fields=(*fields,"view","reference_method","reference_m")
    write_csv(out/"W2_intervals.csv",summaries(teams,fields,tuple(sorted(set(teams[0])-set(fields)-{"team"})),"team"))
    write_csv(out/"W2_paired_intervals.csv",summaries(deltas,paired_fields,tuple(sorted(set(deltas[0])-set(paired_fields)-{"team"})),"team"))
    write_csv(out/"W3_multistart_team.csv",costs)
    costfields=("cohort","target","m")
    write_csv(out/"W3_multistart_intervals.csv",summaries(costs,costfields,tuple(sorted(set(costs[0])-set(costfields)-{"team"})),"team"))
    write_csv(out/"W4_team_curve.csv",curves)
    write_csv(out/"W4_team_joint.csv",joints)
    cdf=list(curve_summaries(curves,(*fields,"scope"),("tv_percent",)))
    write_csv(out/"W4_cdf.csv",cdf)
    write_csv(out/"W4_joint_intervals.csv",curve_summaries(joints,fields[:-1],("anchor_tv_percent","model_tv_percent")))
    write_csv(out/"W4_cost_frontier.csv",empirical_frontier(cdf,costs))
    dump(out/"W4_policy_readiness.json",dict(formal_eligibility=select_scale([],None,500,None,None),
        no_validated_candidates_example=select_scale([],25.,500,.05,60000),
        illustrative_terms_only=True,validated_candidates=0,independent_repeated_m15=False))
    code=(*sorted(Path(__file__).parent.glob("*.py")),
          Path("experiments/contribution/whole_task_roles/formal/statistics.py"))
    payload=dict(new_model_queries=0,python=platform.python_version(),numpy=np.__version__,
                 git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 worktree=subprocess.check_output(["git","status","--short"],text=True),
                 inputs=sources.hashes,phase_one_cases=sources.counts,source_code={str(k):digest(k) for k in code},
                 outputs={p.name:digest(p) for p in sorted(out.iterdir())})
    dump(out/"manifest.json",payload)
    print("W1–W4 archived analyses completed",flush=True)


if __name__=="__main__":
    main()
