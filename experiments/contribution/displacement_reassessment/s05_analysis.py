"""Describe the frozen S05 paired comparisons without further model evaluation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .analyze import allocate, dump, read, sha, sign
from .s05 import PROTOCOL, ROLES

JUDGES=("truth","full","pooled")
METHODS=("last","whole")


def write(df,path):
    with path.open("x") as f:
        df.to_csv(f,index=False,na_rep="N/A")


def case_rows(cases, plan):
    replay, arms, cost = [],[],[]
    for saved in plan:
        c=cases[saved["key"]]
        ids={k:c[k] for k in ("key","team","K","scenario","target")}
        rep=c["replay"]
        replay.append(dict(**ids,status="valid" if rep["valid"] else c.get("failure","not_reproduced"),
                           saved_point=rep.get("saved_end"),saved_loss=rep.get("saved_loss"),
                           replay_point=rep.get("run",{}).get("endpoint"),replay_loss=rep.get("run",{}).get("loss"),
                           point_error=rep.get("point_error"),loss_error=rep.get("loss_error"),
                           before_loss_error=rep.get("before_loss_error"),matched_wire=rep.get("checks",{}).get("same_wire"),
                           matched_attempt=rep.get("checks",{}).get("same_attempt")))
        by_arm={(a["owner"],a["role"]):a for a in c["arms"]}
        phase_cost={i:0 for i in ROLES}
        saved_cost={i:0 for i in ROLES}
        for i in saved["roster"]:
            for role in ROLES:
                row=dict(**ids,owner=i,role=role)
                item=by_arm.get((i,role))
                if not item:
                    arms.append(dict(**row,valid_endpoint=False,valid_common_scores=False,
                                     reason=c.get("failure","not_executed")))
                    continue
                info=item["run"]
                phase_cost[role]+=info["model_calls"]
                ref=item["whole"]
                saved_cost[role]+=ref["search_calls"]
                row.update(valid_endpoint=rep["valid"] and info["status"]=="valid",
                           valid_common_scores=rep["valid"] and "scores" in item,
                           reason=info.get("reason",item.get("score_error")),termination=info.get("termination"),
                           endpoint=info["endpoint"],archived_whole_endpoint=ref["endpoint"],
                           arm_model_calls=info["model_calls"],whole_model_calls=ref["search_calls"],
                           M_reduced_search_objective_delta=item.get("M_reduced_search_objective_delta"),
                           M_reduced_objective_at_cf_error=item.get("M_reduced_objective_at_cf_error"))
                for j in JUDGES:
                    row[f"last_{j}"]=item.get("scores",{}).get(j)
                    row[f"whole_{j}"]=ref["scores"][j]
                row["whole_peer_reference"]=ref["scores"]["peer"]
                arms.append(row)
        whole_endpoint=(sum(v["whole"]["endpoint_calls"] for v in c["arms"])
                        +c.get("whole_original_endpoint_scoring",0))
        cost.append(dict(**ids,**{f"local_{k}":v for k,v in phase_cost.items()},
                         **{f"whole_{k}":v for k,v in saved_cost.items()},**c["cost"],
                         original_search=c.get("original_search_calls"),original_winner=c.get("original_winner_calls"),
                         whole_archived_endpoint_scoring=whole_endpoint,
                         common_scoring_cache_hits=sum(c.get("scoring",{}).get("reuse",{}).values()),
                         saved_whole_endpoints=len(c["arms"])))
    return pd.DataFrame(replay),pd.DataFrame(arms),pd.DataFrame(cost)


def allocation_comparison(arms):
    summary=[]; evaluation=[]; paired=[]; person=[]; joint=[]
    valid=arms[arms.valid_common_scores]
    levels=[("all",valid),*[(f"{s}/{t:g}",g) for (s,t),g in valid.groupby(["scenario","target"])]]
    for label,group in levels:
        for role,d in group.groupby("role"):
            for method in METHODS:
                for judge in JUDGES:
                    a=d[f"{method}_{judge}"].to_numpy()
                    if not len(a):
                        continue
                    states=sign(a)
                    summary.append(dict(stratum=label,method=method,judge=judge,role=role,n=len(a),
                                        positive=int((states>0).sum()),zero=int((states==0).sum()),
                                        negative=int((states<0).sum()),mean=a.mean(),min=a.min(),
                                        q25=np.quantile(a,.25),median=np.median(a),q75=np.quantile(a,.75),
                                        max=a.max(),mean_abs_score=abs(a).mean(),median_abs_score=np.median(abs(a))))
    for (key,role),g in valid.groupby(["key","role"]):
        if len(g)!=g.K.iloc[0]:
            continue
        g=g.sort_values("owner")
        base=dict(key=key,role=role,K=len(g),scenario=g.scenario.iloc[0],target=g.target.iloc[0])
        for method in METHODS:
            ref=g[f"{method}_truth"].to_numpy()
            ref_q=allocate(ref)
            for judge in JUDGES:
                s=g[f"{method}_{judge}"].to_numpy()
                q=allocate(s)
                evaluation.append(dict(**base,method=method,judge=judge,
                    own_truth_tv=abs(q-ref_q).sum()/2,
                    sign_agreement=float((sign(s)==sign(ref)).mean()),
                    signed_mae=abs(s-ref).mean(),max_absolute_score_error=abs(s-ref).max(),
                    positive_mass=float(s[s>1e-10].sum()),truth_positive_mass=float(ref[ref>1e-10].sum()),
                    positive_count=int((s>1e-10).sum()),truth_positive_count=int((ref>1e-10).sum()),
                    positive_set_changed=bool(np.any((s>1e-10)!=(ref>1e-10))),
                    reserve=int(q[-1]),truth_reserve=int(ref_q[-1]),
                    score_vector=json.dumps(s.tolist()),truth_vector=json.dumps(ref.tolist()),
                    allocation=json.dumps(q.tolist()),truth_allocation=json.dumps(ref_q.tolist()),
                    owners=json.dumps(g.owner.tolist())))
        for judge in JUDGES:
            a,b=[g[f"{m}_{judge}"].to_numpy() for m in METHODS]
            pa,pb=allocate(a),allocate(b)
            ranking=None
            if len(set(a))>1 and len(set(b))>1:
                ranking=float(spearmanr(a,b).statistic)
            paired.append(dict(**base,judge=judge,tv=abs(pa-pb).sum()/2,
                               same_sign=float((sign(a)==sign(b)).mean()),rank_spearman=ranking,
                               positive_set_equal=bool(np.array_equal(a>1e-10,b>1e-10)),
                               last_reserve=int(pa[-1]),whole_reserve=int(pb[-1]),
                               last_positive_mass=float(a[a>1e-10].sum()),whole_positive_mass=float(b[b>1e-10].sum())))
            for i,sa,sb in zip(g.owner,a,b,strict=True):
                person.append(dict(**base,judge=judge,owner=i,last=sa,whole=sb))
    p=pd.DataFrame(paired)
    if not p.empty:
        for (key,judge),g in p[p.role.isin(["A","M"])].groupby(["key","judge"]):
            if len(g)!=2:
                continue
            a,m=[g[g.role==k].iloc[0] for k in ("A","M")]
            joint.append(dict(key=key,judge=judge,scenario=a.scenario,target=a.target,
                              anchor_tv=a.tv,model_tv=m.tv,combined_tv=(a.tv+m.tv)/2,
                              last_any_reserve=int(a.last_reserve or m.last_reserve),
                              whole_any_reserve=int(a.whole_reserve or m.whole_reserve),
                              last_both_reserve=int(a.last_reserve and m.last_reserve),
                              whole_both_reserve=int(a.whole_reserve and m.whole_reserve)))
    jarity=[]
    for (key,i),g in valid.groupby(["key","owner"]):
        if len(g)!=3:
            continue
        g=g.set_index("role")
        for judge in JUDGES:
            for method in METHODS:
                a,m,j=g.loc[["A","M","J"],f"{method}_{judge}"]
                jarity.append(dict(key=key,owner=i,scenario=g.scenario.iloc[0],target=g.target.iloc[0],judge=judge,
                                   method=method,A=a,M=m,J=j,residual=j-a-m))
    return {"score-distribution":pd.DataFrame(summary),"within-method-evaluator":pd.DataFrame(evaluation),
            "between-method-pairs":p,"between-method-owner-scores":pd.DataFrame(person),
            "combined-pool-comparison":pd.DataFrame(joint),"joint-nonadditivity":pd.DataFrame(jarity)}


def verify_counts(experiment, cases, replay, arms, cost):
    stages=Counter()
    per_case=Counter()
    with (experiment/"query-ledger.jsonl").open() as f:
        for seq,line in enumerate(f,1):
            call=json.loads(line)
            assert call["call"]==seq
            stages[call["stage"]]+=1
            per_case[call["key"],call["stage"]]+=1
    e=read(experiment/"execution.json")
    assert stages==Counter(e["counts"]) and sum(stages.values())==e["total"]
    assert all(stages[k]<=v for k,v in e["protocol"]["stage_caps_model_calls"].items())
    for c in cases.values():
        assert all(v==per_case[c["key"],stage] for stage,v in c["cost"].items())
        assert len(c["arms"])<=3*c["K"]
        for arm in c["arms"]:
            model_calls=sum(x["model_queries"] for x in arm["run"]["events"])
            assert arm["run"]["model_calls"]==model_calls
            assert arm["run"]["panel_count"]<=32
            assert "scores" not in arm or set(arm["scores"])==set(JUDGES)
    assert len(replay)==len(cost)==len(cases)
    assert set(arms.role)==set(ROLES)
    return dict(stages=dict(stages),total=sum(stages.values()),all_arms=len(arms),
                effective_arms=int(arms.valid_common_scores.sum()),
                replay_valid=int((replay.status=="valid").sum()),cost_reconciled=True,
                execution_sha256=sha(experiment/"execution.json"),ledger_sha256=sha(experiment/"query-ledger.jsonl"))


def run(result,frozen,output):
    plan=read(frozen/"S05-frozen-12.json")
    cases={v["key"]:read(result/"cases"/(v["key"]+".json")) for v in plan}
    replay,arms,cost=case_rows(cases,plan)
    tables=allocation_comparison(arms)
    verified=verify_counts(result,cases,replay,arms,cost)
    output.mkdir(parents=True,exist_ok=False)
    for label,df in {"replay":replay,"arms":arms,"costs":cost,**tables}.items():
        write(df,output/(label+".csv"))
    dump(verified,output/"verification.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    a=parser.parse_args()
    run(a.run,a.frozen,a.output_dir)
