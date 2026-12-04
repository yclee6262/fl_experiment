"""W1 evaluator/endpoint audit and W3 query accounting without model execution."""

from collections import Counter, defaultdict
import math
import numpy as np

from experiments.contribution.whole_task_roles.formal.statistics import ROLES, avg, descriptive

from .inputs import REVISION, TASK8


def archived_search(case, capability, weights, original=False):
    events=[e for e in capability["events"] if e["counted"]]
    assert len(events)==capability["panel_evaluations"]
    queries=sum(e["model_queries"] for e in events)
    assert queries==capability["model_queries"]
    if original:
        residuals=np.abs(np.asarray([e["predictions"] for e in events])-case["target"])
        np.testing.assert_allclose(residuals @ weights,[e["loss"] for e in events],rtol=0,atol=1e-12)
    return queries,len(events)


def eval_and_cost(case,package):
    k=len(case["roster"])
    alpha=np.array(case["alpha"],float)
    assert np.all(alpha>=0) and abs(alpha.sum()-1)<1e-12
    uniform_error=float(np.max(abs(alpha-1/k)))
    if package=="E3":
        reps=[r for r in case["dual_replay"]]
        original=case["dual"]
        original_trace=original
    else:
        reps=[case["replay"]]
        original=case["original"]["engine_details"]
        original_trace=reps
    base=case["original_evaluation"]
    ids=case["roster"]
    assert [r["agent_id"] for r in base]==ids
    winning=next(x for x in original_trace if x["method"]==case["engine"])
    first=next(e for e in winning["events"] if e.get("X")==case["endpoint"] and e.get("loss")==winning["loss"])
    np.testing.assert_array_equal([x["loss"] for x in base],np.abs(np.asarray(first["predictions"])-case["target"]))
    for branch in original_trace:
        archived_search(case,branch,alpha,original=True)
    ledger=Counter(original_delivery_calls=sum(r["model_queries"] for r in original),
                   original_delivery_panels=sum(r["panel_evaluations"] for r in original),
                   original_delivery_seconds=sum(r["seconds"] for r in original),
                   original_endpoint_calls=k,
                   replay_calls=sum(r["model_queries"] for r in reps),
                   replay_panels=sum(r["panel_evaluations"] for r in reps),
                   replay_seconds=sum(r["seconds"] for r in reps),
                   package_wall_seconds=case["seconds"])
    # Incremental role costs exclude J, the additional own-model diagnostic and validation replay.
    scores=np.full((2,k),np.nan)
    diagnostic=[]
    full_error=peer_error=reweighted_error=0.
    for i, owner in enumerate(case["roles"]):
        assert owner["owner"]==ids[i]
        for role in ROLES:
            arm=owner["roles"][role]
            cf=arm.get("search")
            present=arm.get("scores",{})
            if cf:
                calls,panels=archived_search(case,cf,arm["alpha"])
                width=len(arm["model_ids"])
                assert calls<=width*arm["panel_cap"] and panels<=200
                ledger[role+"_calls"]+=calls
                ledger[role+"_panels"]+=panels
                ledger[role+"_search_seconds"]+=cf["seconds"]+arm.get("setup_seconds",0)
            peer_map={r["agent_id"]:r["loss"] for r in arm.get("endpoint_peer",[])}
            own_map={r["agent_id"]:r["loss"] for r in arm.get("endpoint_owner_diagnostic",[])}
            ledger[role+"_peer_calls"]+=len(peer_map)
            ledger[role+"_own_calls"]+=len(own_map)
            ledger[role+"_scoring_seconds_mixed"]+=arm.get("scoring_seconds",0)
            if present.get("peer_delta") is None:
                assert arm["status"]=="missing"
                diagnostic.append((role,False,False))
                continue
            assert len(own_map)==1 and set(peer_map)==set(ids)-{ids[i]}
            assert present["peer_ids"]==[r for r in ids if r!=ids[i]]
            alternative=peer_map|own_map
            diffs=np.array([alternative[j]-v["loss"] for j,v in zip(ids,base,strict=True)])
            mask=np.arange(k)!=i
            peer_weights=alpha[mask]/alpha[mask].sum()
            peer=float(diffs[mask].mean())
            original_peer=float(diffs[mask] @ peer_weights)
            full=float(diffs @ (alpha/alpha.sum()))
            peer_error=max(peer_error,abs(peer-present["peer_delta"]))
            full_error=max(full_error,abs(full-present["full_delta"]))
            reweighted_error=max(reweighted_error,abs(original_peer-peer))
            if role in ROLES[:2]:
                scores[ROLES.index(role),i]=present["peer_delta"]
            diagnostic.append((role,True,all(np.isfinite(diffs))))
    assert max(peer_error,full_error)<=1e-12
    roles=dict(expected_arms=len(diagnostic), scored=sum(v for _,v,_ in diagnostic),
               complete_endpoint_losses=sum(v for _,_,v in diagnostic))
    prep=case["preparation"]
    ledger["preparation_local_forward"]=prep["local_forward"]
    ledger["preparation_local_backward"]=prep["local_backward"]
    ledger["preparation_host_samples"]=prep.get("host_samples",0)
    ledger["preparation_existing_payload"]=prep.get("payload",0)
    ledger["primary_incremental_calls"]=sum(ledger[r+"_calls"]+ledger[r+"_peer_calls"] for r in ROLES[:2])+k
    ledger["candidate_total_calls"]=ledger["original_delivery_calls"]+ledger["primary_incremental_calls"]
    ledger["diagnostics_calls"]=sum(ledger[r+"_own_calls"] for r in ROLES)+ledger["joint_calls"]+ledger["joint_peer_calls"]
    ledger["primary_search_call_cap"]=200*k*(2*k-1)
    for key,val in list(ledger.items()):
        if key.endswith("_calls"):
            ledger[key.replace("_calls","_numeric_bytes")]=val*4*(case["dimension"]+1)
    labels=dict(package=package,key=case["key"],dimension=case["dimension"],rho=case["rho"],target=case["target"],
                engine=case["engine"],k=k,team=case.get("team",""),cohort="marked" if case["marked"] else "unmarked",
                preparation_id=case["preparation"].get("reuse_group",case["key"]),status=case["status"])
    weight=dict(**labels,**roles,original_alpha=" ".join(str(x) for x in alpha),max_alpha_deviation=uniform_error,
                msearch_weights=" and ".join(sorted({" ".join(str(x) for x in o["roles"]["model"].get("alpha",[])) for o in case["roles"]})),
                peer_original_equals_equal=uniform_error<=1e-14,max_peer_renormalized_difference=reweighted_error,
                max_recomputed_peer_difference=peer_error,max_recomputed_full_difference=full_error)
    cost=dict(**labels,**ledger, total_over_delivery=ledger["candidate_total_calls"]/ledger["original_delivery_calls"])
    if package!="E3":
        cost["original_delivery_numeric_bytes"]=case["original"]["transmitted_bytes"]
    return weight,cost,scores


def group_costs(rows):
    grouped=defaultdict(list)
    fields=("package","dimension","rho","target","cohort","engine","k")
    for r in rows:
        grouped[tuple(r[k] for k in fields)].append(r)
    for labels, group in grouped.items():
        for metric in (k for k in group[0] if k.endswith(("_calls","_panels","_seconds","_numeric_bytes","_forward","_backward")) or k=="total_over_delivery"):
            values=[float(r[metric]) for r in group]
            units=defaultdict(list)
            for r,val in zip(group,values,strict=True):
                units[r["team"] or r["key"]].append(val)
            n,mean,low,high=descriptive([avg(x) for x in units.values()])
            yield dict(zip(fields,labels),metric=metric,cases=len(group),n=n,total=sum(values),mean=mean,low=low,high=high)


def crossover(s,q,s_ref,q_ref):
    """First integer n>=1 at/above reference, and classify its slope direction."""
    gap,rate=s-s_ref,q-q_ref
    if gap+rate>=0:
        return 1, "already_at_or_above_at_one"
    if rate<=0:
        return None, "no_finite_positive_crossing"
    n=max(1,math.ceil(-gap/rate))
    return n,"crosses_from_below"


def transmissions(rows,task8_values,nonzero):
    totals=defaultdict(list)
    for r in rows:
        if r["package"]=="E3":
            continue
        key=r["key"]
        case,old=task8_values[key]
        d,rho=r["dimension"],r["rho"]
        blind=len(case["qualified_reports"])*len(case["blind_X"])*4*(d+1)
        if r["package"]=="E1":
            p=case["qualification_payload_bytes"]
            fa,fm=[old[m,0]["training_communication_bytes"] for m in ("fedavg_all","fedavg_selected")]
        else:
            case=nonzero[key]
            p=case["preparation_payload_bytes"]
            fa,fm=[case["rows"][m]["training_communication_bytes"] for m in ("fedavg_all","fedavg_selected")]
        assert p>=blind
        totals[r["package"],r["target"],d,rho].append((p,blind,fa,fm,r["original_delivery_numeric_bytes"],r["primary_incremental_numeric_bytes"]))
    result,detail=[],[]
    for (package,target,d,rho),rows in sorted(totals.items()):
        p,b,fa,fm,s,extra=np.mean(rows,axis=0)
        for reuse,fixed in (("redo",0.),("reuse_blind_only",b),("reuse_all_preparation",p)):
            for procedure, per in (("decision",s),("candidate_payment",s+extra)):
                for ref,ref_fixed in (("FedAvg_all",fa),("FedAvg_matched",fm+p)):
                    q=p-fixed+per
                    n,status=crossover(fixed,q,ref_fixed,0.)
                    labels=dict(package=package,target=target,dimension=d,rho=rho,n=len(rows),reuse=reuse,
                                flow=procedure,reference=ref,one_time_bytes=fixed,per_task_bytes=q,
                                reference_once_bytes=ref_fixed,reference_per_task_bytes=0.,
                                first_at_or_above=n,state=status,qualification_preparation_bytes=p,
                                decision_search_bytes=s,incremental_role_bytes=extra)
                    result.append(labels)
                    ns={1,10,25,50,100,250,500,1000}
                    if n:
                        ns |= {max(1,n-1),n}
                    for t in sorted(ns):
                        detail.append(dict(**labels,tasks=t,estimated_bytes=fixed+t*q,
                                           reference_estimated_bytes=ref_fixed))
    return result,detail
