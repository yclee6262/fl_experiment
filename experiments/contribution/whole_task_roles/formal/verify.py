"""Rebuild delivery, budget, role definitions and endpoint scores from frozen records."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.baselines.round2_followups.common import ROOT, atomic_json, read
from experiments.contribution.whole_task_roles.formal.run import old_trace, sha, zipped_read

ORDERS = ("coefficient", "custom")
ROLES = ("anchor","model","joint")


def point_space(points, anchors, engine, *, expect_invalid=False):
    reference = np.zeros(anchors.shape[1]) if engine=="coefficient" else anchors[0]
    matrix = anchors if engine=="coefficient" else anchors[1:]-reference
    offsets = np.asarray(points)-reference
    if matrix.size:
        coef = np.linalg.lstsq(matrix.T, offsets.T, rcond=None)[0]
        residual = np.max(abs(offsets-coef.T @ matrix), initial=0)
    else:
        residual = np.max(abs(offsets), initial=0)
    feasible = np.isfinite(points).all() and np.max(abs(points)) <= 1. and residual <= 1e-8
    assert bool(feasible) != expect_invalid
    return matrix


def raw_search(rec, anchors, weights, target, cap, start=None, *, expect_invalid_geometry=False):
    issued=[e for e in rec["events"] if e["counted"]]
    assert rec["panel_evaluations"]==len(issued)<=cap
    assert rec["model_queries"]==sum(e["model_queries"] for e in issued)<=cap*len(weights)
    assert [e["panel_index"] for e in issued]==list(range(1,len(issued)+1))
    good=[e for e in issued if e.get("loss") is not None]
    if good:
        points=np.asarray([e["X"] for e in good])
        point_space(points,anchors,rec["method"],expect_invalid=expect_invalid_geometry)
        np.testing.assert_array_equal(points.astype(np.float32),np.array([e["wire_X"] for e in good]))
        assert all(e["model_queries"]==len(weights) for e in good)
        values=abs(np.asarray([e["predictions"] for e in good],float)-target)
        np.testing.assert_allclose(values @ (weights/weights.sum()),[e["loss"] for e in good],rtol=0,atol=1e-12)
        best=min(good,key=lambda e:e["loss"])
        assert best["X"] == rec["X"] and best["loss"] == rec["loss"]
        if start is not None:
            np.testing.assert_allclose(issued[0]["X"],start,rtol=0,atol=1e-10)
    else:
        assert rec["X"] is None
    return rec["model_queries"]


def inspect_arm(arm, job, who, role, engine, cap, counter):
    ids=job["roster"]
    keep=np.array([i!=who for i in ids])
    asub=keep if role!="model" else np.ones(len(ids),bool)
    msub=keep if role!="anchor" else np.ones(len(ids),bool)
    assert arm["anchor_ids"]==[i for i,ok in zip(ids,asub) if ok]
    assert arm["model_ids"]==[i for i,ok in zip(ids,msub) if ok]
    weights=np.array(job["alpha"])[msub]
    if role!="anchor":
        weights/=weights.sum()
    if "search" not in arm:
        assert arm["status"]=="missing" and arm.get("reason")
        return
    np.testing.assert_allclose(arm["alpha"],weights,rtol=0,atol=1e-14)
    if engine=="custom":
        raw=np.array(job["alpha"])[asub]
        gamma=raw if role=="model" else raw/raw.sum()
        np.testing.assert_allclose(arm["gamma"],gamma,rtol=0,atol=1e-14)
    else:
        assert arm["gamma"] is None
    a=np.asarray(job["anchors"])[asub]
    original=np.array(job["start"]) if "start" in job else np.mean(job["anchors"],axis=0)
    start=arm["start"]
    np.testing.assert_array_equal(start["original"],original)
    represented=np.array(start["represented"])
    matrix=point_space(np.array([represented]),a,engine)
    projected=np.asarray(start["projection"])
    if role=="model":
        np.testing.assert_array_equal(projected,original)
        if engine=="coefficient" and "coefficients" in job:
            np.testing.assert_array_equal(start["coefficients"],job["coefficients"])
    elif start["projection_kind"]=="orthogonal":
        np.testing.assert_allclose(matrix @ (original-projected),0,atol=1e-8,rtol=0)
    elif start["projection_kind"]=="box_projection":
        from scipy.optimize import linprog
        # An independent support-function certificate in the archived anchor coordinates.
        origin=np.zeros(a.shape[1]) if engine=="coefficient" else a[0]
        linear=matrix @ (original-projected)
        q=linprog(-linear,A_ub=np.r_[matrix.T,-matrix.T],b_ub=np.r_[1-origin,1+origin],
                  bounds=[(None,None)]*len(matrix),method="highs")
        assert q.success and (origin-projected) @ (original-projected)-q.fun<=1e-8
    else:
        np.testing.assert_allclose(projected,original,rtol=0,atol=1e-10)
    np.testing.assert_allclose(start["projection_distance"],np.linalg.norm(projected-original),rtol=0,atol=1e-12)
    counter["projected"]+=start["moved"]
    counter["arm_runs"]+=1
    geometry_rejected = arm.get("reason") == "panel_geometry_or_loss_mismatch"
    if geometry_rejected:
        assert arm["status"] == "missing" and "scores" not in arm
        counter["recorded_geometry_rejections"] += 1
    counter["search_"+role]+=raw_search(
        arm["search"], a, weights, job["target"], cap, represented,
        expect_invalid_geometry=geometry_rejected,
    )
    counter["panels_"+role]+=arm["search"]["panel_evaluations"]


def inspect_score(arm, base, job, who, counter):
    peers=[i for i in job["roster"] if i!=who]
    if "scores" not in arm:
        assert arm["status"] in ("missing","searched")
        return
    assert [r["agent_id"] for r in arm["endpoint_peer"]]==peers
    assert [r["agent_id"] for r in arm["endpoint_owner_diagnostic"]]==[who]
    counter["peer_queries"]+=len(peers)
    counter["diagnostic_queries"]+=1
    a={r["agent_id"]:r["loss"] for r in base}
    b={r["agent_id"]:r["loss"] for r in arm["endpoint_peer"]+arm["endpoint_owner_diagnostic"]}
    scores=arm["scores"]
    assert peers == scores["peer_ids"] and who not in scores["peer_ids"]
    if any(a[i] is None or b[i] is None for i in peers):
        assert scores["peer_delta"] is None and arm["status"]=="missing"
        return
    assert arm["status"]=="valid"
    calc=sum(b[i]-a[i] for i in peers)/len(peers)
    assert abs(calc-scores["peer_delta"])<=1e-12
    if a[who] is None or b[who] is None:
        assert scores["full_delta"] is None
    else:
        alpha=np.array(job["alpha"])
        value=alpha @ [b[i]-a[i] for i in job["roster"]]/sum(alpha)
        assert abs(value-scores["full_delta"])<=1e-12
    counter["valid_scores"]+=1


def verify_main(job,counter,package):
    anchors=np.asarray(job["anchors"]); weights=np.array(job["alpha"]); target=job["target"]
    if package=="E3":
        for field in ("dual","dual_replay"):
            assert [r["method"] for r in job[field]]==list(ORDERS)
            for r in job[field]:
                counter["replay" if field=="dual_replay" else "delivery"]+=raw_search(r,anchors,weights,target,200,job["start"])
        for a,b in zip(job["dual"],job["dual_replay"]):
            assert {k:v for k,v in a.items() if k!="seconds"}=={k:v for k,v in b.items() if k!="seconds"}
        counter["independent_dual_matches"]+=1
        valid=[r for r in job["dual"] if not r["invalid"] and r["X"] is not None]
        if not valid:
            assert job["status"]=="no_original_endpoint"
            assert all(a["status"]=="missing" for o in job["roles"] for a in o["roles"].values())
            counter["no_delivery"]+=1
            return
        source=min(valid,key=lambda r:r["loss"])
        assert source["method"]==job["engine"] and source["X"]==job["endpoint"]
        assert [r["owner"] for r in job["roles"]]==job["roster"]
        assert np.allclose(np.array(job["coefficients"]) @ anchors,job["start"],rtol=0,atol=1e-10)
        replay=next(r for r in job["dual_replay"] if r["method"]==job["engine"])
    else:
        archived=old_trace(job)
        branches=job["original"]["engine_details"]
        assert [r["method"] for r in branches]==list(ORDERS)
        winner=min((r for r in branches if r["status"]=="valid"),key=lambda r:r["loss"])
        assert winner["method"]==job["engine"] and winner["X"]==job["endpoint"]==job["original"]["X"]
        replay=job["replay"]
        assert all(replay[k]==winner[k] for k in ("X","loss","panel_evaluations","model_queries","success","stop_reason"))
        assert replay["events"]==[x for x in archived if x["engine"]==job["engine"]]
        counter["replay"]+=raw_search(replay,anchors,weights,target,200)
        counter["archived_delivery"]+=job["original"]["model_queries"]
    counter["exact_deliveries"]+=1
    base=job["original_evaluation"]
    assert [r["agent_id"] for r in base]==job["roster"]
    original_event=next(e for e in replay["events"] if e.get("loss")==replay["loss"] and e.get("X")==job["endpoint"])
    np.testing.assert_allclose([r["loss"] for r in base],np.abs(np.asarray(original_event["predictions"])-target),rtol=0,atol=0)
    counter["base_queries"]+=len(base)
    for owner in job["roles"]:
        assert set(owner["roles"])==set(ROLES)
        for role,arm in owner["roles"].items():
            inspect_arm(arm,job,owner["owner"],role,job["engine"],200,counter)
            inspect_score(arm,base,job,owner["owner"],counter)


def verify_sensitivity(job,base,counter,package):
    k=len(job["roster"]); orig=base["engine"]; other=next(r for r in ORDERS if r!=orig)
    if package=="E4":
        loser=job["loser_replay"]
        expected=next(r for r in job["original"]["engine_details"] if r["method"]==other)
        for f in ("X","loss","panel_evaluations","model_queries","stop_reason","success"):
            assert loser[f]==expected[f]
        assert loser["events"]==[r for r in old_trace(job) if r["engine"]==other]
        counter["replay"]+=raw_search(loser,np.array(job["anchors"]),np.array(job["alpha"]),job["target"],200)
    for out,old in zip(job["roles"],base["roles"]):
        assert out["owner"]==old["owner"]
        for role,new in out["roles"].items():
            ref=old["roles"][role]
            if package=="E5" and role=="anchor":
                assert new==dict(reused=True,selected_engine=orig,selected="fixed")
            else:
                v=new["new"]; limit=200 if package=="E4" else 200*k//(k-1)
                inspect_arm(v,job,out["owner"],role,other if package=="E4" else orig,limit,counter)
                if package=="E4":
                    table={orig:ref,other:v}
                    candidates=[e for e in ORDERS if "search" in table[e] and table[e]["status"] in ("valid","searched")]
                    expected=min(candidates,key=lambda e:table[e]["search"]["loss"],default=None)
                    # A chosen branch with endpoint evaluation failure still has a valid search.
                    if v.get("reason")=="peer_endpoint_invalid":
                        candidates.append(other)
                        expected=min(set(candidates),key=lambda e:(table[e]["search"]["loss"],ORDERS.index(e)))
                    assert new["selected_engine"]==expected
                if new["selected"]=="new":
                    inspect_score(v,base["original_evaluation"],job,out["owner"],counter)
            counter["reused_scores"]+=new["reused"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    m=read(a.directory/"manifest.json")
    assert m["status"]=="complete"
    reg=m["registration"]; package=reg["package"]
    assert set(m["outputs"])=={r["key"] for r in reg["cases"]}
    for path,value in (reg["sources_sha256"]|reg["code_sha256"]).items():
        assert sha(ROOT/path)==value,path
    count=Counter()
    for c in reg["cases"]:
        path=a.directory/(c["key"]+".json.gz")
        assert sha(path)==m["outputs"][c["key"]]
        job=zipped_read(path)
        assert all(job[key]==val for key,val in c.items())
        if package in ("E4","E5"):
            verify_sensitivity(job,zipped_read(a.directory.parent/"E1"/path.name),count,package)
        else:
            verify_main(job,count,package)
        count["cases"]+=1
        count["planned_arms"]+=len(job["roster"])*3
        count["case_status_"+job["status"]]+=1
    out=a.directory/"independent_acceptance.json"
    if out.exists():
        raise FileExistsError(out)
    if package=="E3":
        assert count["independent_dual_matches"]==600
    atomic_json(out,dict(passed=True,package=package,counts=dict(count),model_queries_added=0,
                        manifest_sha256=sha(a.directory/"manifest.json"),validator_sha256=sha(Path(__file__))))
    print(package,dict(count),flush=True)


if __name__=="__main__":
    main()
