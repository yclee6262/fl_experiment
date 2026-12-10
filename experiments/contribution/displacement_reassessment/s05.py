"""Execute one saved direction update and its local A/M/J interventions."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.baselines.paired_benchmark.run import Node
from experiments.baselines.paired_benchmark.search import BudgetExhausted, PanelOracle
from experiments.contribution.whole_task_roles.method import make_server
from .analyze import dump, read, sha, truth
from .geometry import bounded, feasible, span_residual

PROTOCOL = Path(__file__).with_name("s05_protocol.json")
ROLES = {"A": "anchor", "M": "model", "J": "joint"}
FROZEN_SHA = {
    "S05-frozen-12.json": "f464644f250084f040b7308904ff8a17cde3dfc742daeecde8b5dd81ef0b6a45",
    "S05-frozen-12.csv": "c256287a7a052bc3bc256580e11fef2baddcc63640a4efc601df71180161b080",
}


class InvalidArm(RuntimeError):
    """This frozen arm has no matching valid endpoint."""


class Meter:
    def __init__(self, caps, total, record):
        self.caps, self.total, self.record = caps, total, record
        self.count, self.by_case = Counter(), Counter()

    def query(self, case, stage, limit, arm, node, point):
        if self.count[stage] >= self.caps[stage] or sum(self.count.values()) >= self.total:
            raise InvalidArm("stage_or_total_budget")
        key = (case, stage)
        if self.by_case[key] >= limit:
            raise InvalidArm("case_budget")
        self.count[stage] += 1
        self.by_case[key] += 1
        event = dict(key=case, stage=stage, arm=arm, agent_id=node.agent_id,
                     wire_X=np.asarray(point,dtype=np.float32).tolist(),
                     call=sum(self.count.values()), status="active")
        try:
            value = float(np.asarray(node.api_predict(np.asarray(point,dtype=np.float32))).ravel()[0])
            event.update(status="finite" if np.isfinite(value) else "nonfinite",
                         prediction=value if np.isfinite(value) else None)
            # Refuse incomplete predictions before they can enter a candidate decision.
            if not np.isfinite(value):
                raise InvalidArm("nonfinite_prediction")
            return value
        except Exception as exc:
            event.update(error=str(exc), status="nonfinite" if event["status"]=="nonfinite" else "error")
            raise
        finally:
            self.record.write(json.dumps(event,allow_nan=False)+"\n")


class MeteredNode:
    def __init__(self, node, query):
        self.agent_id, self.node, self.query = node.agent_id, node, query

    def api_predict(self, point):
        return self.query(self.node,point)


def one_update(server, x, eta, mode, panel_cap):
    """Same direction/acceptance as the core loop, with only one iteration."""
    anchors = np.asarray(server.I_list,float)
    x = np.asarray(x,float)
    panel = PanelOracle(server,panel_cap,"custom")
    result = dict(status="invalid",endpoint=None,loss=None,before_loss=None,attempt=None,
                  eta_requested=eta,eta_accepted=None,mode=mode,proposals=[])
    try:
        if not feasible(x) or not all(feasible(a) for a in anchors):
            raise InvalidArm("infeasible_original_start_or_anchor")
        if mode not in ("secant","dynamic"):
            raise InvalidArm("unknown_saved_mode")
        gamma = server.direction_weights
        direction_weights = gamma/gamma.sum()
        def evaluate(point):
            previous = panel.panel_evaluations
            loss = panel(point)
            if panel.panel_evaluations!=previous+1 or panel.events[-1]["loss"] is None:
                raise InvalidArm("incomplete_or_outside_panel")
            return loss

        # Original loop's baseline anchor sweep precedes loss initialization.
        anchor_losses = [evaluate(a) for a in anchors] if mode=="secant" else None
        fx = evaluate(x)
        result["before_loss"] = fx
        gradient = np.zeros_like(x)
        for i,a in enumerate(anchors):
            difference = a-x
            length = np.linalg.norm(difference)
            if length<1e-8:
                continue
            unit = difference/length
            if mode=="secant":
                derivative=(anchor_losses[i]-fx)/length
            else:
                h=bounded(x,unit,1e-4)
                if h<=1e-12:
                    continue
                derivative=(evaluate(x+h*unit)-fx)/h
            gradient += direction_weights[i]*derivative*unit
        norm = np.linalg.norm(gradient)
        status, candidate, loss = "gradient_stop",x,fx
        if norm>1e-8:
            gradient = gradient/norm
            status = "no_accepted_proposal"
            for attempt in range(1,11):
                trial=x-bounded(x,-gradient,eta)*gradient
                ft=evaluate(trial)
                result["proposals"].append(dict(attempt=attempt,requested_eta=eta,point=trial.tolist(),loss=ft))
                if ft<fx:
                    status,candidate,loss="accepted",trial,ft
                    result.update(attempt=attempt,eta_accepted=eta)
                    break
                eta/=2
        # The reduced search is anchored at x; retained anchors do not erase x.
        residual=span_residual((anchors-x).T,candidate-x)
        if not feasible(candidate) or residual>1e-8:
            raise InvalidArm("counterfactual_geometry_mismatch")
        result.update(status="valid",termination=status,endpoint=candidate.tolist(),loss=loss,affine_residual=residual)
    except BudgetExhausted:
        result["reason"]="panel_cap"
    except (InvalidArm,ValueError,RuntimeError) as exc:
        result["reason"]=str(exc)
    result.update(panel_count=panel.panel_evaluations,model_calls=panel.model_queries,events=panel.events)
    return result


def role_server(job, ordered_nodes, anchors, alpha, owner_index=None, role=None):
    anchor_mask=np.ones(len(ordered_nodes),dtype=bool)
    model_mask=anchor_mask.copy()
    if role in ("A","J"):
        anchor_mask[owner_index]=False
    if role in ("M","J"):
        model_mask[owner_index]=False
    models=np.asarray(ordered_nodes,dtype=object)[model_mask].tolist()
    gamma=alpha[anchor_mask]
    model_weights=alpha[model_mask]/alpha[model_mask].sum() if role in ("M","J") else alpha.copy()
    host=make_server(job["target"],job["dimension"],models,anchors[anchor_mask],model_weights)
    host.direction_weights = gamma
    return host


def replay_checks(actual, saved, trace, tolerance):
    last = next(e for e in trace["events"] if e.get("panel_index")==saved["accepted_panel"])
    recorded = np.asarray(saved["original_end"])
    point = np.asarray(actual["endpoint"]) if actual["endpoint"] is not None else None
    distance = float(np.max(np.abs(point-recorded))) if point is not None else None
    loss_error = abs(actual["loss"]-saved["loss_after"]) if actual["loss"] is not None else None
    before_error = abs(actual["before_loss"]-saved["loss_before"]) if actual["before_loss"] is not None else None
    accepted = actual.get("termination")=="accepted"
    wire_equal = bool(accepted and point.astype(np.float32).tolist()==last["wire_X"])
    checks = dict(point=distance is not None and distance<=tolerance["point_inf_atol"],
                  loss=loss_error is not None and loss_error<=tolerance["loss_atol"],
                  before_loss=before_error is not None and before_error<=tolerance["loss_atol"],
                  same_wire=wire_equal, same_attempt=actual["attempt"]==saved["attempt"], accepted=accepted)
    return dict(valid=all(checks.values()),checks=checks,point_error=distance,loss_error=loss_error,
                before_loss_error=before_error,saved_end=recorded.tolist(),saved_loss=saved["loss_after"],
                saved_panel=saved["accepted_panel"])


def node_states(saved):
    return saved["agents"] if "agents" in saved else dict(enumerate(saved["local_states"],1))


def loaded_checkpoint(root, path, hash_value, files):
    p = root/path
    if str(p) not in files:
        assert sha(p)==hash_value,p
        files[str(p)]=hash_value
    return torch.load(p,map_location="cpu",weights_only=True)


def score_case(job, nodes, pool, ep, query):
    x0 = np.asarray(job["endpoint"])
    cache = {}
    target = job["target"]
    reuse=Counter()

    def apply(node, point):
        wire=np.asarray(point,dtype="<f4")
        k=(node.agent_id,wire.tobytes())
        if k not in cache:
            cache[k] = query(node,wire)
        else:
            reuse[node.agent_id] += 1
        return abs(cache[k]-target)

    def absolute(x):
        full=[apply(node,x) for node in nodes]
        return dict(truth=truth(x,target),full=float(np.mean(full)),pooled=apply(pool,x)),full

    try:
        baseline,bloss=absolute(x0)
    except Exception as exc:
        return dict(status="baseline_scoring_invalid",reason=str(exc),reuse=dict(reuse))
    for a in ep:
        if a["run"]["status"]!="valid":
            continue
        try:
            vals,per_model=absolute(np.asarray(a["run"]["endpoint"]))
            a.update(scores={key:vals[key]-baseline[key] for key in baseline},
                     endpoint_loss=vals)
            # Mathematical R1 check only. This is the reduced search objective,
            # recovered from the frozen panel replies without another scoring call.
            if a["role"]=="M":
                keep=[i for i in range(len(nodes)) if i!=a["index"]]
                a["M_reduced_search_objective_delta"]=float(np.mean(np.array(per_model)[keep])
                                                           -np.mean(np.array(bloss)[keep]))
                a["M_reduced_objective_at_cf_error"]=float(abs(np.mean(np.array(per_model)[keep])-a["run"]["loss"]))
        except Exception as exc:
            a["score_error"]=str(exc)
    return dict(status="scored",baseline=baseline,reuse=dict(reuse))


def assert_registration(plan, csv_path, protocol):
    csv=pd.read_csv(csv_path)
    assert list(csv.key)==[j["key"] for j in plan] and len(csv)==protocol["cases"]==12
    assert list(csv.K)==[j["K"] for j in plan]
    assert len({j["team"] for j in plan})==12
    assert all(n==3 for n in Counter((v["scenario"],v["target"]) for v in plan).values())
    assert sum(x["original_scoring_cap"] for x in plan)==protocol["stage_caps_model_calls"]["replay"]
    assert sum(x["counterfactual_cap"] for x in plan)==protocol["stage_caps_model_calls"]["counterfactual"]
    assert sum(x["fixed_endpoints_common_scoring_cap"] for x in plan)==protocol["stage_caps_model_calls"]["scoring"]


def run(args):
    root=Path.cwd()
    protocol=read(PROTOCOL)
    frozen=args.frozen
    sources={str(PROTOCOL):sha(PROTOCOL)}
    for name,digest in FROZEN_SHA.items():
        assert sha(frozen/name)==digest,name
        sources[str(frozen/name)]=digest
    receipt=read(frozen/"verification.json")
    def lock(path,digest=None):
        actual=sha(path)
        if digest is not None:
            assert actual==digest,path
        sources[str(path)]=actual
    lock(frozen/"scores.csv",receipt["result_sha256"]["scores.csv"])
    b2=args.revision/"results/R3-B2/forward"
    b2_manifest=read(b2/"manifest.json")
    lock(b2/"manifest.json")
    lock(b2/"frozen-cases.csv", b2_manifest["outputs"]["frozen-cases.csv"])
    panels=pd.read_csv(b2/"frozen-cases.csv").set_index(["package","key"])
    old=pd.read_csv(frozen/"scores.csv",float_precision="round_trip")
    old=old[(old.package=="E3")&(old.method=="whole")].set_index(["key","owner","role"])
    formal=args.formal
    manifest=read(formal/"manifest.json")
    lock(formal/"manifest.json")
    registr=manifest["registration"]["sources_sha256"]
    plan=read(frozen/"S05-frozen-12.json")
    assert_registration(plan,frozen/"S05-frozen-12.csv",protocol)
    for name in [Path(__file__), Path(__file__).with_name("geometry.py"),
                 root/"core/host_server.py",root/"experiments/baselines/paired_benchmark/search.py"]:
        lock(name)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    (out/"cases").mkdir()
    dump(dict(protocol=protocol,inputs=sources,keys=[j["key"] for j in plan]),out/"preflight.json")
    torch.set_num_threads(1)
    torch.manual_seed(20261208)
    with (out/"query-ledger.jsonl").open("x",buffering=1) as ledger:
        meter=Meter(protocol["stage_caps_model_calls"],protocol["total_cap_model_calls"],ledger)
        for saved in plan:
            key=saved["key"]
            status=dict(key=key,team=saved["team"],K=saved["K"],target=saved["target"],
                        scenario=saved["scenario"],replay=dict(valid=False),arms=[])
            try:
                path=formal/(key+".json.gz")
                assert saved["sha256"]==manifest["outputs"][key]
                lock(path,saved["sha256"])
                job=read(path)
                assert job["engine"]=="custom" and job["roster"]==saved["roster"]
                assert job["endpoint"]==saved["original_end"] and job["target"]==saved["target"]
                status["original_search_calls"]=sum(x["model_queries"] for x in job["dual"])
                status["original_winner_calls"]=next(x["model_queries"] for x in job["dual"] if x["method"]=="custom")
                trace=next(r for r in job["dual"] if r["method"]=="custom")
                mfile=root/job["model"]
                mhash=registr.get(str(mfile),registr.get(str(mfile.relative_to(root))))
                state=node_states(loaded_checkpoint(root,mfile,mhash,sources))
                roster=job["roster"]
                nodes=[Node(i,state[i],job["dimension"],0,0) for i in roster]
                a=np.asarray(job["anchors"])
                alpha=np.asarray(job["alpha"])
                assert np.all(alpha==alpha[0])
                x=np.asarray(saved["original_start"])
                board=panels.loc[("E3",key)]
                assert board.evaluator=="pooled" and int(board.panel_size)==1
                pool=Node(0,loaded_checkpoint(root,board.checkpoint,board.checkpoint_sha256,sources)["state_dict"],
                          job["dimension"],0,0)

                def query(stage,arm,limit):
                    return lambda node,point:meter.query(key,stage,limit,arm,node,point)

                replay_wrap=[MeteredNode(n,query("replay","original",saved["original_scoring_cap"])) for n in nodes]
                full=role_server(job,replay_wrap,a,alpha)
                first=one_update(full,x,saved["eta"],saved["mode"],protocol["panel_cap_per_arm"])
                verdict=replay_checks(first,saved,trace,protocol["acceptance"])
                status["replay"]={**verdict,"run":first}
                if not verdict["valid"]:
                    status["failure"]="replay_mismatch"
                    continue
                for i,owner in enumerate(roster):
                    for role,role_key in ROLES.items():
                        wp=next(z["roles"][role_key] for z in job["roles"] if z["owner"]==owner)
                        assert wp["status"]==saved["whole_task_arms"][str(owner)][role_key]["status"]=="valid"
                        assert wp["search"]["X"]==saved["whole_task_arms"][str(owner)][role_key]["endpoint"]
                        stat=old.loc[(key,owner,role_key)]
                        truth_delta=truth(wp["search"]["X"],job["target"])-truth(job["endpoint"],job["target"])
                        assert abs(truth_delta-stat.score_truth)<=1e-12
                        reference=dict(endpoint=wp["search"]["X"],scores=dict(truth=truth_delta,pooled=float(stat.score_external),
                                                                            full=wp["scores"]["full_delta"],
                                                                            peer=wp["scores"]["peer_delta"]),
                                       search_calls=wp["search"]["model_queries"],
                                       endpoint_calls=len(wp["endpoint_peer"])+int(wp["endpoint_owner_diagnostic"] is not None))
                        q=query("counterfactual",f"{role}-{owner}",saved["counterfactual_cap"])
                        wrapped=[MeteredNode(n,q) for n in nodes]
                        server=role_server(job,wrapped,a,alpha,i,role)
                        update=one_update(server,x,saved["eta"],saved["mode"],protocol["panel_cap_per_arm"])
                        status["arms"].append(dict(owner=owner,role=role,index=i,run=update,whole=reference,
                                                   retained_models=[n.agent_id for n in server.trusted_agents]))
                status["whole_original_endpoint_scoring"]=len(job["original_evaluation"])
                status["scoring"]=score_case(job,nodes,pool,status["arms"],query("scoring","fixed",saved["fixed_endpoints_common_scoring_cap"]))
            except (OSError,RuntimeError,AssertionError,ValueError,KeyError,IndexError,StopIteration,TypeError) as exc:
                status["failure"]=repr(exc)
            finally:
                status["cost"]={name:meter.by_case[key,name] for name in protocol["stage_caps_model_calls"]}
                dump(status,out/"cases"/(key+".json"))
                print(key, status["replay"]["valid"],len(status["arms"]),status["cost"],status.get("failure",""),flush=True)
    dump(dict(status="execution_finished",cases=len(plan),counts=dict(meter.count),total=sum(meter.count.values()),
              search_rounds_per_arm="at most one",training=0, inputs=sources,protocol=protocol),
         out/"execution.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--formal",type=Path,required=True)
    parser.add_argument("--revision",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    run(parser.parse_args())
