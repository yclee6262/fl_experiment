"""Execute frozen Stage 4 research packages on recorded Task 8 and crossed-start inputs."""

import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import torch
import numpy as np
import scipy

from experiments.baselines.paired_benchmark.run import Node
from experiments.baselines.paired_benchmark.search import run_search
from experiments.baselines.round2_followups.common import ROOT, atomic_json, read
from experiments.contribution.whole_task_roles.method import (
    ROLES, assess_case, assess_endpoint, check_branch, make_server, re_solve, solve_role, warm_start,
)
from experiments.contribution.whole_task_roles.run import verified, sha

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
PILOT = HERE.parent / "protocol.json"
ENGINES = ("coefficient", "custom")


def zipped_read(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def zipped_save(path, value):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", compresslevel=1) as f:
        json.dump(value, f, separators=(",", ":"), allow_nan=False)
    temp.replace(path)


def input_file(files, path, expected=None):
    if expected is not None:
        verified(path, expected)
    files.add(path)
    return path


def archived_cases(package, protocol, files):
    time_zero = ROOT / protocol["source_e1"]
    primary = read(input_file(files, time_zero / "manifest.json"))
    assert primary["status"] == "complete" and read(input_file(files, time_zero / "acceptance.json"))["passed"]
    nonzero = ROOT / protocol["source_e2"]
    nonzero_manifest = read(input_file(files, nonzero / "manifest.json")) if package == "E2" else None
    if nonzero_manifest:
        assert nonzero_manifest["status"] == "complete" and not nonzero_manifest["smoke"]
    cases = []
    for path in sorted(time_zero.glob("seed*")):
        complete = read(input_file(files, path / "completion.json"))
        original = read(input_file(files, path / "case.json", complete["case_sha256"]))
        model = input_file(files, path / "models.pt", original["models_sha256"])
        if nonzero_manifest is None:
            rows = [json.loads(l) for l in input_file(files, path / "results.jsonl", complete["result_sha256"]).read_text().splitlines()]
            best = next(r for r in rows if (r["method"], r["panel_budget"]) == ("best_of", 400))
            trace = input_file(files, path / best["trace_path"], best["trace_sha256"])
            anchor, ids, alpha = (original[k] for k in ("anchors", "selected_ids", "alpha"))
            target = 0.
            prep = dict(local_forward=original["local_inversion_forward_samples"],
                        local_backward=original["local_inversion_backward_steps"],
                        host_samples=original["qualification_host_samples"],
                        payload=original["qualification_payload_bytes"])
        else:
            path_n = input_file(files, nonzero / (path.name + ".json"), nonzero_manifest["completed"][path.name])
            z = read(path_n)
            best = dict(z["rows"]["best_of"])
            best.pop("events")
            trace = path_n
            anchor, ids = z["anchors"], z["selected_ids"]
            alpha = [1/len(ids)] * len(ids)
            target = z["target"]
            prep = dict(local_forward=sum(r["record"]["forward_samples"] for r in z["inversions"]),
                        local_backward=sum(r["record"]["backward_steps"] for r in z["inversions"]),
                        host_samples=z["host_samples"], payload=z["preparation_payload_bytes"])
        assert best["status"] == "valid" and best["per_engine_budget"] == 200
        assert ids == original["selected_ids"]
        d,rho,seed = [original[k] for k in ("dimension","rho","seed")]
        cases.append(dict(key=path.name, seed=seed, dimension=d, rho=rho, target=target, roster=ids,
                          marked=[i for i in ids if i > 20-int(20*rho)], anchors=anchor, alpha=alpha,
                          model=str(model), trace=str(trace), original=best, preparation=prep))
    assert len(cases) == 180 and len({job["key"] for job in cases}) == 180
    if package in ("E4", "E5"):
        grouped = defaultdict(list)
        for c in cases:
            grouped[c["dimension"], c["rho"]].append(c)
        cases = [c for _,group in sorted(grouped.items()) for c in sorted(group,key=lambda c:c["seed"])[:2]]
    return cases


def crossed_cases(protocol, files):
    root = ROOT / protocol["source_e3"]
    m = read(input_file(files, root/"manifest.json"))
    assert m["status"] == "complete" and read(input_file(files, root/"acceptance.json"))["passed"]
    preps = read(input_file(files, root/"preparations.json"))
    assert len(preps) == 200
    preps = {x["file"]: read(input_file(files, root/x["file"], x["sha256"])) for x in preps}
    cases = []
    for row in read(input_file(files,root/"index.json")):
        prior = zipped_read(input_file(files, root/row["file"], row["sha256"]))
        prep = preps[prior["preparation_file"]]
        assert row["status"] == prior["status"] == "valid" and prep["ids"] == prior["ids"]
        model = Path(prep["model_path"])
        input_file(files,model,m["input_sha256"][str(model)])
        meta = read(input_file(files,model.with_name("metadata.json")))
        marked = {v["agent_id"] for v in meta["agent_data_profile"] if v["is_poisoned"]}
        target,r,w = (row[k] for k in ("target","r","w"))
        roster = prep["ids"]
        anchors = [v["X"] for v in prep["inversions"]]
        weights = prep["warm_coefficients"][w]
        assert prior["anchors"] == anchors and prior["warm_coefficients"] == weights
        assert np.allclose(np.asarray(weights) @ anchors, prior["start"], rtol=0, atol=1e-12)
        cases.append(dict(key=f'{row["key"]}_T{target:g}_r{r}_w{w}',team=row["key"], scenario=row["scenario"],
                          seed=prep["seed"], dimension=len(prior["start"]),rho=None,target=target,r=r,w=w,
                          roster=roster, marked=[i for i in roster if i in marked],anchors=anchors,
                          alpha=[1/len(roster)]*len(roster), start=prior["start"], coefficients=weights,model=str(model),
                          preparation=dict(reuse_group=prior["preparation_file"],
                              local_forward=prep["inversion_forward_samples"],local_backward=prep["inversion_backward_steps"])))
    assert len(cases) == 600 and len({j["key"] for j in cases}) == 600
    return cases


def models(job):
    data = torch.load(job["model"], map_location="cpu", weights_only=True)
    pool = data["agents"] if "agents" in data else dict(enumerate(data["local_states"], 1))
    return [Node(i,pool[i],job["dimension"],0,0) for i in job["roster"]]


def old_trace(job):
    path = Path(job["trace"])
    return zipped_read(path) if path.suffix == ".gz" else read(path)["rows"]["best_of"]["events"]


def choose(branches):
    candidates = [r for r in branches if r.get("loss") is not None and not r.get("invalid")]
    return min(candidates,key=lambda r:r["loss"],default=None)


def fresh_dual(job, agents, panel_cap):
    anchors, alpha = (np.asarray(job[k],float) for k in ("anchors","alpha"))
    point, coef = (np.asarray(job[k],float) for k in ("start","coefficients"))
    server = make_server(job["target"],job["dimension"],agents,anchors,alpha)
    branches=[]
    for name in ENGINES:
        r = re_solve(server,name,panel_cap,alpha,point if name=="custom" else None,
                     coef if name=="coefficient" else None, trace_states=True)
        domain, init = warm_start(anchors,point,name,False,coef)
        r["invalid"] = check_branch(r,domain,np.asarray(init["represented"]),alpha,job["target"],panel_cap)
        r["success"] = r["optimizer_success"]
        branches.append(r)
    return branches


def source_kind(winner, k):
    if winner["method"] == "coefficient":
        return "coefficient"
    point=np.asarray(winner["X"])
    first=next(i for i,e in enumerate(winner["events"]) if e.get("X")==winner["X"] and e.get("loss")==winner["loss"])
    if first == 0:
        return "direction_start"
    if first <= k:
        return "direction_anchor"
    return "direction_accepted" if any(np.max(abs(point-np.asarray(x)))<=1e-10
                                       for x in winner["direction_states"][1:]) else "direction_probe"


def solve_main(job, package, cap, agents):
    anchors, alpha = (np.asarray(job[k],float) for k in ("anchors","alpha"))
    target = job["target"]
    flags={}
    if package=="E3":
        baseline=fresh_dual(job,agents,cap)
        repeat=fresh_dual(job,models(job),cap)
        # Fresh checkpoint instances and oracles. Wall time alone is not deterministic.
        compare=lambda records:[{k:v for k,v in r.items() if k!="seconds"} for r in records]
        winner=choose(baseline)
        passed=compare(baseline)==compare(repeat)
        flags.update(dual=baseline,dual_replay=repeat,independent_dual_match=passed)
        if not passed or winner is None:
            return dict(**job,**flags,status="baseline_replay_mismatch" if not passed else "no_original_endpoint",
                        roles=[dict(owner=i,roles={r:dict(status="missing",reason="original_unavailable") for r in ROLES}) for i in job["roster"]],
                        original_evaluation=[])
        archived, events = winner, winner["events"]
        engine=winner["method"]
        result=assess_case(agents,anchors,alpha,target,engine,cap,archived,events,
            crossed_start=np.asarray(job["start"]),coefficients=np.asarray(job["coefficients"]),
            supplied_replay=next(r for r in repeat if r["method"]==engine))
        # The saved dual replay already includes this same winning trace.
        result.pop("replay")
        flags["endpoint_source"]=source_kind(winner,len(anchors))
    else:
        engine=job["original"]["chosen_engine"]
        archived=next(r for r in job["original"]["engine_details"] if r["method"]==engine)
        events=[e for e in old_trace(job) if e["engine"]==engine]
        result=assess_case(agents,anchors,alpha,target,engine,cap,archived,events)
    return dict(**job,**result,**flags,engine=engine,endpoint=archived["X"])


def sensitivity(job, package, cap, agents, previous):
    anchors, alpha = (np.asarray(job[k],float) for k in ("anchors","alpha"))
    engine=previous["engine"]
    alternate=next(q for q in ENGINES if q!=engine)
    k=len(agents)
    extras={}
    if package=="E4":
        original=next(r for r in job["original"]["engine_details"] if r["method"]==alternate)
        replay=run_search(make_server(job["target"],job["dimension"],agents,anchors,alpha),alternate,cap)
        checks=("X","loss","panel_evaluations","model_queries","stop_reason","success")
        extras=dict(loser_replay=replay, loser_exact=all(replay[f]==original[f] for f in checks)
                    and replay["events"]==[e for e in old_trace(job) if e["engine"]==alternate])
    rows=[]
    for i,row in enumerate(previous["roles"]):
        arms={}
        for role, old in row["roles"].items():
            if package=="E5" and role=="anchor":
                arms[role]=dict(reused=True,selected_engine=engine,selected="fixed")
                continue
            # Margin is enforced before each whole panel by the common oracle.
            limit=cap if package=="E4" else cap*k//(k-1)
            new=solve_role(agents,anchors,alpha,job["target"],alternate if package=="E4" else engine,limit,
                           anchors.mean(0),None,i,role)
            if package=="E4":
                available={engine:old,alternate:new}
                chosen=next(iter(sorted((e for e in ENGINES if available[e]["status"] in ("valid","searched")),
                    key=lambda e:available[e]["search"]["loss"])),None)
            else:
                chosen=engine if new["status"]=="searched" else None
            reused=package=="E4" and chosen==engine
            if chosen is not None and not reused:
                assess_endpoint(new,agents,previous["original_evaluation"],job["target"],alpha,i)
            arms[role]=dict(new=new,selected_engine=chosen,reused=reused,
                            selected="fixed" if reused else "new" if chosen is not None else "missing")
        rows.append(dict(owner=row["owner"],roles=arms))
    return dict(**job,**extras,engine=engine,endpoint=previous["endpoint"],roles=rows,
                status="valid" if extras.get("loser_exact",True) else "baseline_replay_mismatch")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package",choices=["E1","E2","E3","E4","E5"])
    cli.add_argument("--output-root",type=Path,required=True)
    cli.add_argument("--resume",action="store_true")
    a=cli.parse_args()
    torch.set_num_threads(1)
    protocol=read(PROTOCOL)
    files={PROTOCOL,PILOT}
    cases=crossed_cases(protocol,files) if a.package=="E3" else archived_cases(a.package,protocol,files)
    assert len(cases)==protocol["packages"][a.package]
    def dep(name):
        path=a.output_root/name/"independent_acceptance.json"
        if not read(path)["passed"]:
            raise ValueError(f"Required accepted package {name}")
        input_file(files,path)
    if a.package!="E1":
        dep({"E2":"E1","E3":"E2","E4":"E3","E5":"E4"}[a.package])
    if a.package in ("E4","E5"):
        ancestor=read(input_file(files,a.output_root/"E1"/"manifest.json"))
        for c in cases:
            input_file(files,a.output_root/"E1"/(c["key"]+".json.gz"),ancestor["outputs"][c["key"]])
    else:
        ancestor=None
    code=[Path(__file__),HERE.parent/"method.py",ROOT/"core"/"host_server.py",ROOT/"core"/"models.py",
          ROOT/"core"/"agent_client.py",ROOT/"experiments/baselines/paired_benchmark/search.py",
          ROOT/"experiments/baselines/paired_benchmark/run.py"]
    source_hashes={str(p.resolve().relative_to(ROOT)):sha(p) for p in sorted(files)}
    code_hashes={str(p.resolve().relative_to(ROOT)):sha(p) for p in code}
    environment=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                     scipy=scipy.__version__,platform=platform.platform(),threads=torch.get_num_threads())
    registration=dict(protocol_sha256=sha(PROTOCOL),sources_sha256=source_hashes,code_sha256=code_hashes,
                      package=a.package,environment=environment,cases=cases)
    out=a.output_root/a.package
    if a.resume:
        manifest=read(out/"manifest.json")
        if manifest["registration"]!=registration:
            raise ValueError("Cannot resume with different source or study files")
    else:
        out.mkdir(exist_ok=False,parents=True)
        manifest=dict(registration=registration,status="running",outputs={},command=[sys.executable,*sys.argv],
                      git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                      git_status=subprocess.check_output(["git","status","--short"],text=True),
                      thread_environment={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","KMP_USE_SHM")})
        atomic_json(out/"manifest.json",manifest)
    try:
        for i,c in enumerate(cases,1):
            path=out/(c["key"]+".json.gz")
            if c["key"] in manifest["outputs"]:
                verified(path,manifest["outputs"][c["key"]])
                if zipped_read(path)["status"]=="baseline_replay_mismatch":
                    raise ValueError("Cannot resume a package with a critical mismatch")
                continue
            if path.exists():
                raise ValueError("Unindexed output preserved")
            tick=perf_counter()
            agents=models(c)
            if ancestor is None:
                result=solve_main(c,a.package,protocol["budget"]["branch"],agents)
            else:
                pre=zipped_read(a.output_root/"E1"/path.name)
                if not pre["original_evaluation"]:
                    raise ValueError("Accepted original endpoint unavailable for sensitivity")
                result=sensitivity(c,a.package,protocol["budget"]["branch"],agents,pre)
            result["seconds"]=perf_counter()-tick
            zipped_save(path,result)
            manifest["outputs"][c["key"]]=sha(path)
            atomic_json(out/"manifest.json",manifest)
            if i%10==0 or result["status"]!="valid" or i==len(cases):
                print(a.package,i,len(cases),c["key"],result["status"],flush=True)
            if result["status"] in ("baseline_replay_mismatch","baseline_endpoint_reply_mismatch"):
                raise ValueError(f"Critical replay failure: {c['key']}")
        for name,receipt in (source_hashes|code_hashes).items():
            verified(ROOT/name,receipt)
        manifest["status"]="complete"
        manifest.pop("error",None)
    except BaseException as exc:
        manifest.update(status="interrupted",error=repr(exc))
        raise
    finally:
        atomic_json(out/"manifest.json",manifest)


if __name__=="__main__":
    main()
