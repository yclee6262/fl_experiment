"""Execute only the frozen small External-U audit using archived model weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core.models import PretrainedModel
from experiments.contribution.displacement_reassessment.analyze import dump, read, sha

# A work-package ceiling for the bounded audit, not a policy or deployment threshold.
MAX_NEW_FORWARD_SAMPLES = 1500


def load_plan(directory):
    reg=read(directory/"registration.json")
    path=directory/"external-plan.jsonl"
    assert sha(path)==reg["external_plan_sha256"]
    with path.open() as file:
        return [json.loads(line) for line in file]


def key(row):
    return row["checkpoint"],row["agent_id"],row["wire_sha256"]


def infer(rows,out):
    pending={key(v):v for v in rows if v["value"] is None}
    assert len(pending)<=MAX_NEW_FORWARD_SAMPLES
    grouped=defaultdict(list)
    for v in pending.values():
        grouped[v["checkpoint"],v["agent_id"]].append(v)
    torch.set_num_threads(1)
    torch.manual_seed(20261208)
    ledger=[]
    values={}
    current=None
    sources={}
    # Keep a separate ledger for new predictions. No solver or validator state is changed.
    with (out/"new-forward-ledger.jsonl").open("x",buffering=1) as writer:
        for batch,((checkpoint,owner),entries) in enumerate(sorted(grouped.items()),1):
            if checkpoint!=current:
                h=sha(Path(checkpoint))
                assert h==entries[0]["checkpoint_sha256"]
                sources[checkpoint]=h
                state=torch.load(checkpoint,map_location="cpu",weights_only=True)
                current=checkpoint
            module=PretrainedModel(entries[0]["dimension"])
            module.load_state_dict(state["local_states"][owner-1],strict=True)
            module.eval()
            array=np.asarray([v["wire_X"] for v in entries],dtype=np.float32)
            with torch.inference_mode():
                reply=module(torch.from_numpy(array)).numpy().reshape(-1)
            for item,prediction in zip(entries,reply,strict=True):
                val=float(prediction) if np.isfinite(prediction) else None
                values[key(item)]=val
                line=dict(**item,prediction=val,batch=batch,status="finite" if val is not None else "nonfinite")
                ledger.append(line)
                writer.write(json.dumps(line,allow_nan=False)+"\n")
    return values,ledger,sources,len(grouped)


def run(preflight,out):
    plan=load_plan(preflight)
    rows=[v for v in plan if v["selected_bound"]]
    summary=read(preflight/"preflight.json")["external_selected"]
    pending={key(v) for v in rows if v["value"] is None}
    assert len(pending)==summary["new_unique"]<=MAX_NEW_FORWARD_SAMPLES
    assert len({(v["package"],v["key"]) for v in rows})==summary["case_count"]==24
    out.mkdir(parents=True,exist_ok=False)
    dump(dict(preflight=sha(preflight/"preflight.json"),planned=summary,max_forwards=MAX_NEW_FORWARD_SAMPLES),
         out/"authorized-bounded-plan.json")
    replies,ledger,checkpoints,batches=infer(rows,out)
    for v in rows:
        k=key(v)
        v["prediction"]=replies.get(k,v["value"])
        v["source"]="new_forward" if k in replies else v["origin"]
    df=pd.DataFrame(rows)
    df.to_csv(out/"selected-panel-replies.csv",index=False)
    quality=[]
    for (p,k,i),g in df.groupby(["package","key","owner"]):
        t=0. if p=="E1" else .5
        pred=g.prediction.to_numpy(dtype=float)
        quality.append(dict(package=p,key=k,owner=i,H=len(g),valid=bool(np.isfinite(pred).all()),
                            loss_external_U=float(np.mean(np.abs(pred-t))) if np.isfinite(pred).all() else np.nan))
    pd.DataFrame(quality).to_csv(out/"external-quality.csv",index=False)
    dump(dict(new_model_point_forwards=len(ledger),tensor_batches=batches,logical_rows=len(rows),
              cached_logical=sum(v["source"]!="new_forward" for v in rows),
              unique_new_payload_bytes=sum(4*(v["dimension"]+1) for v in ledger),
              missing_forward_replies=sum(v["status"]!="finite" for v in ledger),
              frozen_checkpoints=checkpoints,searches=0,training=0),out/"external-results.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    a=parser.parse_args()
    run(a.preflight,a.output_dir)
