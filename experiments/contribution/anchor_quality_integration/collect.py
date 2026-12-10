"""Build the I3 evidence table and freeze a bounded External-U quality audit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.contribution.displacement_reassessment.analyze import dump, read, sha, truth

PACKAGES=("E1","E2","E3")


def wire(x):
    return np.asarray(x,dtype="<f4").tobytes()


def residual_to_others(anchors, idx, solver):
    a=anchors[idx]
    retained=np.delete(anchors,idx,axis=0)
    origin=retained[0] if solver=="custom" else np.zeros(a.shape)
    mat=(retained-origin).T
    shift=a-origin
    weights=np.linalg.lstsq(mat,shift,rcond=None)[0]
    return float(np.linalg.norm(shift-mat@weights)),float(np.linalg.norm(retained-a,axis=1).min())


class Source:
    def __init__(self,root,revision):
        self.repo=root
        self.revision=revision
        self.paths={}
        self.indices={}
        for group in ("R2-anchor-supplement","I2-external-evaluator-supplement","I2-H-contribution-methods"):
            home=revision/"results"/group
            stamp=home/"delivery.sha256"
            self.track(stamp)
            for line in stamp.read_text().splitlines():
                expected,name=line.split("  ",1)
                path=revision/name
                self.indices[path]=expected
                self.indices[home/Path(name).name]=expected
        self.formal=root/"outputs/round2_whole_task_roles/formal_v1"
        self.manifest={p:self.load(self.formal/p/"manifest.json") for p in PACKAGES}

    def track(self,path,checksum=None):
        expected=checksum or self.indices.get(path)
        current=self.paths.get(str(path)) or sha(path)
        if expected is not None and current!=expected:
            raise ValueError(f"Source hash mismatch: {path}")
        self.paths[str(path)]=current
        return path

    def load(self,path,checksum=None):
        return read(self.track(path,checksum))

    def frame(self,path,checksum=None,**opts):
        return pd.read_csv(self.track(path,checksum),float_precision="round_trip",**opts)

    def job(self,pkg,key):
        return self.load(self.formal/pkg/(key+".json.gz"),self.manifest[pkg]["outputs"][key])

    def events(self,pkg,job):
        if pkg=="E3":
            return next(r["events"] for r in job["dual"] if r["method"]=="custom")
        path=self.repo/job["trace"]
        hashes=self.manifest[pkg]["registration"]["sources_sha256"]
        record=self.load(path,hashes.get(str(path),hashes.get(str(path.relative_to(self.repo)))))
        return record if pkg=="E1" else record["rows"]["best_of"]["events"]


def static_quality(source,pkg,job):
    roster=job["roster"]
    events=source.events(pkg,job)
    lookup={}
    # The direction branch scans anchors even where the coefficient branch wins.
    for e in events:
        if e["engine"]=="custom" and e["counted"] and e.get("loss") is not None:
            x=wire(e["wire_X"])
            preds=np.asarray(e["predictions"])
            if x in lookup:
                assert np.max(np.abs(lookup[x]-preds))<=1e-10
            lookup[x]=preds
    assert np.all(np.asarray(job["alpha"])==job["alpha"][0])
    anchors=np.asarray(job["anchors"])
    output=[]
    predictions=[]
    for j,a in enumerate(anchors):
        t=job["target"]
        q=lookup.get(wire(a))
        valid=bool(np.isfinite(a).all() and np.max(np.abs(a))<=1)
        assert valid
        residual,neighbor=residual_to_others(anchors,j,job["engine"])
        d=dict(package=pkg,key=job["key"],owner=roster[j],anchor=a.tolist(),anchor_box_valid=valid,
               loss_truth=truth(a,t),distance_reduced=residual,distance_nearest=neighbor)
        if q is not None:
            l=np.abs(q-t)
            d.update(loss_full=l.mean(),loss_loo_member=np.delete(l,j).mean(),
                     loss_self_diagnostic=l[j])
            predictions.extend(dict(package=pkg,key=job["key"],owner=roster[j],predictor=i,
                                    wire_sha256=sha256(wire(a)).hexdigest(),
                                    prediction=float(v)) for i,v in zip(roster,q,strict=True))
        output.append(d)
    return output,predictions


def checkpoint_cache(source,panel_map):
    r=source.revision/"results"
    b2=r/"R3-B2/forward"
    status=source.load(b2/"manifest.json")
    f=source.frame(b2/"prediction-cache.csv",status["outputs"]["prediction-cache.csv"])
    r2=source.frame(r/"R2-anchor-supplement/new-a-predictions.csv")
    i2h=source.frame(r/"I2-H-contribution-methods/projection-new-predictions.csv").rename(columns={"owner":"model_id"})
    s=source.repo/"outputs/displacement_reassessment/i2-h-s-20261208"
    check=source.load(s/"verification.json")
    s05=source.frame(s/"new-predictions.csv",check["result_sha256"]["new-predictions.csv"])
    known={}
    def add(index,prediction,origin):
        if index in known:
            assert abs(known[index][0]-prediction)<1e-6,index
        else:
            known[index]=(float(prediction),origin)
    for df,name in ((f,"B02/B03"),(r2,"R2"),(i2h,"I2-H"),(s05,"I2-H-S")):
        for row in df.itertuples(index=False):
            add((row.checkpoint,int(row.model_id),row.wire_sha256),row.prediction,name)
    # I2 wrote per-endpoint replies for roles A/M. Convert using their frozen points.
    i2=source.frame(r/"I2-external-evaluator-supplement/endpoint-predictions.csv")
    for (pkg,key),g in i2.groupby(["package","key"]):
        j=source.job(pkg,key)
        original=sha256(wire(j["endpoint"])).hexdigest()
        cp=panel_map.loc[(pkg,key),"checkpoint"]
        alternatives={(row["owner"],tag):sha256(wire(arm["search"]["X"])).hexdigest()
                      for row in j["roles"] for tag,arm in row["roles"].items() if arm["status"]=="valid"}
        for row in g.itertuples(index=False):
            k=alternatives[row.owner,{"A":"anchor","M":"model"}[row.role]]
            add((cp,int(row.agent_id),original),row.original,"I2 endpoint")
            add((cp,int(row.agent_id),k),row.removed,"I2 endpoint")
    return known


def plan_external(quality,panels,cache):
    plan=[]
    for (p,k),g in quality[quality.package.isin(["E1","E2"])].groupby(["package","key"]):
        record=panels.loc[p,k]
        ids=[int(i) for i in str(record.provider_ids).split(",")] if int(record.panel_size)>0 else []
        assert not set(g.owner)&set(ids)
        for row in g.itertuples(index=False):
            sig=sha256(wire(row.anchor)).hexdigest()
            for i in ids:
                key=(record.checkpoint,i,sig)
                entry=cache.get(key)
                plan.append(dict(package=p,key=k,owner=int(row.owner),agent_id=i,
                                 checkpoint=record.checkpoint,checkpoint_sha256=record.checkpoint_sha256,
                                 wire_sha256=sig,value=None if entry is None else entry[0],
                                 origin=None if entry is None else entry[1],dimension=int(row.dimension),
                                 wire_X=np.frombuffer(wire(row.anchor),dtype="<f4").tolist()))
    q=quality[quality.package.isin(["E1","E2"])]
    q=q[q.loss_full.notna()].groupby(["package","key"],as_index=False).agg(
        K=("K","first"),count=("owner","size"),dimension=("dimension","first"),
        group=("group","first"),seed=("seed","first"))
    q=q[q.K==q["count"]].merge(panels.reset_index()[["package","key","panel_size"]],on=["package","key"])
    paired=q[q.panel_size>0].pivot(index=["dimension","group","seed"],columns="package",values="key").dropna()
    # Two lowest seeds in each dimension/roster-condition cell, same seeds at both targets.
    keep=paired.sort_index().groupby(level=[0,1]).head(2)
    assert len(keep)==12 and len(keep.groupby(level=[0,1]))==6
    selected={(p,k) for p in ("E1","E2") for k in keep[p]}
    for v in plan:
        v["selected_bound"]=(v["package"],v["key"]) in selected
    return plan,keep.reset_index()


def run(args):
    root=Path.cwd()
    src=Source(root,args.revision)
    r=args.revision/"results"
    scores=src.frame(r/"R2-anchor-supplement/anchor-scores.csv").set_index(["package","key","owner"],verify_integrity=True)
    assert len(scores)==4062
    i2=src.frame(r/"I2-external-evaluator-supplement/provider-inventory.csv")
    i2=i2.rename(columns={"agent_id":"owner"}).set_index(["package","key","owner"],verify_integrity=True)
    b2=r/"R3-B2/forward"
    m=src.load(b2/"manifest.json")
    panels=src.frame(b2/"frozen-cases.csv",m["outputs"]["frozen-cases.csv"],keep_default_na=False)
    panels=panels.set_index(["package","key"],verify_integrity=True)
    cases=[]
    registered=[]
    panel_predictions=[]
    for p in PACKAGES:
        for key in src.manifest[p]["outputs"]:
            j=src.job(p,key)
            cases.append(dict(package=p,key=key,K=len(j["roster"]),target=j["target"],dimension=j["dimension"],
                              seed=j["seed"],team=j.get("team"),solver=j["engine"],
                              outside_panel=int(panels.loc[(p,key),"panel_size"]) if p!="E3" else 0))
            d,preds=static_quality(src,p,j)
            for row,original in zip(d,j["roles"],strict=True):
                assert original["owner"]==row["owner"]
                arm=original["roles"]["anchor"]
                row["formal_anchor_status"]=arm["status"]
                row["formal_anchor_reason"]=arm.get("reason")
            registered.extend(d)
            panel_predictions.extend(preds)
    assert len(cases)==960 and len(registered)==4068
    a=pd.DataFrame(registered).set_index(["package","key","owner"],verify_integrity=True)
    joined=a.join(scores,how="left",validate="one_to_one").join(
        i2[["mse","inverse_loss"]].rename(columns={"mse":"blind_model_mse","inverse_loss":"qualification_self_loss"}),how="left")
    assert joined.anchor_box_valid.all()
    joined=joined.reset_index()
    for c in pd.DataFrame(cases).itertuples():
        idx=(joined.package==c.package)&(joined.key==c.key)
        for field in ("dimension","target","solver","seed","K","team"):
            joined.loc[idx,field]=getattr(c,field)
        # Missing arm outcomes leave the case's experiment condition intact.
        cell=joined.loc[idx,"group"].dropna().unique()
        assert len(cell)==1
        joined.loc[idx,"group"]=cell[0]
    assert int(joined.truth.notna().sum())==4062
    known=checkpoint_cache(src,panels)
    plan,selected=plan_external(joined,panels,known)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    joined.to_json(out/"anchor-quality-inputs.jsonl",orient="records",lines=True,double_precision=15)
    pd.DataFrame(panel_predictions).to_csv(out/"reused-anchor-predictions.csv",index=False)
    pd.DataFrame(cases).to_csv(out/"case-inventory.csv",index=False)
    selected.to_csv(out/"external-selected.csv",index=False)
    with (out/"external-plan.jsonl").open("x") as f:
        for x in plan:
            f.write(json.dumps(x,allow_nan=False)+"\n")
    def counts(rows):
        unique={(v["checkpoint"],v["agent_id"],v["wire_sha256"]):v for v in rows}
        return dict(case_count=len({(v["package"],v["key"]) for v in rows}),
                    logical_model_points=len(rows),unique_model_points=len(unique),
                    cached_unique=sum(v["value"] is not None for v in unique.values()),
                    new_unique=sum(v["value"] is None for v in unique.values()),
                    logical_payload_bytes=sum(4*(v["dimension"]+1) for v in rows))
    inventory=dict(cases=len(cases),arms=len(registered),quality_full_arms=int(joined.loss_full.notna().sum()),
                   panel_predictions_reused=len(panel_predictions),external_full=counts(plan),
                   external_selected=counts([v for v in plan if v["selected_bound"]]),
                   rule="Two lowest eligible paired seeds per D and rho, whole external panel; never select on a score.",
                   searches=0,training=0,forwards=0)
    dump(inventory,out/"preflight.json")
    dump({"inputs":src.paths,"external_plan_sha256":sha(out/"external-plan.jsonl"),
          "quality_inputs_sha256":sha(out/"anchor-quality-inputs.jsonl"),
          "selected_sha256":sha(out/"external-selected.csv")},out/"registration.json")
    print(inventory)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    run(p.parse_args())
