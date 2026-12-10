"""I2-H-S offline use of registered coefficient endpoints and directional trace panels."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from core.models import PretrainedModel
from .geometry import (EPS, coefficient_case, decode_e3, feasible, match_terminal,
                       reconstruct_e1, span_residual, vector_step)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    with (gzip.open if p.suffix==".gz" else open)(p, "rt") as f:
        return json.load(f)


def dump(obj, path):
    path.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist(),allow_nan=False)+"\n")


def truth(x, target):
    x = np.asarray(x)
    return float(abs(x.sum() + x[:-1] @ x[1:] - target))


def sign(values):
    return (values>EPS).astype(int)-(values < -EPS).astype(int)


def allocate(values):
    p = np.where(values>EPS,values,0.)
    total = p.sum()
    return np.r_[p/total,0.] if total else np.r_[p,1.]


def choose(candidates):
    """Select three distinct teams per stratum in ascending (seed, r, w, key)."""
    used = set()
    selected = []
    for scenario in ("clean","controlled_poison"):
        for target in (-.5,.5):
            count = 0
            subset = [q for q in candidates if q["job"]["scenario"]==scenario
                      and q["job"]["target"]==target]
            for case in sorted(subset,key=lambda q:tuple(q["job"][k] for k in ("seed","r","w","key"))):
                job = case["job"]
                if job["team"] in used:
                    continue
                used.add(job["team"])
                selected.append(case)
                count += 1
                if count==3:
                    break
            assert count==3
    return selected


class FrozenInputs:
    def __init__(self, root, revision):
        self.root, self.revision = root, revision
        self.hashes = {}
        formal = root/"outputs/round2_whole_task_roles/formal_v1"
        self.formal = formal
        self.manifests = {pkg:self.verified(formal/pkg/"manifest.json") for pkg in ("E1","E2","E3")}
        self.reference = revision/"results/I2-H-contribution-methods"
        self.b2 = revision/"results/R3-B2/forward"
        self.b2_manifest = self.verified(self.b2/"manifest.json")
        self.i2h_digests = {}
        index = self.reference/"delivery.sha256"
        self.hashes[str(index)] = sha(index)
        for line in index.read_text().splitlines():
            digest, name = line.split("  ",1)
            self.i2h_digests[revision/name] = digest

    def file(self, path, expected=None):
        digest = self.hashes.get(str(path)) or sha(path)
        if expected is not None and digest!=expected:
            raise ValueError(f"Frozen input changed: {path}")
        self.hashes[str(path)] = digest
        return path

    def verified(self, path, expected=None):
        return read(self.file(path,expected))

    def job(self, package, key):
        return self.verified(self.formal/package/(key+".json.gz"),self.manifests[package]["outputs"][key])

    def i2h_frame(self, name):
        path = self.reference/name
        return pd.read_csv(self.file(path,self.i2h_digests[path]),float_precision="round_trip")


class Predictions:
    def __init__(self, inputs):
        self.input = inputs
        self.cache = {}
        self.pending = {}
        self.logical = Counter()
        self.unique = defaultdict(set)
        self.written = []
        b2 = inputs.b2
        values = inputs.i2h_frame("projection-new-predictions.csv").rename(columns={"owner":"model_id"})
        for path in [b2/"prediction-cache.csv",inputs.revision/"results/R2-anchor-supplement/new-a-predictions.csv"]:
            known = inputs.b2_manifest["outputs"].get(path.name) if path.parent==b2 else None
            values = pd.concat([values,pd.read_csv(inputs.file(path,known),float_precision="round_trip")])
        for v in values.itertuples():
            k = (v.checkpoint,int(v.model_id),v.wire_sha256)
            if k in self.cache:
                assert abs(self.cache[k]-v.prediction)<1e-7
            self.cache[k] = v.prediction

    def queue(self, case, metric, method, query, point):
        ck, checksum, roster = query
        x = np.asarray(point,dtype="<f4")
        wire = hashlib.sha256(x.tobytes()).hexdigest()
        booked = (case["package"],metric,method)
        keys = []
        for i in roster:
            index = (ck,int(i),wire)
            self.logical[booked] += 1
            self.unique[booked].add(index)
            if index not in self.cache:
                self.pending.setdefault(index,(checksum,x))
            keys.append(index)
        return keys

    def infer(self):
        jobs = defaultdict(list)
        for k,(checksum,x) in self.pending.items():
            jobs[k[0],k[1],checksum].append((k,x))
        torch.set_num_threads(1)
        checkpoint = None
        for (ck,owner,digest), items in sorted(jobs.items()):
            if ck != checkpoint:
                p = self.input.file(self.input.root/ck,digest)
                state = torch.load(p,map_location="cpu",weights_only=True)
                checkpoint = ck
            model = PretrainedModel(len(items[0][1]))
            weights = state["state_dict"] if owner==0 else state["local_states"][owner-1]
            model.load_state_dict(weights,strict=True)
            model.eval()
            with torch.inference_mode():
                output = model(torch.from_numpy(np.stack([x for _,x in items]))).numpy().ravel()
            for (key,_),prediction in zip(items,output,strict=True):
                assert np.isfinite(prediction)
                self.cache[key] = float(prediction)
                self.written.append(dict(checkpoint=ck,model_id=owner,wire_sha256=key[-1],prediction=float(prediction)))

    def value(self, task_id, t):
        return float(np.mean([abs(self.cache[key]-t) for key in task_id]))

    def cost(self):
        out = []
        for k, p in self.unique.items():
            needed = sum(v in self.pending for v in p)
            out.append(dict(package=k[0],judge=k[1],method=k[2],logical=self.logical[k],
                            unique=len(p),reused_from_saved=len(p)-needed,new_if_alone=needed))
        return out


def historical_cases(inputs):
    root = inputs.root
    loc = root/".local_archive/contribution_analysis/low_cost_loo_exploration_20261116/scored.json"
    archive = inputs.verified(loc)
    cost_audit = inputs.verified(root/"outputs/contribution_proxy/task7_20261123/audit.json")
    for entry in archive:
        c = entry["case"]
        key = c["key"]
        p = root/"contribution_analysis/method5_cost_experiment_20261030_attempt_04/records"/(key+"_New.json")
        digest = next(v for k,v in cost_audit["source_sha256"].items() if k.endswith("/"+p.name))
        f = inputs.verified(p,digest)
        assert list(map(int,f["owners"]))==c["ids"]
        old = entry["methods"]
        x = np.asarray(f["full"][-1]["post"]["S_current"])
        result = []
        for step in f["full"]:
            x0,x1 = [np.asarray(step[side]["S_current"]) for side in ("pre","post")]
            if np.any(x0!=x1):
                assert np.allclose(np.sum(step["H"],axis=0),step["g"],atol=EPS,rtol=0)
                d,proj,res,cancel = vector_step(np.asarray(step["H"]),x0,x1)
                result.append(dict(x0=x0,x1=x1,disp=d,parts=proj,residual=res,cancel=cancel))
        cum = x-np.sum([q["disp"] for q in result],axis=0)
        assert np.max(np.abs(cum-old["CUM"]["raw"]))<=EPS
        yield c, x, cum, old, f, result


def formal_analysis(inputs, predictions, cases, output):
    plans = pd.read_csv(inputs.file(inputs.b2/"frozen-cases.csv",inputs.b2_manifest["outputs"]["frozen-cases.csv"]),
                        keep_default_na=False).set_index(["package","key"])
    legacy_summary = inputs.i2h_frame("legacy-task11-cases.csv").set_index("case")
    projection_ref = inputs.i2h_frame("projection-scores.csv").set_index(["package","key","owner","judge"])["score"]
    endpoints, metadata, queued = [], [], []
    for c in cases:
        pkg, job, steps = c["package"],c["job"],c["steps"]
        key, roster, x = job["key"],job["roster"],np.asarray(job["endpoint"])
        t = job["target"]
        d = np.sum([s["disp"] for s in steps],axis=0)
        assert np.max(np.abs(d.sum(axis=0)-(x-steps[0]["x0"])))<=1e-8
        plan = plans.loc[(pkg,key)]
        panel = [int(i) for i in str(plan.provider_ids).split(",")]
        ext = (plan.checkpoint,plan.checkpoint_sha256,panel)
        judge = "External-U" if pkg=="E1" else "pooled"
        a = np.asarray(job["anchors"])
        md = dict(package=pkg,key=key,target=t,dimension=job["dimension"],K=len(roster),
                  team=job.get("team"),scenario=job.get("scenario"),seed=job["seed"],
                  count_steps=len(steps),min_cancellation=min(s["cancel"] for s in steps),
                  displacement_residual=float(np.max(np.abs(d.sum(0)-(x-steps[0]["x0"])))))
        metadata.append(md)
        external_baseline = predictions.queue(c,judge,"endpoint_baseline",ext,x)
        old_arms = {}
        if pkg=="E3" and legacy_summary.loc[key,"same_directional_candidate"]:
            old_dir = inputs.root/"outputs/contribution_start_stability/task11_formal_v1"
            archive_path = old_dir/job["team"]/f"T{t}"/f"r{job['r']}_w{job['w']}.json.gz"
            old = inputs.verified(archive_path)
            last = int(legacy_summary.loc[key,"last_accepted"])
            assert np.max(abs(np.asarray(old["rows"][last*len(roster)]["full_X"])-x))<=EPS
            assert roster==old["ids"]
            old_arms = {i:old["rows"][last*len(roster)+k]["roles"] for k,i in enumerate(roster)}
        for j,i in enumerate(roster):
            point_sets = [("cumulative","anchor",x-d[j])]
            arms = next(s["roles"] for s in job["roles"] if s["owner"]==i)
            for role,arm in arms.items():
                if arm["status"]=="valid":
                    point_sets.append(("whole",role,arm["search"]["X"]))
            if i in old_arms:
                for tag,val in old_arms[i].items():
                    role = {"A":"anchor","M":"model","J":"joint"}[tag]
                    point_sets.append(("last_local",role,val["X"]))
            for method,role,alt in point_sets:
                alt = np.asarray(alt)
                row = dict(**md,owner=i,role=role,method=method,point=alt.tolist(),original=x.tolist(),
                           box_valid=feasible(alt),truth_value=None,score_truth=None,judge=judge)
                if method=="cumulative":
                    reduced = np.delete(a,j,axis=0)
                    row["reduced_affine_residual"] = span_residual((reduced[1:]-reduced[0]).T,alt-reduced[0])
                    row["displacement"] = d[j].tolist()
                if row["box_valid"]:
                    row["truth_value"] = truth(alt,t)
                    row["score_truth"] = row["truth_value"]-truth(x,t)
                    keys = predictions.queue(c,judge,method+"_"+role,ext,alt)
                    queued.append((row,keys,external_baseline))
                endpoints.append(row)
    def finalize():
        for row,k,k0 in queued:
            row["score_external"] = predictions.value(k,row["target"])-predictions.value(k0,row["target"])
        scores = []
        for row in endpoints:
            scores.append({k:v for k,v in row.items() if k not in ("point","original","displacement")})
        for c in cases:
            pkg,job = c["package"],c["job"]
            key = job["key"]
            md = next(m for m in metadata if m["key"]==key and m["package"]==pkg)
            judge = "External-U" if pkg=="E1" else "pooled"
            for owner in job["roster"]:
                scores.append(dict(**md,owner=owner,role="anchor",method="projection",judge=judge,
                                   box_valid=True,score_truth=projection_ref[pkg,key,owner,"truth"],
                                   score_external=projection_ref[pkg,key,owner,judge]))
        pd.DataFrame(endpoints).to_json(output/"directional-points.jsonl",orient="records",lines=True,double_precision=15)
        return scores
    return finalize


def historical_scores(inputs):
    for c,x,cum,old,f,steps in historical_cases(inputs):
        out = []
        for j,i in enumerate(c["ids"]):
            for method,tag,role in [("cumulative","CUM","anchor"),("last_local","LAST_ANCHOR_REPLAY","anchor"),
                                    ("last_local","LAST_JOINT_REPLAY","joint"),("provider_exit","LOO","joint")]:
                r = old[tag]
                point = cum[j] if method=="cumulative" else np.asarray(r["x"][j])
                if method=="cumulative":
                    match_terminal(EPS,point,np.asarray(r["raw"][j]))
                ok = feasible(point)
                # Saved pooled scores may be used for raw points only when no clipping was applied.
                score = r["pooled"][j] if ok and np.array_equal(r["raw"][j],r["x"][j]) else None
                out.append(dict(package="Legacy20",key=c["key"],target=0.,K=len(c["ids"]),
                                scenario=c["scenario"],seed=c["seed"],owner=i,role=role,method=method,
                                judge="pooled",box_valid=ok,score_truth=truth(point,0.)-truth(x,0.) if ok else None,
                                score_external=score,point=point.tolist(),original=x.tolist()))
        yield from out


def summarize(frame, output, broad_reference):
    rows, paired, support = [], [], []
    for (pkg,key,role),g in frame.groupby(["package","key","role"]):
        vectors = {}
        k = int(g.K.iloc[0])
        for method,v in g.groupby("method"):
            v = v.sort_values("owner")
            arrays = v[["score_truth","score_external"]].to_numpy(dtype=float)
            valid = np.isfinite(arrays).all(axis=1)
            support.append(dict(package=pkg,key=key,role=role,method=method,expected=k,
                                valid=int(valid.sum()),raw_box_count=int(v.box_valid.sum())))
            if len(v)!=k or not valid.all():
                continue
            refs, est = arrays.T
            ref_alloc, est_alloc = allocate(refs), allocate(est)
            vectors[method] = (refs, est, ref_alloc, est_alloc)
            # This case-level error is relative to the method's own signed truth definition.
            err = est-refs
            rows.append(dict(package=pkg,key=key,role=role,method=method,judge=v.judge.iloc[0],
                             signed_mae=float(abs(err).mean()),
                             sign_agreement=float((sign(refs)==sign(est)).mean()),
                             tv=float(abs(ref_alloc-est_alloc).sum()/2),
                             ref_positive=int((refs>EPS).sum()),eval_positive=int((est>EPS).sum()),
                             ref_reserve=float(ref_alloc[-1]),eval_reserve=float(est_alloc[-1]),
                             changed_set=bool(np.any((refs>EPS)!=(est>EPS))),
                             extra_positive=int(((est>EPS)&(refs<=EPS)).sum()),
                             missed_positive=int(((est<=EPS)&(refs>EPS)).sum()),
                             ref_positive_mass=np.maximum(refs,0.).sum(),eval_positive_mass=np.maximum(est,0.).sum(),
                             ref_median_abs_score=float(np.median(abs(refs))),
                             positive_share_error_same_set=(float(abs(ref_alloc-est_alloc).sum()/2)
                                 if np.array_equal(refs>EPS,est>EPS) else np.nan),
                             cancellation=v.min_cancellation.iloc[0] if "min_cancellation" in v else np.nan))
        for left,(a,b,pa,pb) in vectors.items():
            for right,(u,v,pu,pv) in vectors.items():
                if left==right:
                    continue
                paired.append(dict(package=pkg,key=key,role=role,method=left,comparison=right,
                                   endpoint_truth_allocation_tv=float(abs(pa-pu).sum()/2),
                                   endpoint_external_allocation_tv=float(abs(pb-pv).sum()/2),
                                   truth_sign_agreement=float((sign(a)==sign(u)).mean())))
    support = pd.DataFrame(support)
    single = pd.DataFrame(rows)
    for label,df in [("case-evaluator-comparison",single),("case-estimand-comparison",pd.DataFrame(paired)),
                     ("role-coverage",support)]:
        df.to_csv(output/(label+".csv"),index=False)
    # On n-way common support, each method is assessed against its own truth allocation.
    masks = [("E1","E1_all3",["whole","cumulative","projection"]),
             ("E3","E3_all3",["whole","cumulative","projection"]),
             ("E3","E3_all4",["whole","cumulative","projection","last_local"]),
             ("Legacy20","Legacy20_A",["cumulative","last_local"]),
             ("Legacy20","Legacy20_J",["last_local","provider_exit"])]
    cohorts = []
    for pkg,label,methods in masks:
        source = single[(single.package==pkg)&single.method.isin(methods)]
        for role,g in source.groupby("role"):
            ok = set.intersection(*(set(g[g.method==m].key) for m in methods))
            for m in methods:
                v=g[(g.method==m)&g.key.isin(ok)]
                if v.empty:
                    continue
                values=frame[(frame.package==pkg)&(frame.role==role)&(frame.method==m)&frame.key.isin(ok)]
                diagnostics={q:float(v[q].mean()) for q in (
                    "tv","sign_agreement","signed_mae","ref_positive","eval_positive","ref_reserve","eval_reserve",
                    "changed_set","ref_positive_mass","eval_positive_mass","positive_share_error_same_set")}
                summaries={}
                for judge in ("truth","external"):
                    data=values["score_"+judge].to_numpy(dtype=float)
                    s=sign(data)
                    summaries.update({judge+"_positive":int((s==1).sum()),judge+"_zero":int((s==0).sum()),
                                      judge+"_negative":int((s==-1).sum()),judge+"_p25":np.quantile(data,.25),
                                      judge+"_median":np.median(data),judge+"_p75":np.quantile(data,.75)})
                cohorts.append(dict(package=pkg,cohort=label,role=role,method=m,cases=len(v),owners=len(values),
                                    **diagnostics,**summaries))
    pd.DataFrame(cohorts).to_csv(output/"common-comparisons.csv",index=False)
    # Separate cohort differences from method differences under a common case key.
    cover = broad_reference.groupby(["package","key"],as_index=False)
    ref = []
    for (pkg,key),g in cover:
        if len(g)!=int(g.K.iloc[0]) or not np.isfinite(g[["truth","external"]].to_numpy()).all():
            continue
        t,e = g[["truth","external"]].to_numpy().T
        ref.append(dict(package=pkg,key=key,solver=g.solver.iloc[0],
                        tv=float(abs(allocate(t)-allocate(e)).sum()/2),
                        sign_agreement=float((sign(t)==sign(e)).mean())))
    if ref:
        pd.DataFrame(ref).to_csv(output/"broader-whole-anchor-reference.csv",index=False)


def fit_pilot_plan(picked, candidates, output, inputs):
    output.mkdir(parents=True,exist_ok=False)
    plan = []
    for case in picked:
        j = case["job"]
        k = len(j["roster"])
        late = case["steps"][-1]
        a = np.asarray(j["anchors"])
        resid = []
        whole = {}
        for i,owner in enumerate(j["roster"]):
            reduced = np.delete(a,i,axis=0)
            resid.append(span_residual((reduced[1:]-reduced[0]).T,late["x0"]-reduced[0]))
            flags = next(r["roles"] for r in j["roles"] if r["owner"]==owner)
            whole[str(owner)] = {role:dict(status=v["status"],
                                          endpoint=v["search"]["X"] if v["status"]=="valid" else None)
                                 for role,v in flags.items()}
        plan.append(dict(key=j["key"], sha256=inputs.hashes[str(inputs.formal/"E3"/(j["key"]+".json.gz"))],
                         team=j["team"],target=j["target"],scenario=j["scenario"],seed=j["seed"],K=k,
                         roster=j["roster"],r=j["r"],w=j["w"],last_update=late["iteration"],
                         mode=late["mode"],attempt=late["attempt"],eta=late["eta"],accepted_eta=late["eta_accepted"],
                         original_start=late["x0"],original_end=late["x1"],loss_before=late["f0"],loss_after=late["f1"],
                         base_panel=late["base_panel"],accepted_panel=late["accepted_panel"],
                         reduced_affine_residual_by_provider=resid,whole_task_arms=whole,
                         same_team_target_direction_paths=sum(q["job"]["team"]==j["team"]
                             and q["job"]["target"]==j["target"] for q in candidates),
                         original_scoring_cap=32*k,counterfactual_cap=32*k*(3*k-2),
                         fixed_endpoints_common_scoring_cap=(1+3*k)*(k+1)))
    dump(plan,output/"S05-frozen-12.json")
    pd.DataFrame(plan).drop(columns=["whole_task_arms"]).to_csv(output/"S05-frozen-12.csv",index=False)


def run(root, revision, output):
    inputs=FrozenInputs(root,revision)
    cov=inputs.i2h_frame("projection-coverage.csv")
    # Trace alignment and selection precede all allocation and external-score computation.
    audit_path=root/"outputs/round2_revision/n1_direction_audit_v2/cases.json"
    real={x["case"]:x for x in inputs.verified(audit_path)}
    cases = []
    problems = []
    for row in cov.loc[cov.reason.eq("ok")].itertuples():
        job = inputs.job(row.package,row.key)
        try:
            steps = decode_e3(job) if row.package=="E3" else reconstruct_e1(job,real[row.key])
        except (ValueError,KeyError,StopIteration,AssertionError) as exc:
            problems.append(dict(package=row.package,key=row.key,reason=repr(exc)))
            continue
        cases.append(dict(package=row.package,job=job,steps=steps))
    pool = [c for c in cases if c["package"]=="E3"]
    picked = choose(pool)
    fit_pilot_plan(picked,pool,output,inputs)
    pd.DataFrame(problems,columns=["package","key","reason"]).to_csv(output/"path-exclusions.csv",index=False)
    # Full rank recovered cases are primary; rank-deficient least norm records are sensitivities.
    coefficients=[]
    for row in cov.loc[cov.actual_solver.eq("coefficient")].itertuples():
        coefficients.append(coefficient_case(inputs.job(row.package,row.key),row.package))
    dump(coefficients,output/"coefficient-cases.json")
    pd.DataFrame([{**z,**{k:sum(a[k] for a in z["arms"]) for k in ("box_valid","reduced_span_valid")}}
                  for z in coefficients]).drop(columns=["arms"]).to_csv(output/"coefficient-summary.csv",index=False)
    predictions = Predictions(inputs)
    score = formal_analysis(inputs,predictions,cases,output)
    predictions.infer()
    table = pd.DataFrame(score()+list(historical_scores(inputs)))
    table.to_csv(output/"scores.csv",index=False)
    pd.DataFrame(predictions.written).to_csv(output/"new-predictions.csv",index=False)
    pd.DataFrame(predictions.cost()).to_csv(output/"evaluation-cost.csv",index=False)
    b = revision/"results/R2-anchor-supplement/anchor-scores.csv"
    broad = pd.read_csv(inputs.file(b),float_precision="round_trip")
    if "external" not in broad:
        broad["external"] = np.where(broad.package=="E3",broad["pooled"],broad["external_u"])
    summarize(table,output,broad)
    dump(dict(searches=0,training=0,new_model_point_forwards=len(predictions.written),
              selected=Counter(c["package"] for c in cases),
              coefficient_cases=len(coefficients),source_hashes=inputs.hashes),
         output/"manifest.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision",type=Path,required=True,help="Existing round-3 revision directory")
    p.add_argument("--output-dir",type=Path,required=True,help="New output directory")
    a=p.parse_args()
    run(Path.cwd(),a.revision,a.output_dir)
