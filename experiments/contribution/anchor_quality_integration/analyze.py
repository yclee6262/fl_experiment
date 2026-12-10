"""Describe I3 quality, geometry and whole-task anchor scores separately."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from experiments.contribution.displacement_reassessment.analyze import dump, read, sha

TAU=1e-10
CASE=["package","key"]
CONDITION=["package","dimension","group","target"]

# Higher on first variable always denotes higher quality or more novelty.
PAIR_SPECS={
    "truth-quality__truth-task": ("loss_truth","truth",True,False),
    "full-quality__truth-task": ("loss_full","truth",True,False),
    "leave-self-quality__truth-task": ("loss_loo_member","truth",True,False),
    "blind-model-MSE__truth-task": ("blind_model_mse","truth",True,False),
    "reduced-distance__truth-task": ("distance_reduced","truth",False,False),
    "nearest-distance__truth-task": ("distance_nearest","truth",False,False),
    "external-quality__truth-task": ("loss_external_U","truth",True,False),
    "external-quality__external-task": ("loss_external_U","external_task_U",True,False),
    "full-quality__external-task": ("loss_full","external_task_U",True,False),
    "external-task__truth-task": ("external_task_U","truth",False,False),
}


def tag(value):
    if not isinstance(value,tuple):
        value=(value,)
    return "/".join(str(v) for v in value)


def corr(x,y,rank=False):
    x,y=np.asarray(x),np.asarray(y)
    if len(x)<2 or np.ptp(x)<=TAU or np.ptp(y)<=TAU:
        return np.nan
    if rank:
        x,y=rankdata(x),rankdata(y)
    return float(np.corrcoef(x,y)[0,1])


def signed(x):
    return np.where(x>TAU,1,np.where(x < -TAU,-1,0))


def finite_subset(g, cols):
    return g.loc[np.isfinite(g[cols].to_numpy(dtype=float)).all(axis=1)]


def cohort_levels(frame):
    yield "overall","all",frame
    for level,keys in [
        ("package",["package"]),("condition",CONDITION),("solver",["package","solver"]),
        ("geometry",["package","geometry"]),("solver_geometry",["package","solver","geometry"]),
    ]:
        for vals,g in frame.groupby(keys):
            yield level,tag(vals),g


def summarize_pair(g, specification, col_x, col_y, invert_x, invert_y):
    valid=finite_subset(g,[col_x,col_y])
    if valid.empty:
        return None,[]
    sign_x=-1 if invert_x else 1
    sign_y=-1 if invert_y else 1
    x=valid[col_x]*sign_x
    y=valid[col_y]*sign_y
    cases=[]
    for k,p in valid.groupby(CASE):
        if len(p)<2:
            continue
        px,py=p[col_x]*sign_x,p[col_y]*sign_y
        if p.K.nunique()!=1:
            raise ValueError("Case contains inconsistent coalition size")
        cases.append(dict(package=k[0],key=k[1],n=len(p),K=int(p.K.iloc[0]),seed=int(p.seed.iloc[0]),
                          team=p.team.iloc[0],complete=len(p)==int(p.K.iloc[0]),
                          pearson=corr(px,py),spearman=corr(px,py,True)))
    case_df=pd.DataFrame(cases,columns=["package","key","n","K","seed","team","complete","pearson","spearman"])
    full=case_df[case_df.complete.astype(bool)]
    metrics=dict(pair=specification,n=len(valid),cases=valid.groupby(CASE).ngroups,
                 seed_blocks=valid.seed.nunique(),pearson=corr(x,y),spearman=corr(x,y,True),
                 valid_within_spearman=int(case_df.spearman.notna().sum()),
                 mean_within_spearman=case_df.spearman.mean(),
                 valid_within_pearson=int(case_df.pearson.notna().sum()),
                 mean_within_pearson=case_df.pearson.mean(),
                 complete_rank_cases=int(full.spearman.notna().sum()),
                 complete_mean_spearman=full.spearman.mean())
    return metrics,cases


def pair_tables(frame,out):
    results=[]
    within=[]
    for level,label,g in cohort_levels(frame):
        for spec,(x,y,sx,sy) in PAIR_SPECS.items():
            record,cases=summarize_pair(g,spec,x,y,sx,sy)
            if record is not None:
                results.append(dict(level=level,condition=label,**record))
            if level=="overall":
                within.extend(dict(pair=spec,**case) for case in cases)
    pd.DataFrame(results).to_csv(out/"relationships.csv",index=False)
    pd.DataFrame(within).to_csv(out/"case-within-ranks.csv",index=False)


def annotate(frame):
    fields=["loss_truth","loss_full","loss_loo_member","loss_external_U"]
    for name in fields:
        values=frame[name]
        median=frame.groupby(CASE)[name].transform("median")
        frame[name+"_band"]=np.select([values.isna(),values<median-TAU,values>median+TAU],
                                     ["missing","high","low"],default="middle")
    frame["truth_task_sign"]=np.where(frame.truth.isna(),"missing",
                                      np.where(frame.truth>TAU,"positive",np.where(frame.truth<-TAU,"negative","zero")))
    return frame


def crosses(frame,out):
    rows=[]
    for level,label,g in cohort_levels(frame):
        for name in ("loss_truth","loss_full","loss_external_U"):
            part=g[(g[name+"_band"]!="missing") & (g.truth_task_sign!="missing")]
            for (band,sign),group in part.groupby([name+"_band","truth_task_sign"]):
                rows.append(dict(level=level,condition=label,measure=name,quality_band=band,
                                 task_sign=sign,n=len(group),cases=group.groupby(CASE).ngroups,
                                 band_denominator=int((part[name+"_band"]==band).sum()),
                                 cohort_denominator=len(part),mean_truth_task=group.truth.mean(),
                                 median_truth_task=group.truth.median(),median_quality_loss=group[name].median()))
    pd.DataFrame(rows).to_csv(out/"joint-groups.csv",index=False)
    examples=[]
    patterns=[
        ("high_truth_low_task",frame.loss_truth_band.eq("high")&(frame.truth<-TAU),False),
        ("low_truth_high_task",frame.loss_truth_band.eq("low")&(frame.truth>TAU),True),
        ("high_same_domain_positive",frame.loss_truth_band.eq("high") &
         frame.geometry.eq("equivalent_within_tolerance")&(frame.truth>TAU),True),
        ("low_strict_subset_positive",frame.loss_truth_band.eq("low") &
         frame.geometry.eq("proper_box_subset")&(frame.truth>TAU),True),
        ("strict_subset_negative",frame.geometry.eq("proper_box_subset")&(frame.truth<-TAU),False),
    ]
    for name,mask,largest in patterns:
        for _,g in frame[mask].groupby("package"):
            p=g.sort_values(["truth","key","owner"],ascending=[not largest,True,True]).iloc[0]
            examples.append(dict(explanation=name,**p.to_dict()))
    pd.DataFrame(examples).to_csv(out/"illustrative-cases.csv",index=False)


def quality_reliability(frame):
    rows=[]
    for cohort,pool in (("recorded_all",frame),("external_common24",frame[frame.external_audit])):
        for level,label,f in cohort_levels(pool):
            if level not in ("overall","package","condition"):
                continue
            for col in ("loss_full","loss_loo_member","loss_external_U"):
                if col=="loss_external_U" and cohort!="external_common24":
                    continue
                g=finite_subset(f,["loss_truth",col])
                if g.empty:
                    continue
                per_case=[]
                for _,p in g.groupby(CASE):
                    if len(p)!=int(p.K.iloc[0]):
                        continue
                    a,b=p.loss_truth.to_numpy(),p[col].to_numpy()
                    # A deterministic tie-neutral contribution for any reported co-best anchors.
                    top_a=np.abs(a-a.min())<=TAU
                    top_b=np.abs(b-b.min())<=TAU
                    per_case.append((corr(a,b,True),float((top_a&top_b).sum()/top_b.sum())))
                arr=np.asarray(per_case)
                diff=g[col]-g.loss_truth
                rows.append(dict(cohort=cohort,level=level,condition=label,measure=col,n=len(g),
                                 cases=len(per_case),mae=abs(diff).mean(),median_ae=abs(diff).median(),
                                 bias=diff.mean(),pearson=corr(g[col],g.loss_truth),
                                 spearman=corr(g[col],g.loss_truth,True),
                                 within_defined=int(np.isfinite(arr[:,0]).sum()) if arr.size else 0,
                                 within_spearman=pd.Series(arr[:,0]).mean() if arr.size else np.nan,
                                 top_anchor_match=arr[:,1].mean() if arr.size else np.nan))
    return pd.DataFrame(rows)


def descriptive_r2(frame,out):
    """Compare nested within-case linear summaries without invoking an out-of-sample claim."""
    row=[]
    for cohort,quality,f in [("truth_quality","loss_truth",frame),("host_full","loss_full",frame),
                             ("external24","loss_external_U",frame[frame.external_audit])]:
        for level,label,g in cohort_levels(f):
            if level not in ("overall","package","condition","solver"):
                continue
            g=finite_subset(g,[quality,"truth","distance_reduced"]).copy()
            g=g[g.geometry.isin(["proper_box_subset","equivalent_within_tolerance"])]
            g=g[g.groupby(CASE).truth.transform("size")==g.K]
            if len(g)<4:
                continue
            g["q"]=-g[quality]
            g["geom_distance"]=g.distance_reduced/(2*np.sqrt(g.dimension))
            g["proper"]=g.geometry.eq("proper_box_subset").astype(float)
            cols=["truth","q","geom_distance","proper"]
            values=g[cols]-g.groupby(CASE)[cols].transform("mean")
            y=values.truth.to_numpy()
            den=y@y
            if den==0:
                continue
            fitted={}
            ranks={}
            for name,keys in [("q",["q"]),("geometry",["geom_distance","proper"]),
                              ("combined",["q","geom_distance","proper"])]:
                x=values[keys].to_numpy()
                beta,_,rank,_=np.linalg.lstsq(x,y,rcond=1e-12)
                err=y-x@beta
                fitted[name]=1-err@err/den
                ranks[name]=int(rank)
            row.append(dict(cohort=cohort,level=level,condition=label,n=len(g),cases=g.groupby(CASE).ngroups,
                            R2_quality=fitted["q"],R2_geometry=fitted["geometry"],
                            R2_both=fitted["combined"],increment_over_quality=fitted["combined"]-fitted["q"],
                            rank_combined=ranks["combined"]))
    pd.DataFrame(row).to_csv(out/"within-case-descriptive-fit.csv",index=False)


def run(preflight,external,out):
    stats=read(preflight/"registration.json")
    base=preflight/"anchor-quality-inputs.jsonl"
    assert sha(base)==stats["quality_inputs_sha256"]
    data=pd.read_json(base,lines=True,precise_float=True)
    ext=pd.read_csv(external/"external-quality.csv",float_precision="round_trip")
    assert not ext.duplicated(CASE+["owner"]).any()
    data=data.merge(ext,on=CASE+["owner"],how="left",validate="one_to_one")
    data["external_audit"]=data.H.notna()
    assert not data.loc[data.external_audit,"package"].eq("E3").any()
    data["external_task_U"]=data.external.where(data.package.isin(["E1","E2"]))
    data=annotate(data)
    out.mkdir(parents=True,exist_ok=False)
    data.to_csv(out/"joined-anchors.csv",index=False)
    pair_tables(data,out)
    crosses(data,out)
    quality_reliability(data).to_csv(out/"quality-reliability.csv",index=False)
    descriptive_r2(data,out)
    support=[]
    for level,label,g in cohort_levels(data):
        source=g[g.truth.notna()]
        support.append(dict(level=level,condition=label,case_count=g.groupby(CASE).ngroups,
                            eligible_arms=len(g),quality_full=int(g.loss_full.notna().sum()),
                            truth_task=int(g.truth.notna().sum()),truth_task_cases=source.groupby(CASE).ngroups,
                            truth_task_complete_cases=int((source.groupby(CASE).size()==source.groupby(CASE).K.first()).sum()),
                            external_quality=int(g.loss_external_U.notna().sum()),
                            external_task=int(g.external_task_U.notna().sum())))
    pd.DataFrame(support).to_csv(out/"coverage.csv",index=False)
    dump(dict(input_anchor_sha=sha(base),external_quality_sha=sha(external/"external-quality.csv"),
              cases=data.groupby(CASE).ngroups,arms=len(data),valid_truth=int(data.truth.notna().sum()),
              full_quality=int(data.loss_full.notna().sum()),full_external_audit=int(data.loss_external_U.notna().sum()),
              missing_truth=data[data.truth.isna()][CASE+["owner","formal_anchor_status","formal_anchor_reason"]].to_dict("records"),
              bootstrap=False,model_searches=0,forwards=0),out/"analysis-manifest.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight",type=Path,required=True)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    run(a.preflight,a.external,a.output_dir)
