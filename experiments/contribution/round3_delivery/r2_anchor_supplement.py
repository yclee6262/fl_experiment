"""Summarize anchor removal, E4/E5 comparisons and shadow payouts from frozen data."""
import argparse
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

TAU = 1e-10
SAME, SMALL = "equivalent_within_tolerance","proper_box_subset"
BASE = ["full","peer","truth"]
REP = 50_000
SEED = 20261204


def signs(a):
    return np.select([a < -TAU,a > TAU],[-1,1],default=0)


def range_stats(values):
    return [np.mean(values), *np.quantile(values,[.1,.25,.5,.75,.9])]


def boot(frame, value):
    # Resample source seeds separately in each task family and keep the arms paired
    # across goals, dimensions, repeated starts, teams and roles.
    samples, totals = np.zeros(REP), np.zeros(REP)
    groups = frame.assign(task=frame.seed_block.str.split("/").str[0])
    for task, block in groups.groupby("task"):
        counts = block.groupby("seed_block")[value].agg(["sum","size"])
        n = len(counts)
        if n < 2:
            return np.nan,np.nan
        draws = np.random.default_rng(SEED+(task=="Task11")).multinomial(n,[1/n]*n,REP)
        samples += draws @ counts["sum"]
        totals += draws @ counts["size"]
    return np.quantile(samples/totals,[.025,.975])


def geo_tables(a):
    rows = []
    fields = ["package","dimension","K","solver","group","target","moved"]
    blocks = [("all","all",a)]
    for field in fields:
        blocks.extend((field,str(name),g) for name,g in a.groupby(field,dropna=False))
    blocks.extend(("cross",str(name),g) for name,g in a.groupby(fields,dropna=False))
    for field,name,g in blocks:
        for geom,z in g.groupby("geometry"):
            for method in ("peer","truth"):
                values = z[method]
                sg = signs(values)
                lo,hi = boot(z,method) if field in ("all","package") else (np.nan,np.nan)
                rows.append(dict(level=field,condition=name,geometry=geom,score=method,n=len(z),pools=z.pool.nunique(),
                                 seed_blocks=z.seed_block.nunique(),positive=int(sum(sg==1)),zero=int(sum(sg==0)),
                                 negative=int(sum(sg==-1)),
                                 agreement_truth=float(np.mean(sg==signs(z.truth))),
                                 **dict(zip(("mean","p10","q25","median","q75","p90"),range_stats(values))),
                                 ci_low=lo,ci_high=hi,
                                 mean_positive=values[sg==1].mean(),mean_negative=values[sg==-1].mean()))
    return pd.DataFrame(rows)


def scoring(a, root):
    sys.path.insert(0,str(root/"scripts"))
    from r1_evaluator_common_sample import matrix, metric_parts, ratio, METRICS
    stats, confusion = [], []
    for cohort,z,methods in (
        ("all/base",a,BASE),
        ("E1/E2/unselected",a[a.package.isin(["E1","E2"]) & a.external.notna()],BASE+["external"]),
        ("E3/pooled",a[a.package.eq("E3") & a.external.notna()],BASE+["external"]),
    ):
        for split,g in [("all",z),*z.groupby("package")]:
            for geom,block in g.groupby("geometry"):
                classified = block.copy()
                for method in methods:
                    assert np.isfinite(block[method]).all()
                    classified[method] = signs(block[method])+1
                for method in methods:
                    m = matrix(classified,method)
                    meta = dict(cohort=cohort,package=split,geometry=geom,evaluator=method,n=len(block))
                    row = dict(**meta,negative=m[:,0].sum(),zero=m[:,1].sum(),positive=m[:,2].sum())
                    for sign in ("negative", "zero", "positive"):
                        row[sign + "_rate"] = row[sign] / len(block)
                    for metric in METRICS:
                        num,den = metric_parts(m,metric)
                        row.update({metric:float(ratio(num,den)),metric+"_num":int(num),metric+"_den":int(den)})
                    stats.append(row)
                    for i,j in product(range(3),repeat=2):
                        confusion.append(dict(**meta,truth=i-1,prediction=j-1,count=m[i,j]))
    return pd.DataFrame(stats),pd.DataFrame(confusion)


def e4_e5(a, formal):
    data, summary, costs = [], [], []
    fixed = a[a.package.eq("E1")].set_index(["key","owner"])
    for pkg in ("E4","E5"):
        arms = pd.read_csv(formal/f"{pkg}_arms.csv",float_precision="round_trip")
        sums = arms.groupby("role")[["old_search_calls","extra_search_calls","extra_score_calls",
            "extra_diagnostic_calls","old_panels","extra_panels","switched"]].sum().reset_index()
        for row in sums.to_dict("records"):
            costs.append(dict(package=pkg,**row))
        z = arms[arms.role.eq("anchor")].join(fixed[["geometry","original_true_error","moved"]],
                                             on=["key","owner"],validate="one_to_one")
        assert len(z)==56 and not z.geometry.isna().any()
        for pre, column in (("fixed","old"),("alternative","new")):
            z[pre+"_truth"] = z[column+"_true_error"]-z.original_true_error
            assert z[pre+"_truth"].notna().all()
        z["score_alt_minus_fixed"]=z.new_score-z.old_score
        z["truth_alt_minus_fixed"]=z.alternative_truth-z.fixed_truth
        z["fixed_truth_agree"]=signs(z.old_score)==signs(z.fixed_truth)
        z["alternative_truth_agree"]=signs(z.new_score)==signs(z.alternative_truth)
        data.append(z)
        for field, code, g in [("all","all",z),*((f,name,d) for f in ("switched","geometry","seed")
                                                 for name,d in z.groupby(f))]:
            score_shift = signs(g.score_alt_minus_fixed)
            row = dict(package=pkg,level=field,group=code,n=len(g),cases=g.key.nunique(),seeds=g.seed.nunique(),
                       switches=int(g.switched.sum()),fixed_higher=int(sum(score_shift==-1)),
                       equal=int(sum(score_shift==0)),fixed_lower=int(sum(score_shift==1)),
                       mean_score_difference=g.score_alt_minus_fixed.mean(),
                       median_score_difference=g.score_alt_minus_fixed.median(),
                       mean_truth_difference=g.truth_alt_minus_fixed.mean(),
                       mean_fixed_truth=g.fixed_truth.mean(),mean_alternative_truth=g.alternative_truth.mean(),
                       fixed_truth_agree=int(g.fixed_truth_agree.sum()),alternative_truth_agree=int(g.alternative_truth_agree.sum()))
            for name in ["old_score","new_score","fixed_truth","alternative_truth"]:
                row.update({name+f"_{k}":int(sum(signs(g[name])==v)) for k,v in [("neg",-1),("zero",0),("pos",1)]})
            summary.append(row)
    return pd.concat(data),pd.DataFrame(summary),pd.DataFrame(costs)


def vector(scores):
    positives = np.where(scores>TAU,scores,0.)
    total = positives.sum()
    if total > 0:
        return np.r_[positives/total,0.]
    return np.r_[positives,1.]


def allocation(a, inventory):
    data = []
    for (pkg,key), g in a.groupby(["package","key"]):
        # A pool is defined only if the entire originally registered roster is present.
        ids = sorted(map(int,inventory.loc[(pkg,key),"roster"].split(",")))
        if sorted(g.owner) != ids:
            continue
        g = g.sort_values("owner")
        references = g.truth.to_numpy()
        tuned = g.peer.where(g.geometry.eq(SMALL),0.)
        schemes = [(method,g[method]) for method in BASE]
        schemes.append(("peer_strict_only",tuned))
        available = g.external.notna().all()
        if available:
            schemes.append(("external",g.external))
        gt = vector(references)
        same = g.geometry.eq(SAME).to_numpy()
        for judge, scores in schemes:
            v = vector(scores.to_numpy())
            rewards = v[:-1]
            true_pos = references > TAU
            true_neg = references < -TAU
            data.append(dict(package=pkg,key=key,seed_block=g.seed_block.iloc[0],target=g.target.iloc[0],
                group=g.group.iloc[0],external_available=available,evaluator=judge,reserve=v[-1],
                positives=int(sum(rewards>0)),same_share=sum(rewards[same]),strict_share=sum(rewards[~same]),
                truth_negative_share=sum(rewards[true_neg]),truth_positive=int(sum(true_pos)),
                truth_positive_unpaid=int(sum(true_pos&(rewards==0))),
                same_truth_positive=int(sum(true_pos&same)),same_truth_positive_unpaid=int(sum(true_pos&same&(rewards==0))),
                tv_truth=.5*abs(v-gt).sum(),tv_peer=.5*abs(v-vector(g.peer.to_numpy())).sum()))
    pools = pd.DataFrame(data)
    summary = []
    for cohort, frame in [("all/base",pools[pools.evaluator.ne("external")]),
            ("E1/E2/unselected",pools[pools.package.isin(["E1","E2"]) & pools.external_available]),
            ("E3/pooled",pools[pools.package.eq("E3") & pools.external_available])]:
        for split,g in [("all",frame),*frame.groupby("package")]:
            for method,p in g.groupby("evaluator"):
                summary.append(dict(cohort=cohort,package=split,evaluator=method,pools=len(p),
                    reserved=int(p.reserve.sum()),with_positive=int((p.positives>0).sum()),
                    mean_positive=p.positives.mean(),mean_tv_truth=p.tv_truth.mean(),mean_tv_peer=p.tv_peer.mean(),
                    mean_same_share=p.same_share.mean(),mean_strict_share=p.strict_share.mean(),
                    mean_truth_negative_share=p.truth_negative_share.mean(),n_truth_positive=int(p.truth_positive.sum()),
                    n_truth_positive_unpaid=int(p.truth_positive_unpaid.sum()),
                    same_n_truth_positive=int(p.same_truth_positive.sum()),
                    same_n_truth_positive_unpaid=int(p.same_truth_positive_unpaid.sum())))
    return pools,pd.DataFrame(summary)


def figures(a, g, evaluators, sensitivity, allocations, out):
    fig, axes = plt.subplots(2,3,figsize=(14,7.5),layout="constrained")
    labels=["Numerically same","Strict subset"]
    colors=["#23678C","#85613D"]
    for i,method in enumerate(["peer","truth"]):
        ax=axes[0,i]
        rows=g[(g.level=="all") & (g.score==method)].set_index("geometry").loc[[SAME,SMALL]]
        bottom=np.zeros(2)
        for name,color in [("positive","#167F68"),("zero","#CDD3D7"),("negative","#B56546")]:
            width=rows[name].to_numpy()/rows.n
            ax.barh(labels,width,left=bottom,color=color,label=name.capitalize())
            for y,(left,v) in enumerate(zip(bottom,width)):
                if v>.09: ax.text(left+v/2,y,f"{v:.1%}",ha="center",va="center",color="white" if name!="zero" else "#252525")
            bottom+=width
        ax.set(xlim=(0,1),title=("Peer-only" if method=="peer" else "Synthetic truth")+": score signs")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        if i==0: ax.legend(loc="lower center",bbox_to_anchor=(.5,-.26),ncol=3,frameon=False)
        ax.invert_yaxis()
    ax=axes[0,2]
    for geom,label,col in zip([SAME,SMALL],labels,colors):
        x=np.sort(a.loc[a.geometry.eq(geom),"truth"])
        ax.step(x,np.arange(1,len(x)+1)/len(x),label=label,color=col)
    ax.axvline(0,color="0.55",lw=1)
    ax.set_xscale("symlog", linthresh=.01)
    ax.set_xticks([-.4,-.1,-.01,0,.01,.1,.6], ["−0.4","−0.1","−0.01","0","0.01","0.1","0.6"], fontsize=9)
    ax.set(xlabel="Removed minus original truth loss",ylabel="Cumulative fraction",title="Truth-score distribution")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1,0]
    q=evaluators[(evaluators.cohort=="all/base")&(evaluators.package=="all")].pivot(index="geometry",columns="evaluator",values="agreement")
    y=np.arange(2)
    for i, name in enumerate(["full","peer"]):
        ax.barh(y+(i-.5)*.28,q.loc[[SAME,SMALL],name],height=.25,label=name.capitalize(),color=["#A35E45","#36769E"][i])
    ax.set(yticks=y,yticklabels=labels,xlim=(0,1),title="Sign agreement with truth (base sample)")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    ax=axes[1,1]
    e4=sensitivity[sensitivity.package=="E4"]
    for switched,col,label in [(0,"#768288","Unchanged winner"),(1,"#167F68","Switched")]:
        z=e4[e4.switched==switched]
        ax.scatter(z.old_score,z.new_score,s=22,alpha=.62,c=col,label=label)
    limits=ax.get_xlim()
    ax.plot(limits,limits,color="0.5",lw=1,linestyle="--",zorder=0)
    ax.set(xlabel="Fixed-winner peer score",ylabel="Reselected peer score",title="E4: 56 paired anchor arms")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1,2]
    q=allocations[(allocations.cohort=="all/base")&(allocations.package=="all")].set_index("evaluator")
    order=["full","peer","peer_strict_only"]
    ax.barh(["Full panel","Peer-only","Peer, strict only"],q.loc[order,"mean_tv_truth"],color=["#A35E45","#36769E","#708351"])
    ax.invert_yaxis(); ax.set(xlim=(0,1),title="Mean TV to truth allocation",xlabel=f"Reserve included, {q.pools.iloc[0]} complete pools")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"R2-anchor-evidence.pdf",metadata={"CreationDate":None})
    fig.savefig(out/"R2-anchor-evidence.png",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("round3","experiment","output","figures"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    a=pd.read_csv(out/"anchor-scores.csv",float_precision="round_trip")
    inv=pd.read_csv(args.round3/"results/A03-case-inventory.tsv",sep="\t").set_index(["package","key"],verify_integrity=True)
    assert a.geometry.value_counts().to_dict()=={SAME:2817,SMALL:1245}
    formal=args.experiment/"outputs/round2_whole_task_roles/formal_v1/analysis"
    g=geo_tables(a)
    evaluator,conf=scoring(a,args.round3)
    paired,sensitive,cost=e4_e5(a,formal)
    pools,allocation_summary=allocation(a,inv)
    frames={
        "geometry-summary":g,"evaluator-metrics":evaluator,"evaluator-confusion":conf,
        "E4-E5-anchor-pairs":paired,"E4-E5-summary":sensitive,"E4-E5-cost":cost,
        "shadow-pools":pools,"shadow-summary":allocation_summary,
    }
    for name,frame in frames.items():
        frame.to_csv(out/(name+".csv"),index=False,na_rep="N/A")
    figures(a,g,evaluator,paired,allocation_summary,args.figures)


if __name__=="__main__":
    main()
