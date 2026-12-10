"""Render review charts from the saved I3 analytical tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

PACKAGES=("E1","E2","E3")
PALETTE=("#327584","#B16846","#789362")


def save(fig,folder,name):
    fig.savefig(folder/(name+".pdf"),metadata={"CreationDate":None})
    fig.savefig(folder/(name+".png"),dpi=165)
    plt.close(fig)


def scatter(folder,data):
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.4),sharey=True,layout="constrained")
    fig.suptitle("Anchor fit and whole-task contribution · each point is a saved provider–task arm",
                 fontweight="semibold")
    for j,p in enumerate(PACKAGES):
        g=data[data.package.eq(p)&data.truth.notna()]
        for i,(col,lab) in enumerate([("loss_truth","Synthetic truth loss"),("loss_full","Host Full-panel loss")]):
            ax=axes[i,j]
            for k,(name,label) in enumerate([("coefficient","Coefficient"),("custom","Direction")]):
                d=g[g.solver.eq(name)]
                ax.scatter(d[col],d.truth,s=10,color=PALETTE[k],alpha=.42,linewidths=0,
                           label=label,rasterized=True)
            ax.axhline(0,color="#575757",linewidth=.8)
            ax.set_yscale("symlog",linthresh=.025)
            ax.set(xlabel=f"{lab} · lower is better",xlim=(-.02,1.23),ylim=(-.43,.67),
                   xticks=[0,.25,.5,.75,1.0],yticks=[-.3,-.1,-.025,0,.025,.1,.3,.6])
            ax.set_yticklabels(["−0.3","−0.1","−0.025","0","0.025","0.1","0.3","0.6"])
            ax.grid(alpha=.15)
            ax.spines[["top","right"]].set_visible(False)
            if i==0:
                ax.set_title(f"{p} · {len(g):,} valid arms")
            if j==0: ax.set_ylabel("Whole-task A score · symlog")
    axes[0,0].legend(loc="lower left",frameon=False,fontsize=8)
    save(fig,folder,"01-quality-and-task-contribution")


def stratified(folder,relationships,cross):
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    fig.suptitle("Quality and geometry tell different parts of the story",fontweight="semibold")
    r=relationships.query('level=="geometry" and pair=="truth-quality__truth-task"')
    y=np.arange(3)
    for i,(name,lab) in enumerate([("equivalent_within_tolerance","Equivalent domain"),
                                   ("proper_box_subset","Strict subset after removal")]):
        v=r.set_index("condition").loc[[f"{p}/{name}" for p in PACKAGES],"mean_within_spearman"]
        bar=axs[0].barh(y+(i-.5)*.27,v,.24,color=PALETTE[i],label=lab)
        axs[0].bar_label(bar,fmt="%.2f",padding=3,fontsize=9)
    axs[0].set(yticks=y,yticklabels=PACKAGES,xlim=(0,.36),
               xlabel="Mean within-case Spearman coefficient",
               title="Truth fit vs. task score · by geometry class")
    axs[0].legend(loc="lower right",frameon=False,fontsize=8)
    a=cross.query('level=="overall" and measure=="loss_truth" and quality_band in ["high","low"]')
    xx=np.arange(2)
    prev=np.zeros(2)
    for j,name in enumerate(("negative","zero","positive")):
        it=a[a.task_sign.eq(name)].set_index("quality_band").loc[["high","low"]]
        share=it.n/it.band_denominator
        bars=axs[1].bar(xx,share,.58,bottom=prev,color=PALETTE[(j+1)%3],label=name.capitalize())
        axs[1].bar_label(bars,labels=[f"{k}/{m}" for k,m in zip(it.n,it.band_denominator)],label_type="center",
                         fontsize=9,color="#FFFFFF")
        prev+=share.to_numpy()
    axs[1].set(xticks=xx,xticklabels=["Better than case median","Worse than case median"],ylim=(0,1.15),
               title="Task-score sign by truth-fit band")
    axs[1].legend(loc="upper center",ncol=3,fontsize=8,frameon=False)
    axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:
        ax.grid(alpha=.15);ax.spines[["top","right"]].set_visible(False)
    save(fig,folder,"02-geometry-and-quality-bands")


def reliability(folder,data):
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    fig.suptitle("Observable quality · common audit of 24 E1/E2 cases",fontweight="semibold")
    subset=data.query('cohort=="external_common24" and level=="overall"').set_index("measure")
    vals=subset.loc[["loss_full","loss_loo_member","loss_external_U"]]
    labels=["Full-panel","Leave-self-out","External-U"]
    for ax,key,title,max_y in zip(axs,["mae","top_anchor_match"],
                                   ["Absolute loss error vs. truth","Identifying a best truth anchor"],
                                   [.112,.55],strict=True):
        b=ax.bar(labels,vals[key],color=PALETTE,width=.62)
        ax.bar_label(b,labels=[f"{k:.3f}" if key=="mae" else f"{k:.1%}" for k in vals[key]],padding=4)
        ax.set(ylim=(0,max_y),title=title)
        if key!="mae":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("112 anchors · descriptive, fixed endpoints")
    save(fig,folder,"03-observable-quality-reliability")


def run(a):
    a.output_dir.mkdir(parents=True,exist_ok=False)
    data,rel,cross,quality=[pd.read_csv(a.analysis/f"{i}.csv") for i in
                            ("joined-anchors","relationships","joint-groups","quality-reliability")]
    scatter(a.output_dir,data)
    stratified(a.output_dir,rel,cross)
    reliability(a.output_dir,quality)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    run(p.parse_args())
