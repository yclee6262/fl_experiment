"""Draw review figures from saved S05 descriptive tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def save(fig, folder, name):
    fig.savefig(folder/(name+".pdf"),metadata={"CreationDate":None})
    fig.savefig(folder/(name+".png"),dpi=170)
    plt.close(fig)


def draw(source,folder):
    folder.mkdir(parents=True,exist_ok=False)
    role=("A","M","J")
    x=np.arange(3)
    own=pd.read_csv(source/"within-method-evaluator.csv")
    pairs=pd.read_csv(source/"between-method-pairs.csv")
    cost=pd.read_csv(source/"costs.csv")
    colors=("#307587","#AF6D40","#395371")
    fig,axis=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    fig.suptitle("S05 · Paired role allocations across 12 direction deliveries",fontweight="semibold")
    for i,judge in enumerate(("full","pooled")):
        h=own[(own.method=="last")&(own.judge==judge)].groupby("role").own_truth_tv.mean().reindex(role)
        axis[0].bar(x+(i-.5)*.24,h,.22,label={"full":"Full-panel","pooled":"Pooled"}[judge],color=colors[i])
    for i,judge in enumerate(("truth","full","pooled")):
        h=pairs[pairs.judge==judge].groupby("role").tv.mean().reindex(role)
        axis[1].bar(x+(i-1)*.23,h,.21,label={"truth":"Synthetic truth","full":"Full-panel","pooled":"Pooled"}[judge],
                    color=colors[(i+2)%3])
    for ax,heading in zip(axis,["Same method · different evaluators","Same evaluator · different methods"],strict=True):
        ax.set(xticks=x,xticklabels=["Anchor (A)","Model (M)","Joint (J)"],ylim=(0,1.11),title=heading)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",alpha=.15);ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False,loc="upper left",ncol=2,fontsize=8)
        for bars in ax.containers:
            ax.bar_label(bars,labels=[f"{b.get_height():.1%}" for b in bars],padding=4,fontsize=8)
    axis[0].set_ylabel("Mean reserve-inclusive TV")
    axis[0].set_xlabel("Last-round allocation vs. its own truth reference")
    axis[1].set_xlabel("Last-round vs. whole-task allocation")
    save(fig,folder,"01-s05-allocation-comparisons")

    fig,axis=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for i,(name,label) in enumerate([("local","Last round"),("whole","Whole task")]):
        h=[cost[f"{name}_{r}"].sum() for r in role]
        bars=axis[0].bar(x+(i-.5)*.3,h,.27,color=colors[i],label=label)
        axis[0].bar_label(bars,labels=[f"{v:,}" for v in h],padding=3,fontsize=9)
    axis[0].set(xticks=x,xticklabels=role,ylim=(0,30500),title="Counterfactual search calls")
    axis[0].legend(frameon=False)
    stages=["replay","counterfactual","scoring"]
    h=[cost[k].sum() for k in stages]
    b=axis[1].bar(x,h,.56,color=[colors[0],colors[2],colors[1]])
    axis[1].bar_label(b,labels=[f"{v:,}" for v in h],padding=3,fontsize=9)
    axis[1].set(xticks=x,xticklabels=["Replay","Role search","Scoring"],ylim=(0,3800),
                title="New calls charged to S05")
    fig.suptitle("Model calls · same 12 original deliveries",fontweight="semibold")
    for ax in axis:
        ax.grid(axis="y",alpha=.15);ax.spines[["top","right"]].set_visible(False)
    save(fig,folder,"02-s05-query-costs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("analysis",type=Path)
    p.add_argument("figures",type=Path)
    args=p.parse_args()
    draw(args.analysis,args.figures)
