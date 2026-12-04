"""Plot the accepted team-level allocation comparison and disjoint cost accounting."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analysis",type=Path)
    a=cli.parse_args()
    if not (a.analysis/"independent_acceptance.json").is_file():
        raise ValueError("Independent acceptance required before plotting")
    intervals=load(a.analysis/"start_intervals.csv")
    costs=load(a.analysis/"cases.csv")
    fig, axes=plt.subplots(2,2,figsize=(8.4,5.6),sharex=True,sharey=True,layout="constrained")
    for ax,(cohort,target) in zip(axes.flat,((c,t) for c in ("clean","marked") for t in ("-0.5","0.5")),strict=True):
        for name,color,label,delta in (("signed_mean","#166580","Mean score",-.045),
                                       ("allocation_mean","#904127","Mean allocation",.045)):
            rows=sorted((r for r in intervals if r["target"]==target and r["cohort"]==cohort
                         and r["part"]=="bonus" and r["method"]==name and r["metric"]=="tv_disjoint" and r["mean"]),
                        key=lambda r:int(r["m"]))
            pos=np.arange(len(rows))+delta
            means=np.array([float(r["mean"]) for r in rows])
            low=np.array([float(r["low"]) for r in rows])
            high=np.array([float(r["high"]) for r in rows])
            ax.errorbar(pos,means,yerr=[means-low,high-means],fmt="o-",color=color,label=label,capsize=3)
        ax.set_title(f'{cohort.title()} teams, target {float(target):+g}',loc="left")
        ax.set_xticks(range(3),[1,3,5])
        ax.grid(axis="y",alpha=.18)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.supxlabel("Starts per disjoint subset")
    fig.supylabel("Reserve-inclusive TV, role bonuses combined")
    fig.savefig(a.analysis/"allocation_stability.pdf")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,3.2),layout="constrained")
    group=["E1","E2","E3"]
    offset=np.zeros(len(group))
    for metrics,label,color in (
        (("original_calls",),"Original dual delivery","#235876"),
        (("role_am_calls",),"A/M re-solves","#498977"),
        (("role_am_score_calls",),"Original and A/M peer endpoint scoring","#b2a667"),
        (("joint_calls","joint_score_calls"),"J diagnostics","#c47b64"),
        (("replay_calls","owner_diagnostic_calls"),"Independent replay and own-model diagnostics","#8e799f"),
    ):
        values=np.array([sum(float(r[k] or 0) for r in costs if r["package"]==g for k in metrics)/1e6 for g in group])
        ax.barh(group,values,left=offset,label=label,color=color,height=.58)
        offset+=values
    ax.invert_yaxis()
    ax.set_xlabel("Million model calls across the package")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2,frameon=False,fontsize=8)
    fig.savefig(a.analysis/"query_cost.pdf")


if __name__=="__main__":
    main()
