"""Illustrate archived consistency curves and joint-role risk against measured call counts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .inputs import Sources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    root=parser.parse_args().directory
    src=Sources()
    manifest=src.json(root/"manifest.json")
    cdf=src.csv(root/"W4_cdf.csv",manifest["outputs"]["W4_cdf.csv"])
    candidates=src.csv(root/"requirements"/"frontier.csv")
    fig, axes=plt.subplots(2,2,figsize=(8.4,6.3),layout="constrained",sharex=True,sharey=True)
    labels=(("clean","-0.5"),("clean","0.5"),("marked","-0.5"),("marked","0.5"))
    for ax,(cohort,target) in zip(axes.flat,labels,strict=True):
        for m,color in zip((1,3,5),("#596973","#a95733","#126b78"),strict=True):
            for method,style in (("signed_mean","-"),("allocation_mean","--")):
                if m==1 and method=="allocation_mean":
                    continue
                rows=sorted([r for r in cdf if (r["cohort"],r["target"],r["m"],r["method"],r["scope"],r["part"])
                           ==(cohort,target,str(m),method,"all_valid","bonus")],key=lambda r:int(r["tv_percent"]))
                tv=[int(r["tv_percent"]) for r in rows]
                h=[100*float(r["consistency"]) for r in rows]
                label=f"m={m}" if method=="signed_mean" else f"m={m}, allocation mean"
                ax.plot(tv,h,style,color=color,label=label,lw=1.5)
        ax.set_title(f"{'Controlled incompatible' if cohort=='marked' else 'Clean'} · target {float(target):+g}",loc="left",fontsize=10)
        ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=7,frameon=False,loc="upper left")
    fig.supxlabel("Allowed redistribution, as % of the combined role bonus")
    fig.supylabel("Empirical consistency (%)")
    fig.savefig(root/"requirements"/"consistency_curves.pdf")
    plt.close(fig)
    fig, axes=plt.subplots(2,2,figsize=(8.4,5.8),layout="constrained",sharey=True)
    for ax,(cohort,target) in zip(axes.flat,labels,strict=True):
        for thresh,color in ((20,"#126b78"),(50,"#a95733")):
            vals=sorted([r for r in candidates if (r["cohort"],r["target"],r["method"],r["part"],r["scope"],
                                                   r["anchor_or_pool_tv_percent"],r["model_tv_percent"])
                       ==(cohort,target,"signed_mean","joint_acceptance","all_valid",str(thresh),str(thresh))],
                        key=lambda r:int(r["m"]))
            x=np.array([float(r["calls"]) for r in vals])/1000
            h=100*np.array([float(r["h"]) for r in vals])
            ax.plot(x,h,"o-",color=color,label=f"{thresh}% allowance per role",lw=1.2,ms=3.5)
            for r,v,w in zip(vals,x,h,strict=True):
                ax.annotate(f'm={r["m"]}',(v,w),xytext=(3,3),textcoords="offset points",fontsize=7)
        ax.set_title(f"{'Controlled incompatible' if cohort=='marked' else 'Clean'} · target {float(target):+g}",loc="left",fontsize=10)
        ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=7,frameon=False)
    fig.supxlabel("Mean incremental A/M model calls (thousands)")
    fig.supylabel("Both role pools meet allowance (%)")
    fig.savefig(root/"requirements"/"joint_cost_tradeoff.pdf")


if __name__=="__main__":
    main()
