"""Draw review figures from the C analysis CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS=['U','E','U-Pred','E-Pred','truth']
LABELS=['External-U','External-E','External-U-Pred','External-E-Pred','Synthetic truth']
COLOR=['#137385','#609098','#A75A1C','#942E5E','#444651']


def query(frame, analysis, population, group, part, metric):
    selected=frame[(frame.analysis==analysis)&(frame.population==population)&(frame.scope=='dimension')&
                   (frame.group==group)&(frame.part==part)&(frame.metric==metric)]
    return selected.set_index('method').result


def save(fig,root,name):
    fig.savefig(root/(name+'.png'),dpi=175)
    fig.savefig(root/(name+'.pdf'))
    plt.close(fig)


def reliability(frame,out):
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True,layout='constrained')
    x=np.arange(5)
    for axis,d in zip(ax,['2','10']):
        vals=[query(frame,'reliability','external_common',d,'dual',key).reindex(METHODS).to_numpy()*100
              for key in ['joint_agreement20','joint_excluding_four_held20']]
        axis.bar(x-.18,vals[0],.35,color='#137385',label='All valid pairs')
        axis.bar(x+.18,vals[1],.35,color='#9B5A2F',label='Exclude pairs with all four pools reserved')
        axis.set_xticks(x,['U','E','U-Pred','E-Pred','Truth'])
        axis.set_ylim(0,30)
        axis.set_title(f'D = {d} · 200 common pairs')
        axis.grid(axis='y',alpha=.2)
        for delta,bank in zip([-.18,.18],vals):
            for i,v in enumerate(bank):
                axis.text(i+delta,v+.45,f'{v:g}',ha='center',fontsize=8)
    ax[0].set_ylabel('Joint agreement at 20% per pool (%)')
    handles,labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=2,fontsize=9)
    save(fig,out,'C-joint-agreement')


def achievement(frame,out):
    fig,ax=plt.subplots(1,2,figsize=(10,3.8),sharex=True,sharey=True,layout='constrained')
    for axis,d in zip(ax,['2','10']):
        x=query(frame,'achievement','plus_full',d,'delivery','psi_mae')
        y=query(frame,'achievement','plus_full',d,'delivery','cap_p95')
        for m,name,c in zip(METHODS[:-1]+['full'],LABELS[:-1]+['Full-panel'],COLOR):
            axis.scatter(x[m]*100,y[m],label=name,color=c,s=52)
        axis.set_title(f'D = {d} · 100 deliveries')
        axis.set_xlim(0,47)
        axis.set_ylim(-8,445)
        axis.set_xlabel('Achievement mean absolute error (pp)')
        axis.grid(alpha=.19)
    ax[0].set_ylabel('Signed cap error, 95th percentile\n(units per 500-unit pool)')
    h,l=ax[0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=5,fontsize=8)
    save(fig,out,'C-achievement-tail-risk')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(a.metrics,dtype={'group':str})
    reliability(frame,a.output)
    achievement(frame,a.output)


if __name__=='__main__':
    main()
