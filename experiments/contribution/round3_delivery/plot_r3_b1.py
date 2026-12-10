"""Render compact figures directly from the saved R3-B1 CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def save(fig, output, name):
    fig.savefig(output/f'{name}.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(output/f'{name}.png',bbox_inches='tight',dpi=180)
    plt.close(fig)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results',type=Path)
    cli.add_argument('figures',type=Path)
    args=cli.parse_args()
    args.figures.mkdir(parents=True,exist_ok=True)
    def read(name):
        return pd.read_csv(args.results/(name+'.csv'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    blue='#246184'; orange='#BA542C'; green='#34816B'
    b1=read('B01-summary-2')
    labels=[f'{r.package} T={r.target:g}' for r in b1.itertuples()]
    x=np.arange(len(b1))
    fig,ax=plt.subplots(figsize=(6.3,2.9),layout='constrained')
    y=b1.true_delta_cluster_mean
    ax.axhline(0,color='.45',lw=.9)
    ax.errorbar(x,y,yerr=[y-b1.true_delta_cluster_ci_low,b1.true_delta_cluster_ci_high-y],
                color=blue,fmt='o',capsize=4,label='Equal-cluster mean with 95% descriptive interval')
    ax.set_xticks(x,labels)
    ax.set_ylabel('Change in true target error')
    for i,r in enumerate(b1.itertuples()):
        ax.annotate(f'{r.clusters} '+('teams' if r.package=='E3' else 'cases'),
                    (i,r.true_delta_cluster_ci_high),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
    ax.set_title('B01  Synthetic-truth change after model removal',loc='left',pad=9)
    ax.margins(x=.10,y=.24)
    save(fig,args.figures,'B01-true-loss')
    b5=read('B05-summary-1')
    fig,ax=plt.subplots(figsize=(6.3,2.9),layout='constrained')
    for i,(code,color,label) in enumerate([('rank_unchanged',blue,'Rank unchanged'),('rank_reduced',orange,'Rank reduced')]):
        g=b5[b5.rank_class==code]
        x=np.arange(3)+(i-.5)*.28
        values=100*g.positive_arm_mean
        ax.bar(x,values,width=.28,label=label,color=color)
        for j,v,n in zip(x,values,g.valid_arms,strict=True):
            ax.text(j,v+1.5,f'{v:.1f}%\n(n={n})',ha='center',va='bottom',fontsize=8)
    ax.set_xticks(np.arange(3),['E1','E2','E3'])
    ax.set_ylim(0,84); ax.set_ylabel('Positive peer scores (%)')
    ax.set_title('B05  Anchor removal by original winning-branch rank',loc='left')
    ax.legend(frameon=False,loc='upper right',ncol=2)
    save(fig,args.figures,'B05-anchor-rank')
    b7=read('B07-joint20-conditions')
    fig,axes=plt.subplots(1,2,figsize=(7.9,3.15),layout='constrained',sharey=True)
    for ax,(cohort,frame) in zip(axes,b7.groupby('cohort'),strict=True):
        for (target,method),g in frame.groupby(['target','method']):
            name='Score-first' if method=='signed_mean' else 'Allocation-first'
            ax.plot(g.m,100*g.team_mean,marker='o' if method=='signed_mean' else 's',
                    ls='-' if method=='signed_mean' else '--',c=blue if target<0 else orange,
                    label=f'{name}, {target:+.1f}')
        ax.axhline(10,lw=.9,ls=':',c='.35')
        ax.set_xticks([1,3,5]); ax.set_xlabel('Starts per subset')
        ax.set_title('Clean teams' if cohort=='clean' else 'Incompatible-provider teams')
    axes[0].set_ylabel('Joint agreement at 20% (%)')
    axes[1].legend(frameon=False,loc='center right',fontsize=7)
    fig.suptitle('B07  Both role pools meet tolerance on the same valid pair')
    save(fig,args.figures,'B07-joint20')
    b6=read('B06-pool-comparison').query("scope in ['anchor','model','bonus']")
    fig,ax=plt.subplots(figsize=(6,2.8),layout='constrained')
    for i,(name,color) in enumerate([('E4',blue),('E5',green)]):
        g=b6[b6.package==name].set_index('scope').loc[['anchor','model','bonus']]
        xx=np.arange(3)+(i-.5)*.32
        ax.bar(xx,100*g.mean_tv,width=.32,label=name,color=color)
        for j,v in zip(xx,100*g.mean_tv,strict=True):
            ax.text(j,v+.6,f'{v:.1f}%',ha='center',fontsize=8)
    ax.set_xticks(np.arange(3),['Anchor','Model','Combined'])
    ax.set_ylabel('Mean allocation TV (%)'); ax.set_ylim(0,33)
    ax.set_title('B06  Sensitivity relative to the original protocol',loc='left')
    ax.legend(frameon=False)
    save(fig,args.figures,'B06-allocation-sensitivity')

if __name__=='__main__':
    main()
