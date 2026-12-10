"""Generate scientific figures for the offline R3 settlement supplement."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLORS=dict(anchor='#2778A7',model='#AF5530',bonus='#568541',joint_acceptance='#744C8F',
            peer='#206E96',full='#94644C',truth='#393939',pooled='#50813F')
DISPLAY=dict(anchor='Anchor',model='Model',bonus='Combined',joint_acceptance='Joint',
             peer='Peer-only',full='Full panel',truth='Synthetic truth',pooled='Pooled')
METHOD={'signed_mean':'SF','allocation_mean':'AF'}
ON=['cohort','target','method','m','part']


def save(fig,folder,name):
    fig.savefig(folder/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(folder/(name+'.png'),dpi=160)
    plt.close(fig)


def axes_bounds(ax,ymax=1):
    ax.set_ylim(0,ymax)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18)


def label(c,t):
    return ('Clean' if c=='clean' else 'Incompatible')+f', T={t:+.1f}'


def fig_roles(stab,curves,out):
    fig,ax=plt.subplots(2,4,figsize=(14,6.1),layout='constrained')
    base=stab.query('evaluator == "peer"')
    for i,((c,t),f) in enumerate(base.groupby(['cohort','target'])):
        for (part,method),r in f[f.part.ne('joint_acceptance')].groupby(['part','method']):
            ax[0,i].plot(r.m,r.mean_tv,linestyle='-' if method=='signed_mean' else '--',marker='o',
                color=COLORS[part],label=f'{DISPLAY[part]} {METHOD[method]}')
        cc=curves.query('evaluator == "peer" and denominator == "dual_common" and m == 5 and method == "signed_mean"')
        for part,r in cc[(cc.cohort==c)&(cc.target==t)].groupby('part'):
            ax[1,i].step(r.delta,r.agreement,where='post',color=COLORS[part],label=DISPLAY[part])
        ax[0,i].set(title=label(c,t),xticks=[1,3,5],xlabel='Starts per subset')
        ax[1,i].set(xlabel='TV tolerance')
        ax[1,i].xaxis.set_major_formatter(PercentFormatter(1))
        axes_bounds(ax[0,i],.9);axes_bounds(ax[1,i])
    ax[0,0].set_ylabel('Mean TV across disjoint subsets')
    ax[1,0].set_ylabel('Agreement, SF with five starts')
    for axis,where in [(ax[0,0],'upper center'),(ax[1,0],'lower center')]:
        elements,names=axis.get_legend_handles_labels()
        fig.legend(elements,names,loc=f'outside {where}',ncol=len(names),frameon=False)
    save(fig,out,'01-role-tv-and-tolerance')


def fig_screens(screens,release,out):
    fig,ax=plt.subplots(1,2,figsize=(11.3,4),layout='constrained')
    for part,g in screens.groupby('part'):
        ax[0].plot(g.minimum_consistency,g.feasibility,marker='o',color=COLORS[part],label=DISPLAY[part])
    ax[0].legend(frameon=False)
    ax[0].set(xlabel='Minimum agreement',ylabel='C.17 screen feasibility',xticks=[.1,.25,.5,.8,.95])
    ax[0].xaxis.set_major_formatter(PercentFormatter(1));axes_bounds(ax[0],.85)
    g=release.query('delta_A == delta_M and cap_reference_m == 5').groupby(['delta_A','min_agreement']).agg(
        n=('joint','size'),aa=('possible_anchor','sum'),mm=('possible_model','sum'),both=('both_marginal','sum'),joint=('joint','sum')).reset_index()
    ss=g.query('delta_A == .5')
    for name,col,disp in [('aa',COLORS['anchor'],'Anchor marginal'),('mm',COLORS['model'],'Model marginal'),
                          ('both',COLORS['bonus'],'Both marginal'),('joint',COLORS['joint_acceptance'],'Joint')]:
        ax[1].plot(ss.min_agreement,ss[name]/ss.n,marker='o',color=col,label=disp)
    ax[1].set(xlabel='Minimum agreement',ylabel='Share of 8 condition-method cells',
              title='50% tolerance per role, shared m=5 cap',xticks=[.1,.25,.5,.8,.95])
    ax[1].xaxis.set_major_formatter(PercentFormatter(1));axes_bounds(ax[1])
    ax[1].legend(frameon=False,fontsize=8)
    save(fig,out,'02-screen-and-role-release')


def fig_evaluators(stab,out):
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    f=stab.query('part == "bonus" and method == "signed_mean"')
    for i,((c,t),g) in enumerate(f.groupby(['cohort','target'])):
        panel=ax.flat[i]
        for judge,r in g.groupby('evaluator'):
            panel.plot(r.truth_allocation_tv,r.mean_tv,marker='o',color=COLORS[judge],label=DISPLAY[judge])
            for row in r.itertuples():
                panel.annotate(str(row.m),(row.truth_allocation_tv,row.mean_tv),xytext=(4,4),textcoords='offset points',fontsize=8)
        panel.set(title=label(c,t),xlim=(-.02,.85),xlabel='Mean TV to truth, same subset')
        panel.xaxis.set_major_formatter(PercentFormatter(1));axes_bounds(panel,.85)
        if not i%2: panel.set_ylabel('Mean TV across subsets')
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,frameon=False)
    save(fig,out,'03-evaluators-stability-and-truth')


def fig_sensitivity(stab,sensitivity,cost,out):
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    data=pd.concat([stab,sensitivity]).query('evaluator == "peer" and method == "signed_mean" and m == 5 and part == "bonus"')
    for rule,color in [('base','#206E96'),('threshold','#AF5530'),('partial','#568541')]:
        row=data[data.rule==rule]
        ax[0].scatter(row.mean_release,row.mean_tv,label={'base':'Current','threshold':'Threshold','partial':'Partial release'}[rule],color=color)
    ax[0].set(xlabel='Mean bonus share allocated',ylabel='Mean combined TV across subsets',title='SF, five starts · four conditions')
    ax[0].xaxis.set_major_formatter(PercentFormatter(1));axes_bounds(ax[0],.7)
    ax[0].legend(frameon=False)
    f=cost.query('part == "joint_acceptance" and delta == .2')
    for i,((c,t),g) in enumerate(f.groupby(['cohort','target'])):
        for method,row in g.groupby('method'):
            ax[1].plot(row.comparison_cost,row.agreement,marker='o',ls='-' if method=='signed_mean' else '--',
                       color=list(COLORS.values())[i],label=label(c,t) if method=='signed_mean' else None)
    ax[1].set(xlabel='Incremental model calls',ylabel='Dual-pool joint agreement',
              title='20% per role · solid SF, dashed AF')
    axes_bounds(ax[1],.12);ax[1].legend(frameon=False,fontsize=8)
    save(fig,out,'04-allocation-and-cost-tradeoffs')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('figures',type=Path)
    a=p.parse_args()
    a.figures.mkdir(parents=True,exist_ok=True)
    read=lambda name: pd.read_csv(a.results/(name+'.csv'))
    stable=read('stability')
    fig_roles(stable,read('curves'),a.figures)
    fig_screens(read('by-criterion-and-scope'),read('independent-release-screens'),a.figures)
    fig_evaluators(stable,a.figures)
    fig_sensitivity(stable,read('sensitivity'),read('descriptive-cost-frontier'),a.figures)


if __name__=='__main__':
    main()
