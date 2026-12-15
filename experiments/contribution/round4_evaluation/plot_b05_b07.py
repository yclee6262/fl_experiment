"""Render author-review diagrams from existing B05–B07 CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS = { 'U':'External-U', 'E':'External-E', 'U-Pred':'External-U-Pred',
           'E-Pred':'External-E-Pred', 'full':'Full-panel' }
COLORS = {'U':'#096A7D', 'E':'#558694', 'U-Pred':'#AB5A11', 'E-Pred':'#A13B64', 'full':'#505967'}


def save(fig, directory, name):
    fig.savefig(directory/(name+'.pdf'))
    fig.savefig(directory/(name+'.png'),dpi=170)
    plt.close(fig)


def thresholds(root, out):
    d = pd.read_csv(root/'B06/historical-joint.csv')
    scope = d.query("evaluator=='peer' and cohort=='clean' and target==-.5 and m==1 and method=='allocation_mean'")
    pools = pd.read_csv(root/'B06/historical-pools.csv')
    p = pools.query("evaluator=='peer' and cohort=='clean' and target==-.5 and m==1 and method=='allocation_mean'")
    fig, axs = plt.subplots(1,2,figsize=(9.6,3.9),layout='constrained')
    x = np.arange(len(scope))
    for key, label, color in [('joint','All valid pairs','#096A7D'),
                               ('no_all_held_joint','Exclude pairs with all four pools held','#AF5613')]:
        axs[0].plot(x,100*scope[key], 'o-', color=color, label=label)
    axs[0].set_title('Joint agreement within 20% per pool')
    axs[0].set_ylabel('Team-average rate (%)')
    for part, color, label in [('anchor','#096A7D','Anchor'),('model','#A13B64','Model')]:
        case = p[p.part.eq(part)]
        axs[1].plot(x,100*case.full_reserve,'o-',color=color,label=f'{label}: fully reserved')
        axs[1].plot(x,100*case.truth_positive_retained,'x--',color=color,label=f'{label}: true positives retained')
    axs[1].set_title('Full reserve and true-positive retention')
    for ax in axs:
        ax.set_xticks(x,['1e-10','1e-5','1e-4','5e-4','1e-3','2e-3'],rotation=19)
        ax.set_xlabel('Positive-score cutoff')
        ax.grid(axis='y',alpha=.22)
        ax.legend(fontsize=8)
    fig.suptitle('Historical Peer-only, clean teams, T = −0.5, single-start pairs')
    save(fig,out,'b06-threshold-tradeoffs')


def asymmetric(root,out):
    d = pd.read_csv(root/'B07/asymmetric-risk.csv',dtype={'scope':str})
    fig, axes = plt.subplots(2,2,figsize=(9.3,6.1),layout='constrained',sharex=True)
    for scope, ax in zip(('all','2','5','10'),axes.flat):
        a=d[d.scope.eq(scope)]
        for method in LABELS:
            q=a[a.method.eq(method)].sort_values('penalty')
            ax.plot(q.penalty,q.risk*100,'o-',markersize=3,color=COLORS[method],label=LABELS[method])
        ax.set_title('All 356 cases' if scope=='all' else f'D = {scope}')
        ax.grid(alpha=.22)
    for ax in axes[:,0]:
        ax.set_ylabel('Mean weighted error (pp)')
    for ax in axes[-1,:]:
        ax.set_xlabel('Assumed overestimation weight λ')
        ax.set_xticks([1,1.5,2,3,5])
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='outside lower center',ncols=5,fontsize=8)
    save(fig,out,'b07-asymmetric-risk')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('figures',type=Path)
    args=parser.parse_args()
    args.figures.mkdir(parents=True,exist_ok=False)
    thresholds(args.results,args.figures)
    asymmetric(args.results,args.figures)


if __name__=='__main__':
    main()
