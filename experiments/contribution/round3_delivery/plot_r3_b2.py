"""Plots for the cohort-specific frozen-endpoint comparisons."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS={'full':'#915337','peer':'#316490','truth':'#272727','unselected':'#217651','pooled':'#8053A0'}
NAMES={'full':'Full panel','peer':'Equal peer','truth':'Synthetic truth','unselected':'Unselected','pooled':'Pooled'}
SETTINGS=[('E1/E2','unselected-common','unselected'),('E3','pooled-common','pooled')]

def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(out/(name+'.png'),bbox_inches='tight',dpi=166)
    plt.close(fig)

def main(base,out):
    out.mkdir(parents=True,exist_ok=False)
    x=pd.read_csv(base/'joined-arms.csv')
    agreement=pd.read_csv(base/'pairwise-agreement.csv')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.3),layout='constrained',sharey=True)
    for ax,(name,sample,last) in zip(axes,SETTINGS,strict=True):
        judges=['full','peer','truth',last]
        frame=x[x[last].notna()]
        for j in judges:
            values=np.sort(frame[j])
            ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=COLORS[j],label=NAMES[j],lw=1.3)
        ax.axvline(0,color='.6',lw=.8)
        ax.set_xscale('symlog',linthresh=.001)
        ax.set_title(f'{name}  ·  {len(frame):,} matched arms')
        ax.set_xlabel('Change in absolute target loss (symlog)')
        ax.legend(frameon=False,loc='lower right',fontsize=8)
    axes[0].set_ylabel('Empirical cumulative fraction')
    fig.suptitle('Frozen M endpoints on two separate common samples')
    save(fig,out,'B04-score-distributions')
    fig,axes=plt.subplots(1,2,figsize=(8.9,3.65),layout='constrained')
    for ax,(part,label,last) in zip(axes,SETTINGS,strict=True):
        judges=['full','peer','truth',last]
        z=agreement[(agreement['slice']==part)&(agreement['sample']==label)]
        array=np.eye(4)
        for row in z.itertuples():
            i,j=judges.index(row.left),judges.index(row.right)
            array[i,j]=array[j,i]=row.row_mean
        im=ax.imshow(array,vmin=.4,vmax=1,cmap='Blues')
        names=[NAMES[j] for j in judges]
        ax.set_xticks(range(4),names,rotation=30,ha='right')
        ax.set_yticks(range(4),names)
        for i in range(4):
            for j in range(4):
                t=array[i,j]
                ax.text(j,i,f'{t:.1%}',ha='center',va='center',color='white' if t>.75 else '#162637')
        ax.set_title(f'{part}  ·  {int(z.n.iloc[0]):,} matched arms')
    fig.colorbar(im,ax=axes,fraction=.05,shrink=.83)
    fig.suptitle('Three-state agreement on the same endpoint pairs')
    save(fig,out,'B04-sign-agreement')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('figures',type=Path)
    a=p.parse_args()
    main(a.comparison,a.figures)
