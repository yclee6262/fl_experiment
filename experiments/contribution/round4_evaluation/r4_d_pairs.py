"""Read C summaries only. Run with C analysis directory and a fresh output directory."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
root,out=map(Path,sys.argv[1:])
import r4_c_analysis as c
out.mkdir(parents=True,exist_ok=False)
def read(name):
    return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
a=read('achievement-deliveries')
stats=c.MatchedStats(a[['seed','rho']].drop_duplicates())
old=read('paired-and-interaction')
old=old[old.contrast.eq('E-Pred−U-Pred') & old.scope.isin(['all','dimension'])]
print(old.population.unique())
rows=[]
risks=[]
def compare(g,part,analysis,metrics,scope,base):
    left,right=g
    for metric,fn in metrics.items():
        values=[]
        for h in g:
            x,kind=fn(h)
            data=h[['seed','key','package']].assign(x=x)
            valid=data.x.count()
            if analysis=='reliability':
                data=data.groupby(['seed','key','package']).x.mean().groupby('seed').mean().reset_index()
            values.append((*stats.measure(data.x,data.seed,kind),valid))
        l,r=values
        ci=c.interval(l[1]-r[1])
        diff=l[0]-r[0]
        source='post-hoc' if base=='U' else 'supplement'
        if base=='U-Pred' and scope in ('all','2','10') and not metric.startswith('common'):
            match=old[(old.group==scope)&(old.analysis==analysis)&(old.part==part)&(old.metric==metric)]
            if len(match)==1:
                b=match.iloc[0]
                assert np.allclose([diff,*ci],[b.difference,b.lo,b.hi],atol=1e-10,equal_nan=True),b
                diff,ci,source=b.difference,(b.lo,b.hi),'C'
        row=dict(scope=scope,analysis=analysis,role=part,metric=metric,reference=base,n=l[-1],ref_n=r[-1],EP=l[0],ref=r[0],diff=diff,lo=ci[0],hi=ci[1],source=source)
        for i,k in enumerate(stats.seeds):
            row['seed_'+str(k)]=l[3][i]-r[3][i]
            row['omit_'+str(k)]=l[4][i]-r[4][i]
        rows.append(row)
def scopes(df):
    yield 'all',df
    for d,h in df.groupby('dimension'): yield str(d),h
    if 'index' in df:
        yield 'archive',df[df['index']==0]
        yield 'new',df[df['index']>0]
for name,analysis in [('role-arms','role'),('dual-accuracy','accuracy'),('pool-accuracy-reserve','accuracy'),('cross-start-pairs','reliability'),('achievement-deliveries','achievement')]:
    frame=read(name)
    for scope,h in scopes(frame):
        if analysis=='achievement':
            for m,t in h.groupby('method'):
                x=t.cap_delta
                risks.append(dict(scope=scope,method=m,n=len(t),error_over=(t.err>1e-12).mean(),error_under=(t.err< -1e-12).mean(),
                    worst_low=x.min(),p05=x.quantile(.05),median=x.median(),p95=x.quantile(.95),worst_high=x.max(),
                    mean_over=x[x>0].mean(),mean_under=-x[x<0].mean(),**{k:np.sqrt(np.mean(v**2)) if mode=='rmse' else np.nanmean(v) if np.isfinite(v).any() else np.nan for k,f in c.ach_metrics().items() for v,mode in [f(t)] if mode in ['mean','rmse']}))
        for part,t in h.groupby('role') if 'role' in h else [('dual',h)]:
            for base in ['U','U-Pred']:
                if analysis=='role':
                    pair=[t.assign(estimate=t[m],z=t['sign_'+m],y=t.sign_truth) for m in ['E-Pred',base]]
                    metrics=c.role_metrics()
                else:
                    keys=['key','package']+(['left','right'] if analysis=='reliability' else ['index'])
                    pair=[t[t.method==m].sort_values(keys).reset_index(drop=True) for m in ['E-Pred',base]]
                    assert pair[0][keys].equals(pair[1][keys])
                    if analysis=='accuracy':
                        fields=['truth_labelled_tv','truth_combined_tv','both_reserved'] if part=='dual' else ['truth_tv','reserve']
                        metrics={k:c.mean_fn(lambda d,k=k:d[k]) for k in fields}
                    if analysis=='achievement':
                        metrics={k:v for k,v in c.ach_metrics().items() if 'magnitude' not in k}
                    if analysis=='reliability':
                        metrics={k:v for k,v in c.pair_metrics('dual').items() if k not in c.CONDITIONAL}
                        for l in 'AM':
                            for tol in c.TOLS:
                                metrics[l+str(int(tol*100))]=c.mean_fn(lambda d,l=l,tol=tol:d[l+'_tv']<=tol)
                        for cond in ['four_held','four_distributed']:
                            mask=np.logical_and(*[d[cond] if cond=='four_distributed' else ~d[cond] for d in pair])
                            for tol in c.TOLS:
                                metrics['common_'+cond+str(int(tol*100))]=c.mean_fn(lambda d,tol=tol,mask=mask:np.where(mask,np.maximum(d.A_tv,d.M_tv)<=tol,np.nan))
                compare(pair,'delivery' if analysis=='achievement' else part,analysis,metrics,scope,base)
pd.DataFrame(rows).to_csv(out/'pairs.csv',index=False)
pd.DataFrame(risks).to_csv(out/'risks.csv',index=False)
