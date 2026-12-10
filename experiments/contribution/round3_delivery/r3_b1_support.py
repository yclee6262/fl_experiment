"""Shared offline I/O and descriptive cluster bootstrap for work package R3-B1."""
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd

TAU = 1e-10
BOOTSTRAP_REPEATS = 50_000
BOOTSTRAP_SEED = 20261204

def source_hash(path, cache):
    if path not in cache:
        with path.open('rb') as f:
            cache[path]=hashlib.file_digest(f,'sha256').hexdigest()
    return cache[path]

def table(output,name,data):
    pd.DataFrame(data).to_csv(output/f'{name}.csv',index=False)

def truth(x,target):
    a=np.asarray(x,dtype=float)
    return abs(float(a.sum()+(a[:-1]*a[1:]).sum())-target)

@lru_cache
def resampling(n):
    return np.random.default_rng(BOOTSTRAP_SEED).multinomial(n,np.full(n,1/n),BOOTSTRAP_REPEATS)

def summary(frame, value, groups):
    records=[]
    for tags, subset in frame.groupby(groups,sort=True,dropna=False):
        tags = tags if isinstance(tags,tuple) else (tags,)
        valid=subset[subset[value].notna()].copy()
        valid['positive']=valid[value]>TAU
        valid['negative']=valid[value]<-TAU
        valid['zero']=~(valid.positive|valid.negative)
        metrics={value:'mean','positive':'mean','negative':'mean','zero':'mean'}
        metrics.update({name:'mean' for name in ('matches_peer','matches_full') if name in valid})
        clusters=valid.groupby('unit',sort=True).agg(metrics)
        line=dict(zip(groups,tags),planned_arms=len(subset),valid_arms=len(valid),cases=subset.key.nunique(),
                  valid_cases=valid.key.nunique(),clusters=len(clusters),
                  arm_mean=valid[value].mean(),arm_median=valid[value].median(),
                  median_cluster_mean=clusters[value].median())
        for metric in metrics:
            line[metric+'_n_arms']=int(valid[metric].count())
            if metric!=value:
                line[metric+'_n_true']=int(valid[metric].sum())
            line[metric+'_arm_mean']=valid[metric].mean()
            xs=clusters[metric].dropna().to_numpy(float)
            line[metric+'_n_clusters']=len(xs)
            line[metric+'_cluster_mean']=xs.mean() if len(xs) else None
            lo,hi=np.quantile(resampling(len(xs))@xs/len(xs),[.025,.975]) if len(xs)>1 else (None,None)
            line[metric+'_cluster_ci_low']=lo
            line[metric+'_cluster_ci_high']=hi
        records.append(line)
    return pd.DataFrame(records)
