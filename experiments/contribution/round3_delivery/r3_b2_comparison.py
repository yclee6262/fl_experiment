"""Compare frozen paired scorers, candidate allocation and exploratory stability."""
import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r3_b2_forward import TAU, sha

JUDGES=['full','peer','truth','unselected','pooled']
BASE=JUDGES[:3]
KEY=['package','key','owner','role']
B=50_000
SEED=20261204

@lru_cache
def bootstrap(n):
    return np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),B)

def stats(frame,column,unit='unit'):
    vals=frame[column].dropna()
    if 'case_unit' in frame:
        cm=frame.groupby([unit,'case_unit'])[column].mean().dropna()
        x=cm.groupby(level=0).mean().to_numpy()
    else:
        x=frame.groupby(unit)[column].mean().dropna().to_numpy()
    if len(x)>1:
        lo,hi=np.quantile(bootstrap(len(x))@x/len(x),[.025,.975])
    else:
        lo=hi=np.nan
    return {'n':len(vals),'clusters':len(x),'row_mean':vals.mean(),'row_median':vals.median(),
            'cluster_mean':x.mean() if len(x) else np.nan,'ci_low':lo,'ci_high':hi}

def sign(x):
    return np.sign(x.where(x.abs()>TAU,0)).where(x.notna())

def common(frame, judges):
    return frame[frame[judges].notna().all(axis=1)]

def distributions(x, judges, identifier):
    rows=[]; pairs=[]; confusion=[]
    for judge in judges:
        xx=x[x[judge].notna()].copy()
        tri=sign(xx[judge])
        for s,field in [(-1,'negative'),(0,'zero'),(1,'positive')]:
            xx[field]=tri.eq(s).astype(float)
        for metric in [judge,'negative','zero','positive']:
            rec=stats(xx,metric)
            rows.append(dict(**identifier,evaluator=judge,metric='score' if metric==judge else metric,
                             count=int(xx[metric].sum()) if metric!=judge else None,**rec))
    for left,right in combinations(judges,2):
        pair=common(x,[left,right]).copy()
        l,r=sign(pair[left]),sign(pair[right])
        pair['agree']=l.eq(r).astype(float)
        pairs.append(dict(**identifier,left=left,right=right,agree=int(pair.agree.sum()),**stats(pair,'agree')))
        for s in (-1,0,1):
            for t in (-1,0,1):
                confusion.append(dict(**identifier,left=left,right=right,left_sign=s,right_sign=t,
                                      n=int((l.eq(s)&r.eq(t)).sum())))
    return rows,pairs,confusion

def blocks(frame):
    for key,df in [('all',frame),('E1/E2',frame[frame.package.isin(['E1','E2'])]),('E3',frame[frame.package=='E3'])]:
        yield dict(slice=key),df
    for fields in [['package','target'],['package','target','dimension','group'],
                   ['package','target','owner_type']]:
        if not set(fields)<=set(frame.columns):
            continue
        for ids,block in frame.groupby(fields,dropna=False,sort=True):
            yield dict(slice=' x '.join(fields),**dict(zip(fields,ids))),block

def score_comparisons(df):
    rows=[]; pair_rows=[]; confusion=[]; coverage=[]
    for label,block in blocks(df):
        for tag,columns in [('all-five',JUDGES),('base-common',BASE),
                            ('unselected-common',BASE+['unselected']),('pooled-common',BASE+['pooled'])]:
            chosen=common(block,columns)
            idx=dict(**label,sample=tag)
            coverage.append(dict(**idx,planned_arms=len(block),valid_arms=len(chosen),
                                 valid_cases=chosen[['package','key']].drop_duplicates().shape[0],
                                 units=chosen.unit.nunique()))
            if not len(chosen):
                continue
            a,b,c=distributions(chosen,columns,idx)
            rows.extend(a); pair_rows.extend(b); confusion.extend(c)
        # The respective complete pair is the denominator of each cell.
        for j in JUDGES:
            coverage.append(dict(**label,sample=f'{j}-available',planned_arms=len(block),
                                 valid_arms=int(block[j].notna().sum()),
                                 valid_cases=block.loc[block[j].notna(),['package','key']].drop_duplicates().shape[0],
                                 units=block.loc[block[j].notna(),'unit'].nunique()))
        _,a,b=distributions(block,JUDGES,dict(**label,sample='pairwise'))
        pair_rows.extend(a); confusion.extend(b)
    return rows,pair_rows,confusion,coverage

def allocate(scores):
    valid=np.isfinite(scores).all(axis=-1)
    pos=np.where(scores>TAU,scores,0)
    total=pos.sum(axis=-1,keepdims=True)
    shares=np.divide(pos,total,where=total>0,out=np.zeros_like(pos))
    result=np.concatenate([shares,total==0],axis=-1)
    result[~valid]=np.nan
    return result

def tv(a,b):
    return .5*np.abs(a-b).sum(axis=-1)

def pool_comparisons(df):
    rows=[]
    for (pkg,key),g in df.groupby(['package','key']):
        g=g.sort_values('owner')
        m=g.iloc[0]
        owners=list(map(int,g.owner))
        assert len(set(owners))==len(owners)
        d={j:allocate(g[j].to_numpy()[None,:])[0] for j in JUDGES}
        record=dict(package=pkg,key=key,role='model',team=m.team,target=m.target,dimension=m.dimension,
                    group=m.group,unit=m.unit,case_unit=m.case_unit,size=len(owners),owners=','.join(map(str,owners)))
        for judge,alloc in d.items():
            v=np.isfinite(alloc).all()
            record[judge+'_scores']=int(g[judge].notna().sum())
            record[judge+'_defined']=bool(v)
            record[judge+'_reserve']=float(alloc[-1]) if v else None
            record[judge+'_allocation']=json.dumps(alloc.tolist()) if v else None
        for a,b in combinations(JUDGES,2):
            record['tv_'+a+'_'+b]=float(tv(d[a],d[b]))
        rows.append(record)
    cases=pd.DataFrame(rows)
    out=[]; tvrows=[]
    for block_label,block in blocks(cases):
        sets=[('all-five',JUDGES),('base-common',BASE),('unselected-common',BASE+['unselected']),
              ('pooled-common',BASE+['pooled'])]
        for sample,judges in sets:
            available=block[block[[f'{x}_defined' for x in judges]].all(axis=1)]
            for j in judges:
                out.append(dict(**block_label,sample=sample,evaluator=j,planned_pools=len(block),
                                unavailable_pools=int((~block[f'{j}_defined']).sum()),
                                fully_reserved=int(available[f'{j}_reserve'].eq(1).sum()),
                                **stats(available,f'{j}_reserve')))
        for j in JUDGES:
            q=block[block[f'{j}_defined']]
            out.append(dict(**block_label,sample='own-available',evaluator=j,planned_pools=len(block),
                            unavailable_pools=len(block)-len(q),fully_reserved=int(q[f'{j}_reserve'].eq(1).sum()),
                            **stats(q,f'{j}_reserve')))
        for x,y in combinations(JUDGES,2):
            tvrows.append(dict(**block_label,left=x,right=y,planned_pools=len(block),**stats(block,f'tv_{x}_{y}')))
    return cases,out,tvrows

@lru_cache
def disjoint(m):
    sets=np.array(list(combinations(range(15),m)))
    # Build disjoint pairs directly, avoiding all pair matrices at scale 5.
    ids={tuple(a):i for i,a in enumerate(sets)}
    left=[]; right=[]
    space=set(range(15))
    for i,a in enumerate(sets):
        for b in combinations(sorted(space-set(a)),m):
            j=ids[b]
            if j>i:
                left.append(i); right.append(j)
    return sets,np.array(left),np.array(right)

def stability(df):
    """Exploratory E3 model-pool shadow comparison; disjoint subset pairs by team and target."""
    rows=[]
    e3=df[df.package=='E3']
    for (team,target),g in e3.groupby(['team','target']):
        start=g[['key','r','w']].drop_duplicates().sort_values(['r','w'])
        assert len(start)==15 and set(zip(start.r.astype(int),start.w.astype(int)))=={(r,w) for r in range(5) for w in range(3)}
        for j in BASE+['pooled']:
            matrix=g.pivot(index='key',columns='owner',values=j).reindex(start.key).to_numpy()
            assert np.isfinite(matrix).all()
            initial=allocate(matrix)
            for m in (1,3,5):
                index,l,r=disjoint(m)
                combinations_={'score_first':allocate(matrix[index].mean(axis=1)),
                               'allocation_first':initial[index].mean(axis=1)}
                for method,a in combinations_.items():
                    dist=tv(a[l],a[r])
                    rows.append(dict(team=team,unit=team,target=target,group=g.group.iloc[0],
                                     evaluator=j,m=m,method=method,subsets=len(index),disjoint_pairs=len(dist),
                                     mean_tv=float(dist.mean()),model_pool_tv20=float((dist<=.2).mean()),
                                     reserve_subset_fraction=float((a[:,-1]>=1-1e-12).mean())))
    tm=pd.DataFrame(rows)
    aggregates=[]
    for labels,g in tm.groupby(['group','target','evaluator','m','method']):
        for metric in ('mean_tv','model_pool_tv20','reserve_subset_fraction'):
            aggregates.append(dict(zip(['group','target','evaluator','m','method'],labels),
                                   metric=metric,disjoint_pairs=int(g.disjoint_pairs.sum()),**stats(g,metric)))
    return tm,aggregates

def main(r3,forward,out):
    out.mkdir(parents=True,exist_ok=False)
    mf=json.loads((forward/'manifest.json').read_text())
    assert mf['mode']=='full' and sha(forward/'scores.csv')==mf['outputs']['scores.csv']
    prior=r3/'results/R3-B1/B01-arms.csv'
    assert sha(prior)==mf['inputs'][str(prior)]
    table=pd.read_csv(prior).rename(columns={'true_delta':'truth'})
    table['role']='model'
    table['unit']=np.where(table.package=='E3','Task11/','Task8/')+table.seed.astype(str)
    table['case_unit']=np.where(table.package=='E3',table.team+'/'+table.target.astype(str),table.package+'/'+table.key)
    new=pd.read_csv(forward/'scores.csv')
    assert len(table)==len(new)==4068
    joined=table.merge(new[KEY+['evaluator','score','reason','panel_size','r','w','original_loss','removed_loss']],
                       on=KEY,validate='one_to_one')
    assert len(joined)==4068
    for name in ('unselected','pooled'):
        joined[name]=joined.score.where(joined.evaluator==name)
    eligible=joined[['package','key','panel_size','evaluator']].drop_duplicates()
    assert len(eligible)==960
    assert joined.unselected.count()+joined.pooled.count()==joined.score.count()
    assert common(joined,JUDGES).empty
    ds,pa,cf,coverage=score_comparisons(joined)
    pooled_cases,pool_rates,tvs=pool_comparisons(joined)
    team,tr=stability(joined)
    grouped=new.groupby(['package','evaluator','reason'],dropna=False).size().rename('arms').reset_index()
    for name,data in [('joined-arms',joined),('coverage',coverage),('scores-distribution',ds),
                      ('pairwise-agreement',pa),('three-way-sign-confusion',cf),
                      ('model-pools',pooled_cases),('model-pool-reserve',pool_rates),('allocation-tv',tvs),
                      ('E3-stability-teams',team),('E3-stability-summary',tr),('missing-reasons',grouped)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    manifest={'scope':'model removal only; exploratory reserve-only model-pool stability',
              'B01_scores_sha256':sha(prior),'forward_manifest_sha256':sha(forward/'manifest.json'),
              'script_sha256':sha(Path(__file__)),'tau':TAU,'bootstrap_repeats':B,'bootstrap_seed':SEED,
              'cluster':'equal case or team-target means within seed blocks; Task8 shared seeds across targets/dimensions/conditions and Task11 shared seeds across team cohorts and both targets',
              'outputs':{p.name:sha(p) for p in sorted(out.glob('*.csv'))}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Complete comparison; external pair overlap:',len(common(joined,JUDGES)))
    print('Valid scores',joined[JUDGES].count().to_dict())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('round3-root','forward','output'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    main(args.round3_root.resolve(),args.forward.resolve(),args.output.resolve())
