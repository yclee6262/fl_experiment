"""Offline I2 comparison at frozen endpoints, with group-bootstrap summaries."""
import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

THRESHOLD=1e-10
N_RANDOM=64
SUBSET_SEED=20261208
METRICS={'sign_rate':('match','n'),'precision':('tp','called_positive'),
         'recall':('tp','true_positive'),'false_positive':('fp','true_negative'),
         'false_negative':('fn','true_positive'),'zero_recall':('correct_zero','true_zero'),
         'near_nonzero_correct':('near_match','near_n'),'mae':('absolute','n'),
         'rmse':('squared','n'),'rank_spearman':('rank','rank_n'),
         'tv':('tv','pool_n'),'reserve':('reserve','pool_n'),
         'negative_share':('negative_share','pool_n'),'missed_positive':('missed_positive','pool_truth_positive'),
         'winners':('winners','pool_n')}


def allocation(score):
    p=np.where(score>THRESHOLD,score,0.)
    totals=p.sum(axis=-1,keepdims=True)
    return np.concatenate([np.divide(p,totals,out=np.zeros_like(p),where=totals>0),totals==0],axis=-1)


def tv(a,b):
    return np.abs(a-b).sum(axis=-1)/2


def sign(a):
    return (a>THRESHOLD).astype(int)-(a< -THRESHOLD).astype(int)


def mad_q(a):
    return np.diff(np.quantile(a,[.25,.75],axis=-1),axis=0).reshape(-1)


def safe_ratio(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan),where=b>0)


def rank_corr(values, truth):
    a=rankdata(values,axis=-1)
    b=rankdata(truth)
    a,b=a-a.mean(axis=-1,keepdims=True),b-b.mean()
    return safe_ratio((a*b).sum(axis=-1),np.sqrt((a*a).sum(axis=-1)*(b*b).sum()))


def per_case(score, truth, complete):
    """Accept one or many frozen policies of the same case."""
    v=np.atleast_2d(score)
    y=sign(truth)
    z=sign(v)
    ok=z==y
    near=(abs(truth)<=1e-7)&(y!=0)
    rank=rank_corr(v,truth) if complete else np.full(len(v),np.nan)
    cand=allocation(v)
    gt=allocation(truth)
    awards=cand[:,:-1]>0
    summary=dict(n=len(y),match=ok.sum(axis=-1),tp=((z==1)&(y==1)).sum(-1),called_positive=(z==1).sum(-1),
        true_positive=sum(y==1),true_negative=sum(y==-1),fp=((z==1)&(y==-1)).sum(-1),
        fn=((z==-1)&(y==1)).sum(-1),true_zero=sum(y==0),correct_zero=((z==0)&(y==0)).sum(-1),
        near_n=int(sum(near)),near_match=ok[:,near].sum(-1),absolute=abs(v-truth).sum(-1),squared=((v-truth)**2).sum(-1),
        rank=np.nan_to_num(rank),rank_n=np.isfinite(rank).astype(float),pool_n=int(complete),
        tv=tv(cand,gt) if complete else 0.,reserve=cand[:,-1] if complete else 0.,
        negative_share=cand[:,:-1][:,y==-1].sum(-1) if complete else 0.,
        missed_positive=(~awards[:,y==1]).sum(-1) if complete else 0.,
        pool_truth_positive=sum(y==1) if complete else 0.,winners=awards.sum(-1) if complete else 0.)
    collapsed={key:float(np.mean(value)) for key,value in summary.items()}
    collapsed.update(replicates=len(v),
                     random_sign_sd=float(np.std(ok.mean(-1))) if len(v)>1 else np.nan,
                     random_tv_sd=float(np.std(tv(cand,gt))) if len(v)>1 and complete else np.nan)
    return collapsed


def fold_metrics(tab,bootstrap):
    cols=sorted({x for pair in METRICS.values() for x in pair})
    arr=tab.groupby('seed')[cols].sum().reindex(np.arange(30000,30030),fill_value=0)
    n=arr.to_numpy()
    total=n.sum(0)
    sim=bootstrap@n
    position={c:i for i,c in enumerate(cols)}
    row={}
    for key,(x,y) in METRICS.items():
        f=np.sqrt if key=='rmse' else lambda z:z
        row[key]=float(f(safe_ratio(total[position[x]],total[position[y]])))
        samples=f(safe_ratio(sim[:,position[x]],sim[:,position[y]]))
        finite=samples[np.isfinite(samples)]
        row[key+'_lo'],row[key+'_hi']=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
    return dict(**row,arms=int(total[position['n']]),pools=int(total[position['pool_n']]),teams=tab.seed.nunique(),
                cases=len(tab),random_sign_sd=tab.random_sign_sd.mean(),random_tv_sd=tab.random_tv_sd.mean())


def compare_summaries(full, sizes, path):
    estimates=[]; size_summ=[]; paired=[]
    draw=np.random.default_rng(20261208).multinomial(30,np.full(30,1/30),20_000)
    for label,v in [('all',full),*[(f'{p}/D{d}/rho{r}',g) for (p,d,r),g in full.groupby(['package','dimension','rho'])],
                    *[(p,g) for p,g in full.groupby('package')]]:
        for (role,judge),g in v.groupby(['role','judge']):
            estimates.append(dict(scope=label,role=role,judge=judge,**fold_metrics(g,draw)))
        for role,g in v.groupby('role'):
            ref=g[g.judge.eq('U')].sort_values(['seed','package','key'])
            if ref.empty:
                continue
            for j,b in g.groupby('judge'):
                b=b.sort_values(['seed','package','key'])
                assert np.array_equal(b.key,ref.key) and np.array_equal(b.package,ref.package)
                for metric,a,num,den in [('sign_rate','sign_rate','match','n'),('tv','tv','tv','pool_n')]:
                    assert np.array_equal(b[den],ref[den])
                    q=pd.DataFrame(dict(seed=b.seed,difference=b[num].to_numpy()-ref[num].to_numpy(),den=b[den]))
                    q=q.groupby('seed').sum().reindex(np.arange(30000,30030),fill_value=0)
                    dif=safe_ratio(draw@q.difference.to_numpy(),draw@q.den.to_numpy())
                    finite=dif[np.isfinite(dif)]
                    lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
                    paired.append(dict(scope=label,role=role,judge=j,reference='U',metric=metric,
                        delta=float(safe_ratio(q.difference.sum(),q.den.sum())),low=lo,high=hi))
    # At each H, compare top/random with both full-panel sizes on exactly the same tasks.
    full_size=sizes[sizes.size_label.eq('all')]
    for size in (1,2,3,5,10):
        short=sizes[sizes.size_label.eq(str(size))]
        pool=short[['package','key']].drop_duplicates()
        current=full_size.merge(pool,on=['package','key'],validate='many_to_one')
        block=pd.concat([short,current])
        for scope,g in [('own',short),('matched_H',block),('common_H5',block[block.H.ge(5)])] if size<=5 else [('own',short),('matched_H',block)]:
            for (role,judge),c in g.groupby(['role','judge']):
                size_summ.append(dict(H_requested=size,scope=scope,role=role,judge=judge,coverage=c[['key','package']].drop_duplicates().shape[0]/360,
                    logical_calls=c.logical_calls.mean(),mean_unique_calls=c.unique_calls.mean(),**fold_metrics(c,draw)))
    for label,data in [('metrics',estimates),('paired-vs-U',paired),('panel-size-summary',size_summ)]:
        pd.DataFrame(data).to_csv(path/(label+'.csv'),index=False,na_rep='N/A')


def score_data(args):
    path=args.output
    path.mkdir(parents=True,exist_ok=False)
    sys.path[:0]=[str(args.experiment),str(args.experiment/'experiments/alpha/methods')]
    from experiments.alpha.small_shifts.eu_supplement.run import eu_weights
    read=lambda n:pd.read_csv(args.inputs/(n+'.csv'),float_precision='round_trip')
    cases=read('case-inventory')
    saved=read('base-arms').groupby(['package','key'])
    preds=read('endpoint-predictions').groupby(['package','key'])
    providers=read('provider-inventory').groupby(['package','key'])
    blind=read('blind-predictions').set_index(['checkpoint','agent_id','blind_index'])
    scores_rows=[]; size_rows=[]; alloc_rows=[]; fit_rows=[]; obs_rows=[]; inv_agg=[]; diag=[]; cache_requested={}
    for case in cases.itertuples():
        meta={k:getattr(case,k) for k in ('package','key','seed','target','dimension','rho','H','K','checkpoint')}
        b=providers.get_group((case.package,case.key))
        if not case.H:
            continue
        roster=list(map(int,case.roster.split(',')))
        members=list(map(int,case.outside.split(',')))
        m=b.set_index('agent_id').loc[members,'mse'].to_numpy()
        input_x=np.arange(20,dtype=float).reshape(-1,1)
        frozen=blind.loc[case.checkpoint]
        y=frozen.loc[members[0]].y.to_numpy()
        k=(case.checkpoint,tuple(members),tuple(m))
        matrix=np.column_stack([frozen.loc[j].prediction.to_numpy() for j in members])
        if k not in cache_requested:
            ts=perf_counter()
            weights,audit=eu_weights(members,input_x,y,matrix,m,[],case.target)
            cache_requested[k]=(weights,audit,perf_counter()-ts)
        weights,audit,fit_time=cache_requested[k]
        assert np.allclose(((matrix-y[:,None])**2).mean(0),m,atol=1e-8,rtol=0)
        qualities={q:float(np.mean((matrix@v-y)**2)) for q,v in weights.items()}
        for q,v in weights.items():
            for j,w in zip(members,v,strict=True):
                fit_rows.append(dict(**meta,judge=q,agent_id=j,weight=w,ensemble_fit_fallback=audit['fallback_reason'],
                    fit_key=str(k),fit_seconds_shared=fit_time,insample_mse=qualities[q],member_blind_mse=m[members.index(j)]))
        base=saved.get_group((case.package,case.key)).set_index(['role','owner'],verify_integrity=True)
        f=preds.get_group((case.package,case.key)).set_index(['role','owner','agent_id'],verify_integrity=True)
        ox=f.original.unstack('agent_id').loc[base.index,members].to_numpy()
        nx=f.removed.unstack('agent_id').loc[base.index,members].to_numpy()
        assert np.allclose(ox,ox[0])
        oe,ne=abs(ox-case.target),abs(nx-case.target)
        lossdiff=ne-oe
        scored={q:ne@v-oe@v for q,v in weights.items()}
        scored['Median']=np.median(ne,axis=1)-np.median(oe,axis=1)
        scored.update({q:base[q].to_numpy() for q in ('peer','full','truth')})
        original=base.saved_external.to_numpy()
        assert np.max(abs(scored['U']-original))<1e-12
        truth=base.truth.to_numpy()
        signs=sign(lossdiff)
        width=np.std(lossdiff,axis=-1)
        # Diagnostic leave-one-evaluator-out, retaining the original fitted weights.
        leave={}
        for q in ('U','Q','E','EU','Median'):
            repetitions=[]
            if case.H>1:
                for index in range(case.H):
                    keep=np.arange(case.H)!=index
                    if q=='Median':
                        x=np.median(ne[:,keep],axis=1)-np.median(oe[:,keep],axis=1)
                    else:
                        w=weights[q][keep]
                        x=lossdiff[:,keep]@(w/w.sum()) if w.sum()>1e-15 else np.full(len(truth),np.nan)
                    repetitions.append(x)
            leave[q]=np.array(repetitions).reshape(-1,len(truth))
        masks={role:base.index.get_level_values('role')==role for role in ('A','M')}
        complete={role:int(mask.sum())==case.K for role,mask in masks.items()}
        num_endpoints=1+len(truth)
        observed_unique=len(set(base.origin_wire)|set(base.removed_wire))
        prev_mse=b[b.member_kind.eq('selected')].mse.mean()
        ordered=np.lexsort((members,m))
        rng=np.random.default_rng(np.random.SeedSequence([SUBSET_SEED,case.seed,case.dimension,int(case.rho*10),1 if case.package=='E1' else 2]))
        random_order=rng.random((N_RANDOM,case.H)).argsort(axis=-1)
        numerics={'mse_mean':m.mean(),'mse_median':np.median(m),'mse_best':m.min(),'mse_worst':m.max(),
                  'mse_sd':m.std(),'mse_gap':m.mean()-prev_mse,'blind_U_mse':qualities['U']}
        def metadata(role,judge):
            return dict(**meta,role=role,judge=judge)
        for role,mask in masks.items():
            for judge,values in scored.items():
                scores_rows.append(dict(**metadata(role,judge),**per_case(values[mask],truth[mask],complete[role])))
            for q in scored.keys()-{'peer','full','truth','E','EU','Median'}:
                size_rows.append(dict(**metadata(role,q),size_label='all',logical_calls=case.H*num_endpoints,
                          unique_calls=case.H*observed_unique,**per_case(scored[q][mask],truth[mask],complete[role])))
            for size in (1,2,3,5,10):
                if case.H<size:
                    continue
                top=lossdiff[:,ordered[:size]].mean(axis=-1)
                random=lossdiff[:,random_order[:,:size]].mean(axis=-1).T
                for j,x in [('Top-MSE/U',top),('Random/U',random)]:
                    size_rows.append(dict(**metadata(role,j),size_label=str(size),logical_calls=size*num_endpoints,
                        unique_calls=size*observed_unique,**per_case(x[...,mask],truth[mask],complete[role])))
            if complete[role]:
                for judge,values in scored.items():
                    a=allocation(values[mask])
                    gt=allocation(truth[mask])
                    ysign=sign(truth[mask])
                    rec=dict(**metadata(role,judge),pool_tv=tv(a,gt),reserved=a[-1],winners=int((a[:-1]>0).sum()),
                        neg_share=a[:-1][ysign==-1].sum(),missed=int(((a[:-1]==0)&(ysign==1)).sum()),
                        true_pos=int((ysign==1).sum()),vector=json.dumps(a.tolist()),truth_vector=json.dumps(gt.tolist()))
                    alloc_rows.append(rec)
                for q,l in leave.items():
                    valid=l[:,mask][np.isfinite(l[:,mask]).all(axis=-1)]
                    ref=allocation(scored[q][mask])
                    delta=tv(allocation(valid),ref) if len(valid) else np.array([])
                    diag.append(dict(**metadata(role,q),loo_valid=len(valid),loo_planned=case.H if case.H>1 else 0,
                        loo_mean_tv=delta.mean() if len(delta) else np.nan,loo_max_tv=delta.max() if len(delta) else np.nan,
                        loo_mean_arm_sign_flip=float(np.mean(sign(valid)!=sign(scored[q][mask]))) if len(valid) else np.nan))
            indices=np.flatnonzero(mask)
            for i in indices:
                arm={}
                for key,z in [('original_prediction',ox),('removed_prediction',nx),('original_residual',oe),('removed_residual',ne),('individual_delta',lossdiff)]:
                    x=z[i]
                    quant=np.quantile(x,[.25,.75])
                    arm.update({key+'_sd':np.std(x),key+'_range':np.ptp(x),key+'_iqr':quant[1]-quant[0]})
                lr=leave['U'][:,i]
                m_sign=sign(scored['U'][i:i+1])[0]
                n_signs=np.array([(signs[i]==k).sum() for k in (-1,0,1)])
                arm.update(individual_positive_share=n_signs[2]/case.H,individual_negative_share=n_signs[0]/case.H,
                    sign_pair_agreement=(sum(n_signs*(n_signs-1))/(case.H*(case.H-1)) if case.H>1 else np.nan),
                    margin_over_sd=abs(scored['U'][i])/(width[i]+1e-8),
                    loo_sign_flip=np.mean(sign(lr)!=m_sign) if len(lr) else np.nan,
                    score_abs_error=abs(scored['U'][i]-truth[i]),agreement=float(m_sign==sign(truth[i:i+1])[0]),
                    truth=truth[i],owner=base.index[i][1],
                    **{f'score_{judge}':v[i] for judge,v in scored.items()})
                obs_rows.append(dict(**meta,role=role,**numerics,**arm))
        if complete['A'] and complete['M']:
            def alloc(j,r):
                return allocation(scored[j][masks[r]]) # verified common owner order below
            assert tuple(base[masks['A']].index.get_level_values('owner'))==tuple(base[masks['M']].index.get_level_values('owner'))
            tref=(alloc('truth','A')+alloc('truth','M'))/2
            for a,z in [(q,q) for q in scored]+[('U','Q'),('Q','U'),('U','Median'),('Median','U')]:
                c=(alloc(a,'A')+alloc(z,'M'))/2
                inv_agg.append(dict(**meta,A=a,M=z,combined_tv=tv(c,tref),combined_reserve=c[-1]))
    full=pd.DataFrame(scores_rows)
    sizes=pd.DataFrame(size_rows)
    for name,table in [('per-case-metrics',full),('per-case-panel-size',sizes),('weights',fit_rows),('pool-allocations',alloc_rows),
                       ('dual-pools',inv_agg),('host-observables-arms',obs_rows),('leave-one-evaluator-pools',diag)]:
        pd.DataFrame(table).to_csv(path/(name+'.csv'),index=False,na_rep='N/A')
    reg=dict(random_replicates=N_RANDOM,seed=SUBSET_SEED,sign_threshold=THRESHOLD,unique_weight_fits=len(cache_requested),
             fit_seconds_sum=sum(v[2] for v in cache_requested.values()),size_grid=[1,2,3,5,10],
             role_reference_order='formal frozen roster; same members for both role scores; pool missing if any required owner arm fails')
    (path/'analysis-parameters.json').write_text(json.dumps(reg,indent=2)+'\n')
    compare_summaries(full,sizes,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','inputs','output'):
        p.add_argument('--'+name,type=Path,required=True)
    score_data(p.parse_args())


if __name__=='__main__':
    main()
