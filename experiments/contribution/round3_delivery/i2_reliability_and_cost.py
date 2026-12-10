"""Describe I2 observables, held-seed coverage/risk, and frozen-query accounting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

IDS=['package','key','role']
ROLE_CUES=['mse_mean','mse_median','mse_best','mse_worst','mse_sd','mse_gap','blind_U_mse',
           'original_prediction_sd','removed_prediction_sd','original_prediction_range','removed_prediction_range',
           'original_prediction_iqr','removed_prediction_iqr','original_residual_sd','removed_residual_sd',
           'individual_delta_sd','individual_delta_iqr','individual_positive_share','individual_negative_share',
           'sign_pair_agreement','margin_over_sd','loo_sign_flip']
# Declare the direction and selection measures before examining the endpoint performance.
ARM_COVERAGE={'mse_mean':-1,'sign_pair_agreement':1,'margin_over_sd':1,'loo_sign_flip':-1}
POOL_COVERAGE={'mse_mean':-1,'sign_pair_agreement':1,'margin_over_sd':1,'loo_max_tv':-1}


def rho_ci(frame,x,y):
    z=frame[['seed',x,y]].dropna()
    if z[x].nunique()<2 or z[y].nunique()<2:
        return np.nan,np.nan,np.nan,len(z),z.seed.nunique()
    seed=sorted(z.seed.unique())
    value=spearmanr(z[x],z[y]).statistic
    # Recompute ranks after omitting each entire source seed. This preserves both goals and all dimensions.
    jk=np.asarray([spearmanr(q[x],q[y]).statistic for g in seed if len(q:=z[z.seed.ne(g)])>1])
    finite=jk[np.isfinite(jk)]
    err=np.sqrt((len(finite)-1)/len(finite)*np.sum((finite-finite.mean())**2)) if len(finite)>2 else np.nan
    return value,max(-1,value-1.96*err),min(1,value+1.96*err),len(z),len(seed)


def relations(a,indicators,outcomes,unit):
    rows=[]; bins=[]
    for role,g in a.groupby('role'):
        for metric in indicators:
            for output in outcomes:
                rho,lo,hi,n,ng=rho_ci(g,metric,output)
                rows.append(dict(unit=unit,role=role,observable=metric,outcome=output,n=n,seed_clusters=ng,spearman=rho,lo=lo,hi=hi))
            q=g[np.isfinite(g[metric])].copy()
            if q[metric].nunique()<2:
                continue
            q['bucket']=pd.qcut(q[metric],4,duplicates='drop',labels=False)
            means=q.groupby('bucket',dropna=True)
            for level,z in means:
                bins.append(dict(unit=unit,role=role,observable=metric,bucket=int(level)+1,n=len(z),
                    low=z[metric].min(),high=z[metric].max(),seeds=z.seed.nunique(),**{k:z[k].mean() for k in outcomes}))
    return rows,bins


def coverage(a,signals,unit):
    records=[]
    metrics=['agreement','score_abs_error'] if unit=='arm' else ['pool_tv','neg_share','rank_correlation']
    for role,g in a.groupby('role'):
        tune=g[g.seed.mod(2).eq(0)]
        test=g[g.seed.mod(2).eq(1)]
        for mark,direction in signals.items():
            live=tune[mark].dropna()*direction
            for retain in [.25,.50,.75,1.]:
                if retain<1:
                    threshold=np.quantile(live,1-retain)
                    chosen=test[(test[mark]*direction)>=threshold]
                else:
                    threshold=np.nan
                    chosen=test
                records.append(dict(unit=unit,role=role,observable=mark,calibration_nominal_coverage=retain,
                    calibration_n=len(tune),calibration_seeds=tune.seed.nunique(),holdout_n=len(test),holdout_seeds=test.seed.nunique(),
                    threshold=threshold*direction,eligible_holdout=test[mark].count(),kept=len(chosen),coverage=len(chosen)/len(test),
                    **{m:chosen[m].mean() for m in metrics}))
    return records


def size_contrasts(size):
    output=[]
    draw=np.random.default_rng(20261208).multinomial(30,np.full(30,1/30),20_000)
    for role,z in size.groupby('role'):
        options={(n,j):g.set_index(['package','key']) for (n,j),g in z.groupby(['size_label','judge'])}
        todo=[((str(h),'Top-MSE/U'),other) for h in (1,2,3,5,10) for other in ((str(h),'Random/U'),('all','U'))]
        todo.append((('5','Top-MSE/U'),('3','Top-MSE/U')))
        for a,b in todo:
            both=options[a].join(options[b][['match','n','pool_n','tv']],rsuffix='_b',how='inner',validate='one_to_one')
            for metric,num,den in [('sign','match','n'),('tv','tv','pool_n')]:
                assert np.array_equal(both[den],both[den+'_b'])
                q=both.assign(delta=both[num]-both[num+'_b']).groupby('seed')[['delta',den]].sum()
                q=q.reindex(np.arange(30000,30030),fill_value=0)
                counts=draw@q[den].to_numpy()
                rep=(draw@q.delta.to_numpy())[counts>0]/counts[counts>0]
                lo,hi=np.quantile(rep,[.025,.975])
                output.append(dict(role=role,left_size=a[0],left_policy=a[1],right_size=b[0],right_policy=b[1],
                    metric=metric,cases=len(both),denominator=int(both[den].sum()),delta=q.delta.sum()/q[den].sum(),lo=lo,hi=hi))
    return output


def within_condition(arms):
    rows=[]
    cues=['mse_mean','blind_U_mse','sign_pair_agreement','margin_over_sd','loo_sign_flip']
    for (p,d,r,role),g in arms.groupby(['package','dimension','rho','role']):
        for cue in cues:
            for output in ['agreement','score_abs_error']:
                rho,lo,hi,n,ng=rho_ci(g,cue,output)
                rows.append(dict(package=p,dimension=d,rho=r,role=role,observable=cue,outcome=output,
                                 n=n,seed_clusters=ng,spearman=rho,lo=lo,hi=hi))
    return rows


def run(args):
    f=lambda n:pd.read_csv(args.inputs/(n+'.csv'))
    g=lambda n:pd.read_csv(args.analysis/(n+'.csv'))
    inv=f('case-inventory')
    people=f('provider-inventory')
    roles=g('host-observables-arms')
    pools=g('pool-allocations').query('judge=="U"').copy()
    sensitivity=g('leave-one-evaluator-pools')
    a=roles.groupby(IDS,as_index=False)[ROLE_CUES].mean()
    p=pools.merge(a,on=IDS,validate='one_to_one').merge(sensitivity.query('judge=="U"')[IDS+['loo_max_tv']],on=IDS,validate='one_to_one')
    b=g('per-case-metrics').query('judge=="U"')
    p=p.merge(b[IDS+['rank','rank_n']],on=IDS,validate='one_to_one')
    p['rank_correlation']=p['rank'].where(p.rank_n>0)
    arm_rel,arm_bins=relations(roles,ROLE_CUES,['agreement','score_abs_error'],'arm')
    pool_rel,pool_bins=relations(p,ROLE_CUES+['loo_max_tv'],['pool_tv','neg_share','rank_correlation'],'pool')
    cov=coverage(roles,ARM_COVERAGE,'arm')+coverage(p,POOL_COVERAGE,'pool')
    avail=[]
    for label,subset in [('all',inv),*[(f'{p}/D{d}/rho{r}',z) for (p,d,r),z in inv.groupby(['package','dimension','rho'])]]:
        h=subset.H
        m=subset[subset.H.gt(0)]
        avail.append(dict(scope=label,cases=len(subset),available=len(m),H_mean=h.mean(),H_median=h.median(),H_min=h.min(),H_max=h.max(),
            **{f'H_ge_{n}':int(h.ge(n).sum()) for n in [1,2,3,5,10]},K_mean=subset.K.mean(),
            mean_selected_mse=m.selected_mean_mse.mean(),mean_outside_mse=m.outside_mean_mse.mean(),
            cases_outside_mean_mse_higher=int((m.outside_mean_mse>m.selected_mean_mse).sum()),marked_outside=0))
    available=pd.DataFrame(avail)
    marks=people.query('member_kind=="outside" and marked==True')
    assert marks.empty # record check, never impose a new panel restriction
    matched=[]
    for key,v in inv.groupby('key'):
        if len(v)!=2:
            continue
        a,b=(set(str(r.outside).split(',')) if r.H else set() for r in v.itertuples())
        matched.append(dict(key=key,shared_count=len(a&b),same_panel=a==b,at_least_one_common=bool(a&b)))
    dual=g('dual-pools')
    mix=dual.groupby(['A','M'],as_index=False).agg(cases=('combined_tv','size'),combined_tv=('combined_tv','mean'),
                                                   full_reserve_both=('combined_reserve',lambda s:(s>=1-1e-12).mean()))
    actual=inv[inv.H>0].copy()
    actual['raw_pairs_reference_samples']=actual.H*(actual.A_valid+actual.M_valid)*2
    actual['after_shared_base_logical_samples']=actual.H*(1+actual.A_valid+actual.M_valid)
    actual['nominal_m1_cap']=actual.H*(1+2*actual.K)
    actual['case_dedup_float32_payload']=actual.observed_case_endpoint_samples*4*(actual.dimension+1)
    actual['scoring_over_role_search']=actual.observed_case_endpoint_samples/actual.role_search_calls
    summaries=[('availability',available),('panel-cross-target',matched),('host-observable-pools',p),
               ('host-observable-correlations',arm_rel+pool_rel),('host-observable-quantile-bins',arm_bins+pool_bins),
               ('host-coverage-risk',cov),('dual-pool-summary',mix),('case-cost',actual),
               ('host-observables-within-condition',within_condition(roles)),
               ('panel-size-paired',size_contrasts(g('per-case-panel-size')))]
    for name,data in summaries:
        pd.DataFrame(data).to_csv(args.analysis/(name+'.csv'),index=False,na_rep='N/A')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','analysis'):
        p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())


if __name__=='__main__':
    main()
