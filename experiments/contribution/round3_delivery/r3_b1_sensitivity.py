"""Reuse the recorded E4–E6 and policy-readiness studies."""
from collections import defaultdict
from itertools import product
import csv
import json

import numpy as np
import pandas as pd

from r3_b1_support import source_hash, table

LEVELS=(.10,.25,.50,.80,.95)
SCOPES=('anchor','model','bonus','joint_acceptance')
FIELDS={'anchor':('anchor_calls','anchor_peer_calls','original_endpoint_calls'),
        'model':('model_calls','model_peer_calls','original_endpoint_calls'),
        'bonus':('primary_incremental_calls',),'joint_acceptance':('primary_incremental_calls',)}
KEYS=('cohort','target','method','part','scope','anchor_or_pool_tv_percent','model_tv_percent')

def read(p,cache,expected=None):
    actual=source_hash(p,cache)
    if expected is not None:
        assert actual==expected,p
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def cases(root,out,cache,geometry):
    formal=root/'outputs/round2_whole_task_roles/formal_v1'
    run=formal/'analysis'
    manifest=json.loads((run/'manifest.json').read_text())
    for name in ('E4','E5','E6'):
        for suffix in (('arms','pools','pool_intervals','accounting') if name!='E6' else ('rates','projection','case_weighted')):
            path=run/f'{name}_{suffix}.csv'
            source_hash(path,cache)
            assert cache[path]==manifest['files'][path.name]
    pools=[]; counts=[]; accounting=[]
    for exp in ('E4','E5'):
        arms=pd.read_csv(run/f'{exp}_arms.csv')
        assert len(arms)==168 and len(arms.key.unique())==12
        assert arms.switched.sum()==(45 if exp=='E4' else 0)
        for (role,solver),g in arms.groupby(['role','engine']):
            counts.append(dict(package=exp,role=role,original_solver=solver,cases=g.key.nunique(),
                               arms=len(g),switches=int(g.switched.sum()),new_score_valid=g.new_score.count(),
                               mean_score_difference=g.delta.mean(),mean_old_truth=g.old_true_error.mean(),
                               mean_new_truth=g.new_true_error.mean()))
        pool=pd.read_csv(run/f'{exp}_pools.csv')
        for part,g in pool.groupby('part'):
            assert len(g)==12 and g[['original_reserve','sensitivity_reserve','allocation_tv']].notna().all().all()
            orig=int(g.original_reserve.ge(1-1e-12).sum())
            new=int(g.sensitivity_reserve.ge(1-1e-12).sum())
            pools.append(dict(package=exp,scope=part,cases=len(g),mean_tv=g.allocation_tv.mean(),
                              original_mean_reserve=g.original_reserve.mean(),new_mean_reserve=g.sensitivity_reserve.mean(),
                              mean_reserve_difference=g.reserve_change.mean(),original_fully_reserved=orig,
                              new_fully_reserved=new,full_reserve_rate_change=(new-orig)/len(g)))
        acct=pd.read_csv(run/f'{exp}_accounting.csv')
        table(out,f'B06-{exp}-accounting',acct)
        if exp=='E4':
            a=arms[arms.role=='anchor'].merge(geometry[geometry.package=='E1'][
                ['key','owner','rank_class','geometry','moved']],on=['key','owner'],validate='one_to_one')
            assert len(a)==56
            table(out,'B06-E4-anchor-rank-join',a)
            table(out,'B06-E4-anchor-rank-switches',a.groupby(['rank_class','engine','moved'],dropna=False)
                  .agg(cases=('key','nunique'),arms=('owner','size'),switches=('switched','sum')).reset_index())
    table(out,'B06-role-switches',counts)
    table(out,'B06-pool-comparison',pools)
    arms=pd.read_csv(run/'arms.csv')
    hash_arms=source_hash(run/'arms.csv',cache)
    assert hash_arms==manifest['files']['arms.csv']
    e6=(arms.groupby(['package','engine','role','moved'],dropna=False)
        .agg(cases=('key','nunique'),arms=('owner','size'),valid_score=('peer','count'),
             matched_loss=('loss_change','count'),mean_displacement=('distance','mean'),
             mean_start_loss_change=('loss_change','mean')).reset_index())
    assert (e6.loc[e6.moved==1,'arms']-e6.loc[e6.moved==1,'matched_loss']).sum()==50
    table(out,'B06-E6-projection',e6)

def screens(root,out,cache):
    run=root/'outputs/round2_revision/stage4_v1'
    req=run/'requirements'
    mf=json.loads((req/'manifest.json').read_text())
    for key,expected in mf['inputs'].items():
        assert source_hash(root/key,cache)==expected
    old=read(req/'selection.csv',cache,mf['outputs']['selection.csv'])
    frontier=read(req/'frontier.csv',cache,mf['outputs']['frontier.csv'])
    cost=read(run/'W3_multistart_team.csv',cache)
    cdf=read(run/'W4_cdf.csv',cache)
    ji=read(run/'W4_joint_intervals.csv',cache)
    jteam=read(run/'W4_team_joint.csv',cache)
    stage=json.loads((run/'manifest.json').read_text())
    assert source_hash(run/'W4_team_joint.csv',cache)==stage['outputs']['W4_team_joint.csv']
    units=defaultdict(list); options=defaultdict(dict)
    for row in cost:
        units[row['cohort'],row['target'],row['m']].append(row)
    def append(row,part,scope,a,m):
        axes=(row['cohort'],row['target'],row['method'],part,scope,a,m)
        group=units[row['cohort'],row['target'],row['m']]
        budget=sum(sum(float(t[f]) for f in FIELDS[part]) for t in group)/len(group)
        scale=int(row['m'])
        assert scale not in options[axes]
        options[axes][scale]=dict(m=scale,calls=budget,
                                  h=float(row['consistency']) if row['consistency'] else None,
                                  teams=int(row['eligible_teams']))
    for row in cdf:
        if row['part'] in SCOPES[:3] and row['scope'] in ('all_valid','both_release') and int(row['tv_percent']) in (10,20,50):
            append(row,row['part'],row['scope'],row['tv_percent'],'')
    for row in ji:
        append(row,'joint_acceptance','all_valid',row['anchor_tv_percent'],row['model_tv_percent'])
    assert len(options)==216 and all(set(scales)=={1,3,5} for scales in options.values())
    assert len(frontier)==648
    for prev in frontier:
        k=tuple(prev[key] for key in KEYS)
        d=options[k][int(prev['m'])]
        assert d['calls']==float(prev['calls']) and d['teams']==int(prev['team_n'])
        assert d['h']==(float(prev['h']) if prev['h'] else None)
    rebuilt=[]
    old_keys={(*tuple(r[k] for k in KEYS),int(r['limit_named_after_m']),float(r['minimum_empirical_consistency'])):r for r in old}
    for k,scales in sorted(options.items()):
        for reference,level in product((1,3,5),LEVELS):
            limit=scales[reference]['calls']
            admissible=[a for a in scales.values() if a['h'] is not None and a['h']>=level and a['calls']<=limit]
            best=min(admissible,key=lambda a:(a['calls'],a['m']),default=None)
            prev=old_keys[(*k,reference,level)]
            assert float(prev['illustrative_cost_limit'])==limit
            assert bool(best)==bool(prev['candidate_m'])
            if best is not None:
                assert (best['m'],best['calls'],best['h'],best['teams'])==(
                    int(prev['candidate_m']),float(prev['candidate_calls']),float(prev['observed_consistency']),int(prev['eligible_teams']))
            rebuilt.append(dict(zip(KEYS,k),minimum_consistency=level,cost_limit=limit,cost_reference_scale=reference,
                                feasible=int(best is not None),number_feasible_scales=len(admissible),
                                selected_m=best['m'] if best else None,selected_calls=best['calls'] if best else None,
                                selected_agreement=best['h'] if best else None,eligible_teams=best['teams'] if best else None))
    df=pd.DataFrame(rebuilt)
    assert len(df)==len(old_keys)==len(old)==3240 and df.feasible.sum()==641
    table(out,'B07-recomputed-screens',df)
    def by(fields):
        return df.groupby(fields,dropna=False).agg(screens=('feasible','size'),candidates=('feasible','sum'),
            no_candidate=('feasible',lambda x:len(x)-sum(x)),selected_m1=('selected_m',lambda x:x.eq(1).sum()),
            selected_m3=('selected_m',lambda x:x.eq(3).sum()),selected_m5=('selected_m',lambda x:x.eq(5).sum()),
            min_selected_calls=('selected_calls','min'),max_selected_calls=('selected_calls','max')).reset_index()
    for name,fields in [('by-criterion',['minimum_consistency']),('C17-by-criterion-scope',['minimum_consistency','part']),
                        ('by-tolerance-method',['minimum_consistency','part','scope','anchor_or_pool_tv_percent','model_tv_percent','method'])]:
        table(out,'B07-'+name,by(fields))
    joint=pd.DataFrame(jteam)
    joint=joint[(joint.anchor_tv_percent=='20')&(joint.model_tv_percent=='20')].copy()
    for col in ('joint_success','paired_valid'):
        joint[col]=pd.to_numeric(joint[col])
    joint['rate']=joint.joint_success/joint.paired_valid
    table(out,'B07-joint20-teams',joint)
    levels=joint.groupby(['cohort','target','m','method']).agg(
        n_teams=('rate','count'),n_pairs=('paired_valid','sum'),successes=('joint_success','sum'),
        team_mean=('rate','mean'),individual_team_max=('rate','max')).reset_index()
    levels['pooled_ratio_diagnostic']=levels.successes/levels.n_pairs
    levels=levels.merge(pd.DataFrame(ji).query("anchor_tv_percent=='20' and model_tv_percent=='20'")[
        ['cohort','target','m','method','eligible_teams','consistency','low','high']],on=['cohort','target','m','method'],validate='one_to_one')
    assert len(levels)==24 and np.allclose(levels.team_mean,levels.consistency.astype(float),rtol=0,atol=1e-15)
    assert levels.team_mean.max()<.10
    table(out,'B07-joint20-conditions',levels)
    return df,levels
