"""Analyze and independently reconcile saved C endpoints and traces; zero inference."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from archived_paths import local_path

import numpy as np
import pandas as pd

from r4_c_run import (BUDGET, E0, EXT, METHODS, PARTS, TAU, TOTAL, allocate, compare,
                      digest, js, read, require, role_truth, sign, slug, wire, zipped)

KEY = ['package','key']
META = KEY+['seed','dimension','rho','target','index','K','H','affine_rank','winner']
STAT_SEED = 20261211
N = 10000
TOLS = [.10,.20,.50]
DIFF = {'U-Pred−U':{'U-Pred':1,'U':-1}, 'E-Pred−E':{'E-Pred':1,'E':-1},
        'E−U':{'E':1,'U':-1}, 'E-Pred−U-Pred':{'E-Pred':1,'U-Pred':-1},
        'interaction':{'E-Pred':1,'E':-1,'U-Pred':-1,'U':1}}


def near(a,b,t=1e-12):
    return a is None and b is None or a is not None and b is not None and abs(a-b)<=t


def close_vec(a,b):
    if a is None or b is None:
        return a is None and b is None
    return np.allclose(a,b,rtol=0,atol=1e-12)


def tv(a,b):
    return np.abs(np.asarray(a)-np.asarray(b)).sum()/2


def signed_independent(x):
    return None if x is None else 1 if x>TAU else -1 if x < -TAU else 0


def losses_independent(p,e,t):
    if any(x is None for x in p):
        return dict.fromkeys(EXT)
    deviations = [x-t for x in p]
    return {'U':sum(map(abs,deviations))/len(deviations), 'E':sum(w*abs(r) for w,r in zip(e,deviations)),
            'U-Pred':abs(sum(deviations)/len(deviations)), 'E-Pred':abs(sum(w*r for w,r in zip(e,deviations)))}


def calculate(scores):
    if any(x is None for x in scores):
        return None
    got=[x if x>TAU else 0. for x in scores]
    z=sum(got)
    return [x/z for x in got]+[0.] if z>0 else got+[1.]


def lineage(spec):
    return {k:spec[k] for k in META if k in spec} | dict(K=len(spec['roster']),H=len(spec['panel']))


def replay_search(search, weights, target):
    events=search['events']
    valid=[e for e in events if e['counted']]
    require(len(valid)<=200 and len(valid)==search['panel_evaluations'] and
            sum(e['model_queries'] for e in valid)==search['model_queries'],'search trace cost mismatch')
    weight=np.array(weights)/sum(weights)
    for number,event in enumerate(valid,1):
        require(event['panel_index']==number and wire(event['X']).tolist()==event['wire_X'],
                'wire or panel order mismatch')
        if event['loss'] is not None:
            pred=np.asarray(event['predictions'])
            require(len(pred)==len(weights)==event['model_queries'] and
                    near(float(weight @ abs(pred-target)),event['loss']), 'signed search prediction loss mismatch')
    if search['loss'] is not None:
        best=min((e for e in valid if e['loss'] is not None),key=lambda e:e['loss'])
        require(best['X']==search['X'] and best['loss']==search['loss'],'wrong observed optimum')
    return len(valid), search['model_queries']


def static(row):
    from experiments.contribution.whole_task_roles.method import SearchDomain, check_branch
    s=row['spec']
    anchors64=np.asarray(s['anchors'])
    roster,panel,e,alpha,target=(s[k] for k in ('roster','panel','weights_e','alpha','target'))
    require(not set(roster)&set(panel) and len(e)==len(panel) and min(e)>=0 and near(sum(e),1.),
            'panel overlap or frozen weight invalid')
    delivery_counts=Counter()
    expected_winner=None
    if row['branches']:
        require([b['method'] for b in row['branches']]==['coefficient','custom'],'unexpected branch order')
        for b in row['branches']:
            domain=SearchDomain.from_anchors(anchors64,b['method'])
            start=np.asarray(s['preflight'][b['method']]['represented'])
            require(check_branch(b,domain,start,np.asarray(alpha),target,200)==b['invalid'],
                    'archived geometry/finite validation of delivery changed')
            n, calls=replay_search(b,alpha,target)
            delivery_counts['delivery_panels']+=n
            delivery_counts['delivery']+=calls
        candidates=[b for b in row['branches'] if b['loss'] is not None and not b['invalid']]
        if candidates:
            expected_winner=min(candidates,key=lambda b:b['loss'])
        require(row['winner']==(None if expected_winner is None else expected_winner['method']),
                'fixed winner or original selection mismatch')
    require(len(row['arms'])==2*len(roster) and
            {(r['role'],r['owner']) for r in row['arms']}==set((r,i) for r in PARTS for i in roster),
            'role/owner coverage mismatch')
    scoring_points=[]
    def audit_endpoint(x,p,stored):
        require(x is not None and len(x)==s['dimension'] and p is not None and len(p['external'])==len(panel)
                and len(p['internal'])==len(roster),'endpoint/panel shape mismatch')
        truth=role_truth(x,target)
        full=None if None in p['internal'] else sum(w*abs(z-target) for w,z in zip(alpha,p['internal']))
        actual_losses=dict(full=full,truth=truth,**losses_independent(p['external'],e,target))
        require(all(near(v,stored.get(m)) for m,v in actual_losses.items()),'endpoint score arithmetic mismatch')
        scoring_points.append(wire(x).tobytes())
    if row['endpoint_predictions'] is not None:
        audit_endpoint(row['endpoint'],row['endpoint_predictions'],row['original_losses'])
        if row['status']=='valid':
            require(row['endpoint']==expected_winner['X'], 'delivery endpoint differs from winner')
    for a in row['arms']:
        r=a['arm']
        owner=a['owner']
        if 'search' in r:
            models=[i for i in roster if a['role']=='A' or i!=owner]
            anchors=[i for i in roster if a['role']=='M' or i!=owner]
            require(r['panel_cap']==200 and r['model_ids']==models and r['anchor_ids']==anchors and
                    r['search']['method']==row['winner'], 'wrong intervention panel or fixed winner')
            kept=[i for i,value in enumerate(roster) if value in anchors]
            domain=SearchDomain.from_anchors(anchors64[kept],row['winner'])
            fail=check_branch(r['search'],domain,np.asarray(r['start']['represented']),
                              np.asarray(r['alpha']),target,200)
            require(fail==(None if r['status']=='searched' else r['reason']),
                    'archived geometry/finite validation of intervention changed')
            n,calls=replay_search(r['search'],r['alpha'],target)
            delivery_counts[a['role']+'_panels']+=n
            delivery_counts[a['role']]+=calls
        if a['predictions'] is None:
            require(all(v is None for v in a['scores'].values()), 'missing endpoint got assigned a score')
            continue
        require(a['endpoint']==r['search']['X'], 'arm endpoint differs from search')
        audit_endpoint(a['endpoint'],a['predictions'],a['losses'])
        b=row['original_losses']
        derived={m:None if b[m] is None or a['losses'][m] is None else a['losses'][m]-b[m]
                 for m in (*EXT,'truth')}
        left,right = row['endpoint_predictions']['internal'],a['predictions']['internal']
        residuals=[None if z is None or q is None else abs(q-target)-abs(z-target) for z,q in zip(left,right)]
        rest=[v for i,v in zip(roster,residuals) if i!=owner]
        derived['peer']=None if None in rest else sum(rest)/len(rest)
        derived['full']=None if None in residuals else sum(w*v for w,v in zip(alpha,residuals))
        require(all(near(v,a['scores'][m]) for m,v in derived.items()),'role score delta mismatch')
        require(all(signed_independent(a['scores'][m])==a['signs'][m] for m in METHODS),'numeric sign mismatch')
    for role,pools in row['pools'].items():
        block={x['owner']:x for x in row['arms'] if x['role']==role}
        for m, p in pools.items():
            expected = calculate([block[i]['scores'][m] for i in roster])
            require(close_vec(expected,p) and (p is None or near(sum(p),1.)),'reserve allocation mismatch')
    for m,(psi,cap) in row['achievement'].items():
        x=row['original_losses'][m]
        expected=None if x is None else float(np.exp(-x/.05))
        require(near(psi,expected) and near(cap,None if x is None else 500*expected,5e-10),'achievement mismatch')
    cost=row['cost']
    for cat in ('delivery','A','M'):
        require(delivery_counts[cat]==cost['actual'].get(cat,0),'node search calls vs event total mismatch')
    for cat, n in [('internal',len(roster)),('external',len(panel))]:
        logical=n*len(scoring_points)
        unique=n*len(set(scoring_points))
        require(logical==cost['logical_scoring'].get(cat,0) and unique==cost['actual'].get(cat,0) and
                logical-unique==cost['cache_hits'].get(cat,0),'scoring point counter mismatch')
    require(cost['truth_evaluations']==len(scoring_points),'truth point counter mismatch')
    require(all(c<=s['ceiling'][k] for k,c in cost['actual'].items()),'per-job budget exceeded')
    return delivery_counts


def to_flat(row):
    s=row['spec']
    meta=lineage(s)|dict(winner=row['winner'],status=row['status'],reason=row['reason'],
                         origin='new',endpoint=row['endpoint'])
    ach={m:row['original_losses'].get(m) if row['status']=='valid' else None for m in (*EXT,'full','truth')}
    arms=[]
    for a in row['arms']:
        arms.append({**meta,'role':a['role'],'owner':a['owner'],'role_status':a['arm']['status'],
                     'arm_reason':a['arm'].get('reason') or a.get('reference_status'),
                     'removed_endpoint':a['endpoint'],
                     'moved':a['arm'].get('start',{}).get('moved'),
                     'projection_kind':a['arm'].get('start',{}).get('projection_kind'),
                     **a['scores']})
    return meta|ach,arms, row['pools']


def archived_history(r3,r4,specs):
    fd=pd.read_csv(r4/'results/B01-B04/deliveries.csv',float_precision='round_trip').set_index(KEY).sort_index().sort_index()
    fa=pd.read_csv(r4/'results/B01-B04/role-arms.csv',float_precision='round_trip').set_index(KEY).sort_index().sort_index()
    predictions=pd.read_csv(r3/'results/I2-external-evaluator-supplement/endpoint-predictions.csv',
                          float_precision='round_trip').set_index(KEY).sort_index().sort_index()
    seen = {}
    for s in specs:
        k=s['package'],s['key']
        if k in seen:
            continue
        hist=zipped(local_path(s['history']))
        x=fd.loc[k]
        records=fa.loc[k]
        p=predictions.loc[k].set_index(['role','owner','agent_id']).sort_index()
        meta = lineage(s)|dict(index=0,winner=hist['engine'],status='valid',reason=None,
                              origin='archive',endpoint=hist['endpoint'])
        require(digest(local_path(s['history']))==x.delivery_sha256 and
                near(role_truth(hist['endpoint'],s['target']),x.truth),'archived delivered point mismatch')
        hx={r['owner']:r['roles'] for r in hist['roles']}
        arm_rows=[]
        pools={}
        for role, name in PARTS.items():
            g = records[records.role.eq(role)].set_index('owner')
            require(set(g.index)==set(s['roster']),'incomplete historic A/M panel on selected design')
            for who in s['roster']:
                a=hx[who][name]
                scores=g.loc[who,list(METHODS)].to_dict()
                row = p.loc[(role,who)].loc[s['panel']]
                lo=losses_independent(row.original.to_list(),s['weights_e'],s['target'])
                hi=losses_independent(row.removed.to_list(),s['weights_e'],s['target'])
                require(all(near(lo[m],x[m]) and near(hi[m]-lo[m],scores[m]) for m in EXT) and
                        near(role_truth(a['search']['X'],s['target'])-x.truth,scores['truth']) and
                        all(near(a['scores'][m+'_delta'],scores[m]) for m in ('peer','full')),
                        'historical signed endpoint reference does not reproduce')
                arm_rows.append({**meta,'role':role,'owner':who,'role_status':'valid','arm_reason':None,
                                 'removed_endpoint':a['search']['X'],'moved':a['start']['moved'],
                                 'projection_kind':a['start']['projection_kind'],**scores})
            pools[role]={m:calculate(g.loc[s['roster'],m].to_list()) for m in METHODS}
        seen[k]=(meta|{m:float(x[m]) for m in (*EXT,'full','truth')},arm_rows,pools)
    return seen


def collect(args):
    specs=read(args.raw/'frozen-starts.json')
    frozen=read(args.raw/'frozen-protocol.json')
    require(len(specs)==160 and digest(args.raw/'frozen-starts.json')==
            next(v for k,v in frozen['path_hashes'].items() if k.endswith('/frozen-starts.json')),
            'frozen key inventory changed')
    historic=archived_history(args.round3,args.round4,specs)
    deliveries,arms,pools,ledger=[],[],[],[]
    bootstrap_ids=sorted({s['seed'] for s in specs})
    require(len(bootstrap_ids)==10 and len(historic)==40,'author sample mismatch')
    for phase in ('primary','replay'):
        jobs=specs if phase=='primary' else [x for x in specs if x['replay']]
        require({p.name for p in (args.raw/phase).glob('*.json.gz')}==
                {slug(s)+'.json.gz' for s in jobs},'saved execution files differ from design')
        for s in jobs:
            row=zipped(args.raw/phase/(slug(s)+'.json.gz'))
            require(row['spec']==s,'frozen spec differs from saved case')
            counters=static(row)
            cost=row['cost']
            fields={cat:cost['actual'].get(cat,0) for cat in ['delivery','A','M','internal','external']}
            ledger.append(dict(phase=phase, **lineage(s),status=row['status'],reason=row['reason'],
                               elapsed=row['elapsed'], **fields,
                               **{k:counters[k] for k in ('delivery_panels','A_panels','M_panels')},
                               **{f'{g}_{f}':cost[f].get(g,0) for g in ('internal','external')
                                  for f in ('logical_scoring','cache_hits')},
                               truth_evaluations=cost['truth_evaluations'],total_model_points=sum(fields.values())))
            if phase=='replay':
                first=zipped(args.raw/'primary'/(slug(s)+'.json.gz'))
                original=next(x for x in read(args.raw/'replay-verification.json') if x['id']==s['id'])
                require(compare(first,row)==original['discrepancies'],'replay register discrepancy')
                continue
            if s['index']==1:
                a,b,c=historic[(s['package'],s['key'])]
                deliveries.append(a); arms.extend(b); pools.append((a,c))
            a,b,c=to_flat(row)
            deliveries.append(a); arms.extend(b); pools.append((a,c))
    cost=pd.DataFrame(ledger)
    require(cost.query("phase=='primary'").total_model_points.sum()<=1236960 and
            cost.query("phase=='replay'").total_model_points.sum()<=61804 and
            cost.total_model_points.sum()==read(args.raw/'execution-receipt.json')['model_points']<=TOTAL,
            'total cost and replay allocation mismatch')
    require(len(list((args.raw/'attempts').glob('*.json')))==168,'unapproved repeated starts')
    require(len(deliveries)==200 and len(arms)==1600,'incorrect job/arm accounting')
    return pd.DataFrame(deliveries),pd.DataFrame(arms),pools,cost


def arrangements(pools):
    pool_rows,dual,pool_map=[],[],{}
    for meta, group in pools:
        code=(meta['package'],meta['key'],meta['index'])
        pool_map[code]=(meta,group)
        for role, members in group.items():
            for method, q in members.items():
                t=members['truth']
                pool_rows.append({**{k:meta[k] for k in META},'role':role,'method':method,
                                  'complete':q is not None,'reserve':None if q is None else q[-1],
                                  'truth_tv':None if q is None or t is None else tv(q,t),
                                  'positive_share':None if q is None else 1-q[-1]})
        for method in METHODS:
            a,m=(group[r][method] for r in PARTS)
            x,y=(group[r]['truth'] for r in PARTS)
            ok=a is not None and m is not None
            comparable=ok and x is not None and y is not None
            dual.append({**{k:meta[k] for k in META},'method':method,
                         'complete':ok,'truth_labelled_tv':(tv(a,x)+tv(m,y))/2 if comparable else None,
                         'truth_combined_tv':tv((np.array(a)+m)/2,(np.array(x)+y)/2) if comparable else None,
                         'both_reserved':a[-1]==1 and m[-1]==1 if ok else None})
    pairs=[]
    without_start={}
    for p,k,index in pool_map:
        without_start.setdefault((p,k),[]).append(index)
    require(all(len(x)==5 for x in without_start.values()),'missing start in pairing register')
    for (p,k),indices in without_start.items():
        for l,r in combinations(sorted(indices),2):
            meta,x=pool_map[p,k,l]
            y=pool_map[p,k,r][1]
            for method in METHODS:
                a,b=x['A'][method],y['A'][method]
                m,n=x['M'][method],y['M'][method]
                av=a is not None and b is not None
                mv=m is not None and n is not None
                aok=av and max(a[-1],b[-1])<1-1e-12
                mok=mv and max(m[-1],n[-1])<1-1e-12
                pairs.append({**{k:meta[k] for k in META if k not in ('index','winner')},'left':l,'right':r,
                    'method':method,'A_available':av,'M_available':mv,'joint_available':av and mv,
                    'A_tv':tv(a,b) if av else None,'M_tv':tv(m,n) if mv else None,
                    'A_both_distributed':aok if av else None,'M_both_distributed':mok if mv else None,
                    'four_held':a[-1]==b[-1]==m[-1]==n[-1]==1 if av and mv else None,
                    'four_distributed':aok and mok if av and mv else None})
    require(len(pairs)==400*len(METHODS),'pair construction differs from design')
    return map(pd.DataFrame,(pool_rows,dual,pairs))

def selection_mask(wide, methods):
    return wide[list(methods)].notna().all(axis=1)


def groups(frame):
    yield 'all','all',frame
    for d,g in frame.groupby('dimension'):
        yield 'dimension',str(d),g
    for (d,r,t),g in frame.groupby(['dimension','rho','target']):
        yield 'condition',f'D{d}/rho{r:g}/T{t:g}',g
    for d,g in frame[frame.origin.eq('new')].groupby('dimension') if 'origin' in frame else []:
        yield 'new_only_dimension',str(d),g


class MatchedStats:
    def __init__(self,seed_info):
        self.seeds = list(seed_info.sort_values(['rho','seed']).seed)
        rng = np.random.default_rng(STAT_SEED)
        weights = [rng.multinomial(len(g),np.full(len(g),1/len(g)),size=N)
                   for _,g in seed_info.groupby('rho')]
        self.draw = np.concatenate(weights,axis=1)
        self.output=[]
        self.differences=[]
        self.per_seed=[]
        self.leave_one=[]
        self.seed_contrasts=[]
        self.leave_contrasts=[]

    def measure(self, series, seeds, nstat='mean', labels=None):
        x = np.asarray(series,dtype=float)
        ix = pd.Index(self.seeds).get_indexer(seeds)
        require((ix>=0).all(),'no seed index for archived observation')
        use = np.isfinite(x) & np.isfinite(seeds)
        selected = x[use]; seed_ix=ix[use]
        n=np.bincount(seed_ix,minlength=len(self.seeds))
        cnt=self.draw@n
        if nstat in ('mean','rmse'):
            z=np.bincount(seed_ix,weights=selected if nstat=='mean' else selected**2,minlength=len(self.seeds))
            div=lambda a,b: np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)
            ni=n.sum()
            points=div(np.asarray(z.sum()),ni)
            samples=div(self.draw@z,cnt)
            each=div(z,n)
            leave=div(z.sum()-z,ni-n)
            if nstat=='rmse':
                points,samples,each,leave=(np.sqrt(y) for y in (points,samples,each,leave))
        else:
            q=float(nstat)
            points=np.quantile(selected,q) if len(selected) else np.nan
            each=np.array([np.quantile(selected[seed_ix==i],q) if n[i] else np.nan for i in range(len(n))])
            leave=np.array([np.quantile(selected[seed_ix!=i],q) if n.sum()>n[i] else np.nan for i in range(len(n))])
            if len(selected):
                ordered=np.argsort(selected)
                z=selected[ordered]
                cumul=np.cumsum(self.draw[:,seed_ix[ordered]],axis=1)
                y=np.maximum(cnt-1,0)*q
                lo_i=np.sum(cumul<=np.floor(y)[:,None],axis=1).clip(0,len(z)-1)
                hi_i=np.sum(cumul<=np.ceil(y)[:,None],axis=1).clip(0,len(z)-1)
                samples=np.where(cnt>0,z[lo_i]+(y%1)*(z[hi_i]-z[lo_i]),np.nan)
            else:
                samples=np.full(N,np.nan)
        return float(points),samples,n,each,leave

    def one(self,frames,metrics,details,common,unit_case=False):
        fields=('mae','truth_labelled_tv','joint_agreement20','psi_mae','psi_over','cap_p95')
        for metric,get in metrics.items():
            results={}
            for m,g in frames.items():
                value,kind=get(g)
                info=g[['seed']+KEY].copy()
                info['statistic']=value
                if unit_case:
                    info=info.groupby(['seed']+KEY,as_index=False).statistic.mean()
                    # Keep the case averages visible while giving each seed equal weight.
                    info=info.groupby('seed',as_index=False).statistic.mean()
                raw=self.measure(info.statistic,info.seed,kind)
                results[m]=raw
                center,draw,counts,each,omit=raw
                valid=int(np.isfinite(value).sum())
                low,high=interval(draw)
                self.output.append({**details,'metric':metric,'method':m,'result':center,'lo':low,'hi':high,
                                    'valid_rows':valid,'eligible_rows':len(g),'seeds':int(sum(counts>0)),
                                    'bootstrap_value_n':int(np.isfinite(draw).sum())})
                if metric in fields and details['scope'] in ('all','dimension'):
                    for seed,num,v,l in zip(self.seeds,counts,each,omit):
                        self.per_seed.append({**details,'metric':metric,'method':m,'seed':seed,'n':int(num),'estimate':v})
                        self.leave_one.append({**details,'metric':metric,'method':m,'omitted_seed':seed,'estimate':l})
            if not common:
                continue
            for label, combination in DIFF.items():
                if not set(combination)<=set(results):
                    continue
                center=sum(v*results[m][0] for m,v in combination.items())
                samples=sum(v*results[m][1] for m,v in combination.items())
                low,high=interval(samples)
                if metric in fields and details['scope'] in ('all','dimension'):
                    seed_delta=sum(v*results[m][3] for m,v in combination.items())
                    omitted_delta=sum(v*results[m][4] for m,v in combination.items())
                    for seed,x,y in zip(self.seeds,seed_delta,omitted_delta):
                        self.seed_contrasts.append({**details,'metric':metric,'contrast':label,'seed':seed,'difference':x})
                        self.leave_contrasts.append({**details,'metric':metric,'contrast':label,'omitted_seed':seed,'difference':y})
                self.differences.append({**details,'metric':metric,'contrast':label,'difference':center,
                                         'lo':low,'hi':high,'eligible_rows':len(next(iter(frames.values()))),
                                         'bootstrap_value_n':int(np.isfinite(samples).sum()),
                                         'matching_denominator':'common_rows' if metric not in CONDITIONAL
                                         else 'conditional_denominator_may_differ_by_method'})


def interval(samples):
    x=np.asarray(samples)[np.isfinite(samples)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]


def mean_fn(get):
    return lambda g: (np.asarray(get(g),dtype=float),'mean')


def truth_sign(v):
    return np.select([v>TAU,v< -TAU],[1,-1],default=0)


def role_metrics():
    return {
        'mean_score':mean_fn(lambda t:t.estimate),
        'bias':mean_fn(lambda t:t.estimate-t.truth),
        'mae':mean_fn(lambda t:abs(t.estimate-t.truth)),
        'rmse':lambda t:(t.estimate-t.truth,'rmse'),
        'sign_agreement':mean_fn(lambda t:t.z==t.y),
        'positive':mean_fn(lambda t:t.z==1),
        'zero':mean_fn(lambda t:t.z==0),
        'negative':mean_fn(lambda t:t.z==-1),
        'false_positive':mean_fn(lambda t:np.where(t.y==-1,t.z==1,np.nan)),
        'false_negative_any':mean_fn(lambda t:np.where(t.y==1,t.z!=1,np.nan)),
        'truth_positive_retained':mean_fn(lambda t:np.where(t.y==1,t.z==1,np.nan)),
        'truth_positive_classed_negative':mean_fn(lambda t:np.where(t.y==1,t.z==-1,np.nan)),
        'truth_positive_classed_zero':mean_fn(lambda t:np.where(t.y==1,t.z==0,np.nan)),
    }


def arm_stats(arms,stats):
    confusion=[]
    for r,group in arms.groupby('role'):
        for level,scope,g in groups(group):
            for pop, methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS)]:
                usable=g[selection_mask(g,methods)]
                frames={m:usable.assign(estimate=usable[m],z=truth_sign(usable[m]),y=truth_sign(usable.truth))
                        for m in methods}
                meta=dict(scope=level,group=scope,part=r,analysis='role',population=pop)
                stats.one(frames,role_metrics(),meta,pop=='external_common')
                for m,data in frames.items():
                    for y in (-1,0,1):
                        for z in (-1,0,1):
                            confusion.append({**meta,'method':m,'truth_sign':y,'estimated_sign':z,
                                              'n':int(((data.y==y)&(data.z==z)).sum())})
    return confusion


def setup_long(g,use,methods,identity):
    pivot=g.pivot(index=identity,columns='method',values=use)
    complete=selection_mask(pivot,methods).rename('include').reset_index()
    picked=g.merge(complete,on=identity,validate='many_to_one').query('include')
    return {m:picked[picked.method.eq(m)].sort_values(identity) for m in methods}


def allocation_stats(pools,dual,stats):
    identity=KEY+['index']
    for r,b in pools.groupby('role'):
        for level,scope,g in groups(b):
            for pop, methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS)]:
                frames=setup_long(g,'truth_tv',methods,identity)
                metrics={m:mean_fn(lambda h,m=m:h[m]) for m in ('truth_tv','reserve','positive_share')}
                metrics['full_reserve']=mean_fn(lambda h:h.reserve>=1-1e-12)
                stats.one(frames,metrics,dict(scope=level,group=scope,part=r,analysis='accuracy',population=pop),
                          pop=='external_common')
    for level,scope,g in groups(dual):
        for pop, methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS)]:
            frames=setup_long(g,'truth_labelled_tv',methods,identity)
            metrics={m:mean_fn(lambda h,m=m:h[m]) for m in ('truth_labelled_tv','truth_combined_tv','both_reserved')}
            stats.one(frames,metrics,dict(scope=level,group=scope,part='dual',analysis='accuracy',population=pop),
                      pop=='external_common')


def pair_metrics(part):
    if part!='dual':
        return {part+'_tv':mean_fn(lambda h:h[part+'_tv'])} | {
            f'{n}{int(100*t)}':mean_fn(lambda h,t=t,f=f:h.apply(
                lambda row:(row[part+'_tv']<=t) if f is None or row[f] else np.nan,axis=1))
            for t in TOLS for n,f in [('agreement',None),('active_agreement',part+'_both_distributed')]
        } | {'both_distributed':mean_fn(lambda h:h[part+'_both_distributed'])}
    return {'A_tv':mean_fn(lambda h:h.A_tv),'M_tv':mean_fn(lambda h:h.M_tv),
            'labelled_tv':mean_fn(lambda h:(h.A_tv+h.M_tv)/2),
            'four_held':mean_fn(lambda h:h.four_held),
            'four_distributed':mean_fn(lambda h:h.four_distributed)} | {
            f'{n}{int(100*t)}':mean_fn(lambda h,t=t,f=f:np.where(
                np.ones(len(h),bool) if f is None else (h.four_distributed if f=='full' else ~h.four_held.astype(bool)),
                np.maximum(h.A_tv,h.M_tv)<=t,np.nan))
            for t in TOLS for n,f in [('joint_agreement',None),('joint_excluding_four_held','exclude'),
                                      ('joint_all_distributed','full')]
    }


CONDITIONAL={f'{k}{int(100*t)}' for k in ('active_agreement','joint_excluding_four_held','joint_all_distributed')
             for t in TOLS}


def reliability(pairs,stats):
    identity=KEY+['left','right']
    states=[]
    for level,scope,g in groups(pairs):
        for part in ('A','M','dual'):
            choose=part+'_tv' if part in ('A','M') else 'all_tv'
            g=g.assign(all_tv=g.A_tv+g.M_tv)
            for pop,methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS),('truth_own',('truth',))]:
                frames=setup_long(g,choose,methods,identity)
                meta=dict(scope=level,group=scope,part=part,analysis='reliability',population=pop)
                stats.one(frames,pair_metrics(part),meta,pop=='external_common',unit_case=True)
                if part=='dual' and pop=='external_common':
                    truth=frames['truth'].set_index(identity)
                    for m in EXT:
                        block=frames[m].set_index(identity)
                        for t in TOLS:
                            t_ok=np.maximum(truth.A_tv,truth.M_tv)<=t
                            m_ok=np.maximum(block.A_tv,block.M_tv)<=t
                            for a,b in [(True,False),(False,False),(False,True),(True,True)]:
                                keep=(t_ok==a)&(m_ok==b)
                                states.append(dict(**meta,method=m,tolerance=t,truth_agrees=a,
                                                   evaluator_agrees=b,n=int(keep.sum()),
                                                   n_four_held_evaluator=int((keep&block.four_held.astype(bool)).sum()),
                                                   n_four_held_truth=int((keep&truth.four_held.astype(bool)).sum()),
                                                   common_pairs=len(truth)))
    return states


def ach_metrics():
    return {
        'estimated_error':mean_fn(lambda t:t.estimate),'error_bias':mean_fn(lambda t:t.err),
        'error_mae':mean_fn(lambda t:abs(t.err)),'error_rmse':lambda t:(t.err,'rmse'),
        'psi_mean':mean_fn(lambda t:t.psi),'psi_bias':mean_fn(lambda t:t.delta),
        'psi_mae':mean_fn(lambda t:abs(t.delta)),'psi_rmse':lambda t:(t.delta,'rmse'),
        'psi_over':mean_fn(lambda t:t.delta>1e-12),'psi_under':mean_fn(lambda t:t.delta< -1e-12),
        'over_magnitude_when_over':mean_fn(lambda t:np.where(t.delta>1e-12,t.delta,np.nan)),
        'under_magnitude_when_under':mean_fn(lambda t:np.where(t.delta< -1e-12,-t.delta,np.nan)),
        'cap_mean':mean_fn(lambda t:BUDGET*t.psi),'cap_bias':mean_fn(lambda t:BUDGET*t.delta),
        'cap_p05':lambda t:(BUDGET*t.delta,.05),'cap_p50':lambda t:(BUDGET*t.delta,.5),
        'cap_p95':lambda t:(BUDGET*t.delta,.95),
    } | {f'risk_lambda_{str(l).replace(".","_")}':mean_fn(
        lambda t,l=l:l*np.maximum(t.delta,0)+np.maximum(-t.delta,0)) for l in (1,1.5,2,3,5)}


def achievement(deliveries,stats):
    raw,extreme=[],[]
    for level,scope,g in groups(deliveries):
        for pop,methods in [('external_common',(*EXT,'truth')),('plus_full',(*EXT,'full','truth'))]:
            data=g[selection_mask(g,methods)].copy()
            t=np.exp(-data.truth/E0)
            frames={m:data.assign(estimate=data[m],err=data[m]-data.truth,psi=np.exp(-data[m]/E0),
                                   delta=np.exp(-data[m]/E0)-t) for m in methods}
            meta=dict(scope=level,group=scope,part='delivery',analysis='achievement',population=pop)
            stats.one(frames,ach_metrics(),meta,pop=='external_common')
            if level=='all' and pop=='plus_full':
                for m,fr in frames.items():
                    report=fr[META+['origin','estimate','truth','err','psi','delta']].assign(
                        method=m,truth_psi=t,numerical_cap=BUDGET*fr.psi,cap_delta=BUDGET*fr.delta)
                    raw.extend(report.to_dict(orient='records'))
            if level in ('all','dimension') and pop=='plus_full':
                for m,fr in frames.items():
                    report=fr[META+['origin','estimate','truth','err','psi','delta']]
                    for label,h in [('largest_negative',report.nsmallest(1,'delta')),
                                     ('largest_positive',report.nlargest(1,'delta'))]:
                        extreme.extend({**meta,**q,'method':m,'extreme':label,'cap_delta':BUDGET*q['delta']}
                                       for q in h.to_dict(orient='records'))
    return raw,extreme


def coverage(delivery,arms,pool,dual,pair):
    results=[]
    for level,scope,frame in groups(delivery):
        k=frame[KEY+['index']]
        results.append(dict(scope=level,group=scope,layer='delivery',part='delivery',denominator='planned',
                            n=len(frame),valid=int(frame.status.eq('valid').sum())))
        results.append(dict(scope=level,group=scope,layer='achievement',part='delivery',denominator='external_common',
                            n=len(frame),valid=int(selection_mask(frame,(*EXT,'truth')).sum())))
        a=arms.merge(k,on=KEY+['index'],validate='many_to_one')
        longpool=pool.merge(k,on=KEY+['index'],validate='many_to_one')
        longdual=dual.merge(k,on=KEY+['index'],validate='many_to_one')
        for r,x in a.groupby('role'):
            for pop, methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS)]:
                results.append(dict(scope=level,group=scope,layer='arm',part=r,denominator=pop,
                                    n=len(x),valid=int(selection_mask(x,methods).sum())))
                vv=setup_long(longpool[longpool.role.eq(r)],'truth_tv',methods,KEY+['index'])
                results.append(dict(scope=level,group=scope,layer='pool',part=r,denominator=pop,
                                    n=len(frame),valid=len(vv['truth'])))
        for pop,methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS)]:
            v=setup_long(longdual,'truth_labelled_tv',methods,KEY+['index'])
            results.append(dict(scope=level,group=scope,layer='pool',part='dual',denominator=pop,
                                n=len(frame),valid=len(v['truth'])))
        if level.startswith('new_only'):
            continue
        pp=pair.merge(k[KEY].drop_duplicates(),on=KEY,validate='many_to_one')
        for pop,methods in [('external_common',(*EXT,'truth')),('seven_common',METHODS),('truth_own',('truth',))]:
            pp=pp.assign(joint_tv=pp.A_tv+pp.M_tv)
            for r,c in [('A','A_tv'),('M','M_tv'),('dual','joint_tv')]:
                v=setup_long(pp,c,methods,KEY+['left','right'])
                results.append(dict(scope=level,group=scope,layer='pairs',part=r,denominator=pop,
                                    n=len(pp)//len(METHODS),valid=len(v['truth'])))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','round3','round4','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists(),'Refusing to overwrite study tables')
    deliveries,arms,pools,cost=collect(args)
    print('Static reconciliation passed.', len(deliveries),len(arms),cost.total_model_points.sum(),flush=True)
    pool,dual,pairs=arrangements(pools)
    st=MatchedStats(deliveries[['seed','rho']].drop_duplicates())
    confusion=arm_stats(arms,st)
    allocation_stats(pool,dual,st)
    diags=reliability(pairs,st)
    ach,extreme=achievement(deliveries,st)
    cov=coverage(deliveries,arms,pool,dual,pairs)
    arm_cls=arms.assign(**{f'sign_{m}':np.where(arms[m].notna(),truth_sign(arms[m]),np.nan) for m in METHODS})
    tables={'deliveries':deliveries,'role-arms':arm_cls,'pool-accuracy-reserve':pool,'dual-accuracy':dual,
            'cross-start-pairs':pairs,'execution-costs':cost,'confusion':confusion,'coverage':cov,
            'truth-pred-reliability-diagnostic':diags,'achievement-deliveries':ach,
            'achievement-extremes':extreme,'metrics':st.output,'paired-and-interaction':st.differences,
            'by-seed':st.per_seed,'leave-one-seed-out':st.leave_one,
            'paired-by-seed':st.seed_contrasts,'paired-leave-one-seed-out':st.leave_contrasts}
    args.output.mkdir(parents=True)
    for name,v in tables.items():
        pd.DataFrame(v).to_csv(args.output/(name+'.csv'),index=False)
    js(args.output/'static-verification.json',dict(cases=200,original_reused=40,new_attempted=160,
        arms_including_old=1600,replay_independently_executed=8,
        replay_discrepancies=read(args.raw/'execution-receipt.json')['replay_discrepancy_runs'],
        checks=['manifest_and_cases','all_trace_arithmetic','geometry_validation_flags_and_identity',
                'fit_weights_and_panels','roles_and_signed_scores','pools_and_reserve',
                'same_start_and_truth','replay_logs','model_point_budget','coverage'],
        model_points=int(cost.total_model_points.sum()),
        program_sha256=digest(Path(__file__)),offline_analysis_new_model_points=0))
    print('Statistical tables complete.',len(st.output),len(st.differences),flush=True)


if __name__=='__main__':
    main()
