"""Offline matched-study reproduction and three descriptive allocation baselines."""
import sys, os, platform, json, hashlib, argparse
from pathlib import Path
from itertools import combinations
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round4_evaluation'))
from r4_c_analysis import MatchedStats, interval, role_truth, METHODS, TAU, E0, tv, allocate, sign

KEY=['package','key','index']
REF='U-Pred'
TV='truth_labelled_tv'
JOINT='joint_agreement20'
MAE='psi_mae'
BIAS='psi_bias'
CHECKS=[('E-Pred',TV),('E-Pred',JOINT),('truth',JOINT),('E-Pred',MAE),
        (REF,TV),(REF,JOINT),(REF,MAE),(REF,BIAS)]
TOL=1e-12

def check(condition,msg):
    if not condition:
        raise ValueError(msg)

def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=TOL)

def export(out,name,rows):
    pd.DataFrame(rows).to_csv(out/(name+'.tsv'),sep='\t',index=False)

def valid(x):
    check(np.isfinite(x).all() and min(x)>=0,'Invalid allocation')
    close(sum(x),1)
    return list(x)

def baselines(x):
    x=np.asarray(x,float)
    check(len(x)>0 and np.isfinite(x).all(),'Incomplete pool')
    k=len(x)
    return {'Uniform-all':[1/k]*k+[0],'Uniform-positive':allocate((x>TAU).astype(float)),
            'All-reserve':[0]*k+[1],REF:allocate(x)}

def baseline(arms,pools,out):
    rows=[]
    for k,g in arms.groupby(KEY+['role']):
        g=g.sort_values('owner')
        check(g.owner.is_unique and len(g)==g.K.iloc[0] and g.role_status.isin(['searched','valid']).all()
              and g.status.eq('valid').all() and np.isfinite(g.truth).all(),'Incomplete frozen sample')
        ref=valid(allocate(g.truth.tolist()))
        vectors=baselines(g[REF])
        for method,v in vectors.items():
            rows.append(dict(zip(KEY+['role'],k),dimension=g.dimension.iloc[0],seed=g.seed.iloc[0],
                method=method,owners=json.dumps(g.owner.tolist()),shares=json.dumps(valid(v)),
                reference=json.dumps(ref),TV=tv(v,ref)))
        close(rows[-1]['TV'],pools.loc[k+(REF,),'truth_tv'])
    d=pd.DataFrame(rows)
    check(len(d)==1600 and d.groupby(KEY+['method']).size().eq(2).all(),'Common pools')
    export(out,'baseline-per-delivery',d)
    summaries=[]
    for dim,g in [('all',d),*d.groupby('dimension')]:
        wide=g.pivot(index=KEY+['role'],columns='method',values='TV')
        check(wide.notna().all().all(),'Missing comparison')
        for method in vectors:
            a,m=[wide.xs(role,level='role')[method] for role in 'AM']
            summaries.append(dict(D=dim,method=method,N=len(a),anchor=a.mean(),model=m.mean(),
                         mean=((a+m)/2).mean(),delta_pp=100*(wide[method]-wide[REF]).mean()))
    export(out,'baseline-summary',summaries[:4])
    export(out,'baseline-by-dimension',summaries[4:])

def summaries(metrics,out):
    role,ach=[],[]
    for d in ('all','2','10'):
        g=metrics[(metrics.scope==('all' if d=='all' else 'dimension')) & (metrics.group==d)]
        for method in METHODS:
            def get(part,name,pop='seven_common'):
                v=g[(g.part==part)&(g.metric==name)&(g.method==method)&(g.population==pop)]
                return v.result.item()
            n=200 if d=='all' else 100
            item=dict(D=d,method=method,N=n,pairs=n*2,arms_per_role={'all':800,'2':300,'10':500}[d],
                      joint=get('dual',JOINT),status='SAVED')
            for part in 'AM':
                for metric in ('truth_tv','mae','sign_agreement','full_reserve',part+'_tv'):
                    item[part+'_'+metric]=('NOT APPLICABLE' if method=='truth' and metric in
                         ('truth_tv','mae','sign_agreement') else get(part,metric))
            item['mean_tv']=get('dual',TV) if method!='truth' else 'NOT APPLICABLE'
            role.append(item)
            active=method not in ('truth','peer')
            item=dict(D=d,method=method,N=n if method!='peer' else 'NOT APPLICABLE',
                      status='SAVED' if active else 'NOT APPLICABLE')
            for metric in (BIAS,MAE,'psi_rmse','psi_over','psi_under','cap_p05','cap_p95'):
                item[metric]=get('delivery',metric,'plus_full') if active else 'NOT APPLICABLE'
            ach.append(item)
    export(out,'evaluator-comparison',role)
    export(out,'achievement-comparison',ach)

def evaluate(point,s):
    target=s['target']
    p=np.asarray(point['external'])
    w=np.asarray(s['weights_e'])
    check(len(p)==len(s['panel'])==len(w) and min(w)>=0 and len(point['internal_abs'])==len(s['roster']),'panel')
    close(w.sum(),1)
    truth=role_truth(point['x'],target)
    close(truth,point['truth'])
    delta=p-target
    return {'U':np.mean(abs(delta)),'E':w@abs(delta),'U-Pred':abs(np.mean(delta)),
            'E-Pred':abs(w@delta),'truth':truth,'full':np.dot(s['alpha'],point['internal_abs'])}

def replay(records,arms,pools,out):
    byarm=arms.set_index(KEY+['role','owner']).sort_index()
    groups={}
    results=[]
    seen=set()
    for s in records:
        k=tuple(s[f] for f in KEY)
        roster=s['roster']
        check(k not in seen and not set(roster)&set(s['panel']) and len(set(s['panel']))==len(s['panel']),'identity')
        seen.add(k)
        base=evaluate(s['base'],s)
        alloc={}
        for role in 'AM':
            scores=[]
            members=[a for a in s['arms'] if a['role']==role]
            check([a['owner'] for a in members]==roster,'owner order')
            for a in members:
                orig=byarm.loc[k+(role,a['owner'])]
                check(orig.winner==s['winner'] and orig.seed==s['seed'] and orig.target==s['target']
                      and orig.dimension==s['dimension'] and orig.rho==s['rho'],'delivery identity')
                close(json.loads(orig.endpoint),s['base']['x'])
                close(json.loads(orig.removed_endpoint),a['x'])
                diff={m:z-base[m] for m,z in evaluate(a,s).items()}
                peer=[i for i,o in enumerate(roster) if o!=a['owner']]
                diff['peer']=np.mean((np.array(a['internal_abs'])-s['base']['internal_abs'])[peer])
                close([diff[m] for m in METHODS],orig[list(METHODS)].to_numpy(float))
                check(all(sign(diff[m])==orig['sign_'+m] for m in METHODS),'sign mismatch')
                scores.append(diff)
            for m in METHODS:
                alloc[role,m]=valid(allocate([v[m] for v in scores]))
                close(alloc[role,m][-1],pools.loc[k+(role,m),'reserve'])
        group=groups.setdefault(k[:2],[])
        if group:
            check(all(group[0][0][f]==s[f] for f in ('panel','weights_e','roster','target')),'panel drift')
        group.append((s,alloc))
        for m in METHODS:
            row=dict(zip(KEY,k),method=m,seed=s['seed'],rho=s['rho'])
            row[TV]=np.mean([tv(alloc[r,m],alloc[r,'truth']) for r in 'AM'])
            if m in base:
                row[BIAS]=np.exp(-base[m]/E0)-np.exp(-base['truth']/E0)
                row[MAE]=abs(row[BIAS])
            results.append(row)
    pairs=[]
    for case,group in groups.items():
        check(sorted(s['index'] for s,_ in group)==list(range(5)),'starts')
        for (s,x),(other,y) in combinations(group,2):
            for m in METHODS:
                a,b=[tv(x[r,m],y[r,m]) for r in 'AM']
                pairs.append(dict(package=case[0],key=case[1],left=s['index'],right=other['index'],
                                  method=m,A=a,M=b,joint_agreement20=float(max(a,b)<=.2)))
    check(len(groups)==40 and len(pairs)==2800,'pair count')
    export(out,'replayed-deliveries',results)
    export(out,'replayed-pairs',pairs)
    return pd.DataFrame(results),pd.DataFrame(pairs)

def execute(data,out,level):
    def read(name):
        return pd.read_csv(data/(name+'.csv'),float_precision='round_trip',dtype={'group':str})
    metrics=read('metrics')
    arms=read('role-arms')
    pools=read('pool-accuracy-reserve').set_index(KEY+['role','method']).sort_index()
    check(len(arms)==1600 and arms.seed.nunique()==10 and set(arms.target)=={0,.5}
          and arms.groupby(['role','dimension']).size().to_dict()=={(r,d):n for r in 'AM' for d,n in [(2,300),(10,500)]},'arm counts')
    if level=='baseline':
        return baseline(arms,pools,out)
    act=read('achievement-deliveries')
    dual=read('dual-accuracy')
    cross=read('cross-start-pairs')
    summaries(metrics,out)
    checks=[]
    def record(stage,metric,method,ref,actual):
        checks.append(dict(level=stage,metric=metric,method=method,expected=ref,actual=actual,
                      delta=actual-ref,expected_2dp=round(100*ref,2),actual_2dp=round(100*actual,2),
                      status='PASS' if abs(actual-ref)<=TOL else 'FAIL'))
    def core(stage,frame,pair):
        for m,name in CHECKS:
            pop='plus_full' if name in (MAE,BIAS) else 'seven_common'
            v=metrics.query("scope=='all' and method==@m and metric==@name and population==@pop")
            val=(pair if name==JOINT else frame).query('method==@m')[name]
            check(val.count()==(400 if name==JOINT else 200),'denominator')
            record(stage,name,m,v.result.item(),val.mean())
    dual=dual.merge(act[KEY+['method','delta']],on=KEY+['method'],how='left',validate='1:1')
    dual[MAE]=dual.delta.abs()
    dual[BIAS]=dual.delta
    check(cross.joint_available.all(),'pair missing')
    cross[JOINT]=(np.maximum(cross.A_tv,cross.M_tv)<=.2).astype(float)
    core('L1',dual,cross)
    if level=='replay':
        frame,pairs=replay(json.loads((data/'endpoints.json').read_text()),arms,pools,out)
        for left,right,keys,columns in [
            (frame,dual,KEY+['method'],[TV,BIAS]),
            (pairs,cross,['package','key','left','right','method'],['A','M',JOINT])]:
            if 'left' in keys:
                left=left.copy()
                left[['left','right']]=np.sort(left[['left','right']],axis=1)
                right=right.rename(columns={'A_tv':'A','M_tv':'M'})
            aligned=left.merge(right,on=keys,suffixes=('_new','_old'),validate='1:1')
            check(len(aligned)==len(left)==len(right),'row alignment')
            for col in columns:
                close(aligned[col+'_new'],aligned[col+'_old'])
        core('L2',frame,pairs)
        seeds=frame[['seed','rho']].drop_duplicates()
        check(seeds.groupby('rho').size().tolist()==[5,5],'strata')
        stats=MatchedStats(seeds)
        prior=read('paired-and-interaction')
        post=read('pairs')
        for name,contrasts in [(TV,[('E-Pred','E'),('E-Pred',REF),('E-Pred','U')]),
                               (MAE,[(REF,'U'),('E-Pred','U'),('E-Pred',REF)])]:
            wide=frame.pivot(index=KEY+['seed'],columns='method',values=name)
            for left,right in contrasts:
                label=left+'−'+right
                if label=='E-Pred−U':
                    row=post.query("scope=='all' and metric==@name and reference=='U'")
                    center='diff'
                else:
                    row=prior.query("scope=='all' and population=='external_common' and metric==@name and contrast==@label")
                    center='difference'
                point,draw,*_=stats.measure(wide[left]-wide[right],wide.index.get_level_values('seed'))
                for k,z in zip([center,'lo','hi'],[point,*interval(draw)]):
                    record('L2-bootstrap',name+'_'+k,label,row[k].item(),z)
    for item in checks:
        item.update(input='dual-accuracy,achievement-deliveries,cross-start-pairs' if item['level']=='L1'
                    else 'endpoints.json',reference='metrics' if item['level']!='L2-bootstrap'
                    else ('pairs' if item['method']=='E-Pred−U' else 'paired-and-interaction'),
                    script='round5_reproduction/run.py',execution='run.json')
    export(out,'reproduction-results',checks)
    check(all(x['status']=='PASS' for x in checks),'Result mismatch')
    print(len(checks),'statistics matched at absolute tolerance',TOL)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('level',choices=['baseline','summary','replay'])
    p.add_argument('--data',type=Path,default=HERE.parents[2]/'data')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=False)
    (a.output_dir/'run.json').write_text(json.dumps(dict(command=sys.argv,python=sys.version,platform=platform.platform(),
        numpy=np.__version__,pandas=pd.__version__,inputs={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
        for f in a.data.glob('*') if f.is_file()},search=0,inference=0,training=0,fitting=0),indent=2))
    execute(a.data,a.output_dir,a.level)

if __name__=='__main__':
    main()
