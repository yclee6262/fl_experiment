"""Bind E1/E2 frozen cases and reconstruct only missing blind-test predictions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(args):
    repo,root=args.experiment,args.round3
    sys.path[:0]=[str(repo),str(root/'scripts')]
    from core.models import PretrainedModel
    from r3_b2_forward import evaluate, point_key, fingerprint
    torch.set_num_threads(1)
    b2=root/'results/R3-B2/forward'
    r2=root/'results/R2-anchor-supplement'
    b1=json.loads((root/'results/R3-B1/manifest.json').read_text())
    prior=json.loads((b2/'manifest.json').read_text())
    hashes={}
    def check(path,expected=None):
        value=sha(path)
        if expected is not None:
            assert value==expected,(path,value,expected)
        hashes[str(path)]=value
        return value
    check(b2/'manifest.json')
    for name in ('frozen-cases.csv','prediction-cache.csv','scores.csv'):
        check(b2/name,prior['outputs'][name])
    r2_sums={n:h for h,n in (line.split('  ',1) for line in (r2/'delivery.sha256').read_text().splitlines())}
    for name in ('anchor-scores.csv','new-a-predictions.csv'):
        p=r2/name
        check(p,r2_sums[str(p.relative_to(root))])
    check(repo/'core/models.py',prior['inputs'][str(repo/'core/models.py')])
    inv=pd.read_csv(b2/'frozen-cases.csv',keep_default_na=False).query('package in ["E1","E2"]')
    prev_m=pd.read_csv(b2/'scores.csv',float_precision='round_trip').query('package in ["E1","E2"]').set_index(['package','key','owner'])
    prev_a=pd.read_csv(r2/'anchor-scores.csv',float_precision='round_trip').query('package in ["E1","E2"]').set_index(['package','key','owner'])
    preds=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in (b2/'prediction-cache.csv',r2/'new-a-predictions.csv')])
    cache=preds.set_index(['checkpoint','model_id','wire_sha256'],verify_integrity=True).prediction
    costs=pd.read_csv(repo/'outputs/round2_revision/stage4_v1/W3_per_case.csv').set_index(['package','key'])
    formal=repo/'outputs/round2_whole_task_roles/formal_v1'
    manifests={}
    for pkg in ('E1','E2'):
        p=formal/pkg/'manifest.json'
        check(p,b1['sources'][str(p.relative_to(repo))])
        manifests[pkg]=json.loads(p.read_text())
    data={}
    trial_map={}
    all_members=[]
    for key,g in inv.groupby('key'):
        if args.smoke and key not in {'seed30000_d2_rho0','seed30000_d10_rho0','seed30000_d5_rho0.3'}:
            continue
        blind_case=repo/'outputs/paired_benchmark/task8_formal_v1'/key/'case.json'
        trusted=manifests['E1']['registration']['sources_sha256']
        check(blind_case,trusted[str(blind_case.relative_to(repo))])
        src=json.loads(blind_case.read_text())
        X,y=np.asarray(src['blind_X']),np.asarray(src['blind_y'])
        assert len(y)==20 and X.shape==(20,src['dimension'])
        gate_mse={p['agent_id']:p['mse'] for p in src['qualified_reports']}
        for row in g.itertuples():
            pkg=row.package
            path=formal/pkg/(key+'.json.gz')
            check(path,manifests[pkg]['outputs'][key])
            with gzip.open(path,'rt') as f:
                trial=json.load(f)
            roster=trial['roster']
            gate=src['qualified_reports']
            if pkg=='E2':
                ledger=repo/'outputs/round2_revision/nonzero_full_v1'/(key+'.json')
                trusted=manifests[pkg]['registration']['sources_sha256']
                check(ledger,trusted[str(ledger.relative_to(repo))])
                gate=json.loads(ledger.read_text())['qualification']
            outside=[int(j) for j in row.provider_ids.split(',')] if row.provider_ids else []
            assert sorted(outside)==sorted(p['agent_id'] for p in gate if p['reason']=='not_selected_by_coalition_rule')
            assert set(roster)=={p['agent_id'] for p in gate if p['selected']}
            assert set(outside).isdisjoint(roster)
            for p in gate:
                j=p['agent_id']
                assert abs(p['mse']-gate_mse[j])<=1e-8
                p['member_kind']='selected' if j in roster else 'outside' if j in outside else 'ineligible'
                all_members.append(dict(package=pkg,key=key,agent_id=j,**{field:p[field] for field in
                    ('mse','bid','inverse_loss','inverse_feasible','reason','member_kind')},
                    marked=(j>20-round(20*src['rho'])),selection_score=p.get('selection_score')))
                if j in outside or j in roster:
                    assert p['mse']<=.1 and p['inverse_feasible'] is True
            assert src['models_sha256']==row.checkpoint_sha256
            trial_map[pkg,key]=(row,trial,roster,outside,gate)
        data[key]=(X,y,gate_mse)
    needed={}
    for (pkg,key),(row,trial,roster,outside,gate) in trial_map.items():
        needed.setdefault(row.checkpoint,set()).update(outside)
    blind={}
    start=perf_counter()
    blind_rows=[]
    fresh_count=0
    reused_for_blind=0
    nonempty_checkpoints=0
    batches=0
    discrepancies=[]
    Xy_by_checkpoint={}
    for (pkg,key),(row,*_) in trial_map.items():
        X,y,mse=data[key]
        Xy_by_checkpoint[row.checkpoint]=X,y,mse,row.checkpoint_sha256
    for ck,ids in sorted(needed.items()):
        if not ids:
            continue
        nonempty_checkpoints+=1
        X,y,mse,ck_sha=Xy_by_checkpoint[ck]
        path=repo/ck
        check(path,ck_sha)
        states=torch.load(path,map_location='cpu',weights_only=True)['local_states']
        keys=[fingerprint(point_key(x,X.shape[1])) for x in X]
        for j in sorted(ids):
            p=[cache.get((ck,j,k),np.nan) for k in keys]
            known=np.isfinite(p)
            pred=np.asarray(p,float)
            if (~known).any():
                model=PretrainedModel(X.shape[1])
                model.load_state_dict(states[j-1],strict=True)
                model.eval()
                v,n=evaluate(model,X[~known])
                pred[~known]=v
                batches+=n
                fresh_count+=len(v)
            reused_for_blind+=int(known.sum())
            error=float(np.mean((pred-y)**2))
            delta=abs(error-mse[j])
            assert delta<=1e-8,(ck,j,delta)
            discrepancies.append(delta)
            blind[ck,j]=pred
            for i,v in enumerate(pred):
                blind_rows.append(dict(checkpoint=ck,agent_id=j,blind_index=i,y=y[i],prediction=v))
    cases,rows,detail=[],[],[]
    external_keys=set()
    for (pkg,key),(r,trial,roster,outside,gate) in trial_map.items():
        orig=fingerprint(point_key(trial['endpoint'],r.dimension))
        w=costs.loc[(pkg,key)]
        mse={a['agent_id']:a['mse'] for a in gate}
        own_keys=set()
        roles=dict(A=0,M=0)
        original_pred={j:float(cache.loc[(r.checkpoint,j,orig)]) for j in outside}
        for arm in trial['roles']:
            j=arm['owner']
            for label,role,source in (('A','anchor',prev_a),('M','model',prev_m)):
                a=arm['roles'][role]
                if a['status']!='valid':
                    assert (pkg,key,j) not in source.index
                    continue
                pr=source.loc[(pkg,key,j)]
                point=fingerprint(point_key(a['search']['X'],r.dimension))
                if label=='M':
                    assert point==pr.counterfactual_wire_sha256 and orig==pr.original_wire_sha256
                    oldref=pr.score
                    # Source score table carries the endpoints but not synthetic losses.
                    x,y=np.asarray(a['search']['X']),np.asarray(trial['endpoint'])
                    truth=float(abs(np.sum(x)+np.dot(x[:-1],x[1:])-r.target)
                                -abs(np.sum(y)+np.dot(y[:-1],y[1:])-r.target))
                else:
                    truth=pr.truth
                    oldref=pr.external
                roles[label]+=1
                rows.append(dict(package=pkg,key=key,role=label,owner=j,truth=truth,
                                 peer=a['scores']['peer_delta'],full=a['scores']['full_delta'],
                                 saved_external=oldref,origin_wire=orig,removed_wire=point))
                for k in outside:
                    v=float(cache.loc[(r.checkpoint,k,point)])
                    detail.append(dict(package=pkg,key=key,role=label,owner=j,agent_id=k,original=original_pred[k],removed=v))
                    own_keys.update({(r.checkpoint,k,orig),(r.checkpoint,k,point)})
        external_keys.update(own_keys)
        assert roles['M']==len(roster)
        cases.append(dict(package=pkg,key=key,target=r.target,dimension=r.dimension,rho=key.split('_rho')[1],
                          seed=trial['seed'],checkpoint=r.checkpoint,roster=','.join(map(str,roster)),
                          outside=','.join(map(str,outside)),K=len(roster),H=len(outside),qualified=len(roster)+len(outside),
                          A_valid=roles['A'],M_valid=roles['M'],blind_qualified=sum(p['mse']<=.1 for p in gate),
                          selected_mean_mse=np.mean([mse[j] for j in roster]),
                          outside_mean_mse=np.mean([mse[j] for j in outside]) if outside else np.nan,
                          simulated_complete_blind=bool(outside),cached_endpoint_coverage=bool(outside),
                          observed_case_endpoint_samples=len(own_keys),original_delivery_calls=w.original_delivery_calls,
                          role_search_calls=w.anchor_calls+w.model_calls))
    args.output.mkdir(parents=True,exist_ok=False)
    for name,table in [('case-inventory',cases),('provider-inventory',all_members),('base-arms',rows),
                       ('endpoint-predictions',detail),('blind-predictions',blind_rows)]:
        pd.DataFrame(table).to_csv(args.output/(name+'.csv'),index=False,na_rep='N/A')
    record=dict(smoke=args.smoke,case_count=len(cases),blind_unique_local_samples=fresh_count,blind_cache_hits=reused_for_blind,
                blind_local_batches=batches,blind_checkpoint_count=nonempty_checkpoints,blind_replay_seconds=perf_counter()-start,
                max_abs_qualification_mse_delta=max(discrepancies),endpoint_cached_cross_case_unique_samples=len(external_keys),
                added_endpoint_inference=0,training_runs=0,search_runs=0,torch=torch.__version__,hashes=hashes)
    (args.output/'input-provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    print({k:v for k,v in record.items() if k!='hashes'},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('experiment','round3','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())


if __name__=='__main__':
    main()
