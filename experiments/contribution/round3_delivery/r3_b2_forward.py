"""Score registered frozen M endpoints using two cohort-specific external panels."""
from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

TAU=1e-10
BATCH=256
SMOKE_ATOL=1e-6

def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def signs(x):
    return int(x>TAU)-int(x<-TAU)

def h(x):
    x=np.asarray(x,np.float64)
    return x.sum(axis=-1)+(x[..., :-1]*x[...,1:]).sum(axis=-1)

def point_key(point,dimension):
    point=np.asarray(point,dtype='<f4')
    assert point.shape==(dimension,) and np.isfinite(point).all()
    return point.tobytes()

def fingerprint(wire):
    return hashlib.sha256(wire).hexdigest()

class Inputs:
    def __init__(self, repo, r3):
        self.repo=repo
        self.r3=r3
        self.hashes={}
        self.original=read_json(r3/'results/R3-B1/manifest.json')
        self.freeze(r3/'baseline/thesis-snapshot/main.pdf',self.original['thesis_sha256'])
        self.freeze(r3/'results/R3-B1/manifest.json')
        self.freeze(r3/'results/R3-B1/B01-arms.csv',self.original['results']['B01-arms.csv'])
        self.freeze(r3/'results/A03-case-inventory.tsv')
        self.freeze(r3/'results/A03-E3-pooled-checkpoints.tsv')
    def freeze(self,file,expected=None):
        if file not in self.hashes:
            self.hashes[file]=sha(file)
        actual=self.hashes[file]
        if expected is not None and expected!=actual:
            raise ValueError(f'Hash mismatch: {file}')
        return actual

def load_frozen(args, inputs):
    repo=inputs.repo
    r3=inputs.r3
    cohort=pd.read_csv(r3/'results/A03-case-inventory.tsv',sep='\t',keep_default_na=False)
    pooled=pd.read_csv(r3/'results/A03-E3-pooled-checkpoints.tsv',sep='\t',keep_default_na=False).set_index('team',verify_integrity=True)
    baseline=pd.read_csv(r3/'results/R3-B1/B01-arms.csv').set_index(['package','key','owner'],verify_integrity=True)
    plans=[]; pairs=[]; frozen={}
    formal=repo/'outputs/round2_whole_task_roles/formal_v1'
    task8=repo/'outputs/paired_benchmark/task8_formal_v1'
    nonzero=repo/'outputs/round2_revision/nonzero_full_v1'
    for exp in ('E1','E2','E3'):
        folder=formal/exp
        manifest=folder/'manifest.json'
        registered=read_json(manifest)
        trusted=registered['registration']['sources_sha256']
        inputs.freeze(manifest,inputs.original['sources'][str(manifest.relative_to(repo))])
        sources=cohort.loc[cohort.package==exp].sort_values('key')
        if args.smoke:
            if exp=='E3':
                sources=sources.groupby('team',sort=True).head(1).head(2)
            else:
                true=sources[sources.qualification_status=='yes']
                sources=pd.concat([true.groupby('dimension').head(1),sources[sources.qualification_status=='none'].head(1)])
        for index in sources.itertuples(index=False):
            case=folder/(index.key+'.json.gz')
            inputs.freeze(case,registered['outputs'][index.key])
            with gzip.open(case,'rt') as handle:
                job=json.load(handle)
            assert job['key']==index.key and job['target']==index.target and job['dimension']==index.dimension
            assert job['status'] in ('valid','incomplete_roles')
            local=Path(job['model'])
            if not local.is_absolute():
                local=repo/local
            assert str(local.relative_to(repo))==index.source_model
            assert ','.join(map(str,job['roster']))==index.roster
            assert set(job['roster'])=={x['owner'] for x in job['roles']}
            local_hash=inputs.freeze(local,index.source_checkpoint_sha256)
            known=trusted.get(str(local),trusted.get(str(local.relative_to(repo))))
            assert local_hash==known,local
            reason=''; meta=None
            if exp=='E3':
                registered_panel=pooled.loc[index.team]
                ck=repo/registered_panel['model']
                assert ck.parent==local.parent and ck!=local
                mp=repo/registered_panel['metadata']
                mn=inputs.freeze(mp,trusted.get(str(mp),trusted.get(str(mp.relative_to(repo)))))
                assert mn in trusted.values()
                meta=read_json(mp)
                data=repo/registered_panel['data']
                inputs.freeze(data)
                source=meta['scenario']
                assert source['dimension']==job['dimension']==2 and source['target']==0
                assert source['seed']==job['seed'] and meta['global_evaluator_file']==ck.name
                assert meta['data_file']==data.name and 'never used by selection' in meta['interpretation']
                panel=[0]
                ck_hash=inputs.freeze(ck,registered_panel['model_sha256'])
                owner_cohort='incompatible' if job['marked'] else 'clean'
            else:
                ck=local; ck_hash=local_hash; data=None
                ledger=task8/index.key/'case.json' if exp=='E1' else nonzero/(index.key+'.json')
                lh=inputs.freeze(ledger,trusted.get(str(ledger),trusted.get(str(ledger.relative_to(repo)))))
                assert lh in trusted.values()
                record=read_json(ledger)
                gate=record['qualified_reports'] if exp=='E1' else record['qualification']
                assert record['selected_ids']==job['roster']
                ids_in_gate=[r['agent_id'] for r in gate]
                assert set(ids_in_gate)==set(range(1,21)) and len(ids_in_gate)==20
                assert {r['agent_id'] for r in gate if r['selected']}==set(job['roster'])
                panel=sorted(r['agent_id'] for r in gate if r['reason']=='not_selected_by_coalition_rule')
                assert not set(panel)&set(job['roster'])
                assert all(r['mse']<=.1 and r['inverse_feasible'] for r in gate if r['agent_id'] in panel)
                assert ','.join(map(str,panel))==index.unselected_qualified_ids
                assert not job['marked']
                if not panel:
                    reason='no_unselected_qualified_provider'
                owner_cohort='rho_0.3' if index.rho==.3 else 'rho_0'
            judge='pooled' if exp=='E3' else 'unselected'
            ck_id=str(ck.relative_to(repo))
            initial=point_key(job['endpoint'],job['dimension'])
            keys=[]
            for r in job['roles']:
                owner=r['owner']; arm=r['roles']['model']
                b=baseline.loc[(exp,index.key,owner),:]
                assert arm['status']==b['status']=='valid'
                x=arm['search']['X']
                changed=point_key(x,job['dimension'])
                assert abs(float(abs(h(job['endpoint'])-job['target']))-b['true_original'])<1e-12
                assert abs(float(abs(h(x)-job['target']))-b['true_removed'])<1e-12
                assert abs(arm['scores']['peer_delta']-b['peer'])<1e-12
                assert abs(arm['scores']['full_delta']-b['full'])<1e-12
                keys.append(changed)
                pairs.append(dict(package=exp,key=index.key,owner=owner,role='model',team=job.get('team',''),
                                  seed=job['seed'],r=job.get('r'),w=job.get('w'),target=job['target'],dimension=job['dimension'],
                                  cohort=owner_cohort,owner_type='incompatible' if owner in job['marked'] else 'ordinary',
                                  evaluator=judge,checkpoint=ck_id,panel_ids=','.join(map(str,panel)),panel_size=len(panel),
                                  reason=reason,original=initial,counterfactual=changed))
            plans.append(dict(package=exp,key=index.key,target=job['target'],team=job.get('team',''),
                              dimension=job['dimension'],cohort=owner_cohort,evaluator=judge,panel_size=len(panel),
                              provider_ids=','.join(map(str,panel)),status='eligible' if panel else 'unavailable',reason=reason,
                              checkpoint=ck_id,checkpoint_sha256=ck_hash,
                              logical_pair_samples=2*len(panel)*len(keys),within_case_unique_samples=len(set([initial,*keys]))*len(panel)))
            if panel:
                group=frozen.setdefault(ck_id,dict(checkpoint=ck,judge=judge,dimension=job['dimension'],meta=meta,data=data,
                                                   points=defaultdict(set),jobs=[],rosters=set(),logical=Counter(),case_unique=Counter()))
                assert group['dimension']==job['dimension'] and group['judge']==judge
                group['rosters'].update(job['roster'])
                group['jobs'].append((exp,index.key))
                group['logical'][exp]+=2*len(panel)*len(keys)
                group['case_unique'][exp]+=len(set([initial,*keys]))*len(panel)
                for model_id in panel:
                    group['points'][model_id].update([initial,*keys])
    return plans,pairs,frozen

def pool_quality(group, model, key):
    file=group['data']
    meta=group['meta']
    with np.load(file,allow_pickle=False) as payload:
        agents=payload['agent_ids']
        train,val,test=(payload[x+'_indices'] for x in ('train','validation','test'))
        assert len(set(train)|set(val)|set(test))==len(agents)==len(train)+len(val)+len(test)
        members=sorted(group['rosters'])
        overlap=int(np.isin(agents[train],members).sum())
        # Read only the arrays required for this frozen validation split.
        X=payload['X'][test]
        clean=payload['clean_y'][test]
    pred,batches=evaluate(model,X)
    truth=h(X)
    assert np.isfinite(pred).all()
    original=meta['metrics']['test_truth_mse']
    overall=float(np.mean((pred-truth)**2))
    assert abs(overall-original)<1e-7,(overall,original)
    rows=[]
    for target in (-.5,0,.5):
        near=np.abs(truth-target)<=.25
        near_mse=float(np.mean((pred[near]-truth[near])**2)) if near.any() else None
        rows.append(dict(checkpoint=key,seed=meta['scenario']['seed'],poison_ratio=meta['scenario']['poison_ratio'],
                         target=target,source_target=meta['scenario']['target'],near_band=.25,
                         test_n=len(test),near_n=int(near.sum()),near_truth_mse=near_mse,
                         near_truth_mae=float(np.mean(np.abs(pred[near]-truth[near]))) if near.any() else None,
                         full_test_truth_mse=overall,recorded_test_truth_mse=original,
                         full_test_clean_label_mse=float(np.mean((pred-clean)**2)),train_n=len(train),
                         train_rows_from_selected_sources=overlap,train_share_selected_sources=overlap/len(train),
                         trained_provider_count=len(set(agents[train])),selected_provider_count=len(members),
                         best_epoch=meta['metrics']['best_epoch']))
    return rows,len(test),batches

def evaluate(model, x):
    chunks=[]
    with torch.inference_mode():
        for pos in range(0,len(x),BATCH):
            chunks.append(model(torch.from_numpy(np.ascontiguousarray(x[pos:pos+BATCH],dtype=np.float32))).numpy().reshape(-1))
    return np.concatenate(chunks).astype(float),len(chunks)

def infer(args, inputs, frozen, pairs):
    sys.path.insert(0,str(inputs.repo))
    from core.models import PretrainedModel
    torch.set_num_threads(1)
    torch.manual_seed(20261204)
    predictions={}; costs=[]; quality=[]; checks=[]; raw=[]
    for ck, group in sorted(frozen.items()):
        t=perf_counter()
        state=torch.load(group['checkpoint'],map_location='cpu',weights_only=True)
        judge=group['judge']; dimension=group['dimension']
        if judge=='pooled':
            assert state['n_features']==dimension and state['evaluator_seed']==group['meta']['evaluator_seed']
            assert state['metrics']==group['meta']['metrics']
            models={0:state['state_dict']}
        else:
            assert len(state['local_states'])==20
            models={i+1:model for i,model in enumerate(state['local_states'])}
        d=predictions.setdefault(ck,{})
        batch_calls=0; unique_samples=0; scalar_checks=0; quality_samples=0; quality_calls=0
        package_local=defaultdict(set)
        for row in pairs[ck]:
            if row['panel_size']:
                package_local[row['package']].update((int(i),wire) for i in row['panel_ids'].split(',')
                                                       for wire in (row['original'],row['counterfactual']))
        for mid,wires in sorted(group['points'].items()):
            model=PretrainedModel(dimension)
            model.load_state_dict(models[mid],strict=True)
            model.eval()
            keys=sorted(wires)
            coords=np.stack([np.frombuffer(x,dtype='<f4') for x in keys]).copy()
            pred,calls=evaluate(model,coords)
            assert np.isfinite(pred).all()
            batch_calls+=calls
            unique_samples+=len(keys)
            for wire,p in zip(keys,pred,strict=True):
                d[mid,wire]=p
                raw.append(dict(checkpoint=ck,model_id=mid,wire_sha256=fingerprint(wire),prediction=p))
            if args.smoke:
                scalar,counts=zip(*(evaluate(model,x[None,:]) for x in coords),strict=True)
                scalar=np.concatenate(scalar)
                diff=float(np.max(np.abs(scalar-pred)))
                assert diff<=SMOKE_ATOL, (ck,mid,diff)
                scalar_checks+=len(scalar)
                checks.append(dict(checkpoint=ck,model_id=mid,points=len(scalar),max_abs_batch_single_difference=diff))
            if judge=='pooled':
                q,quality_samples,quality_calls=pool_quality(group,model,ck)
                quality+=q
        costs.append(dict(evaluator=judge,checkpoint=ck,cases=len(group['jobs']),
                          E1_logical=group['logical']['E1'],E2_logical=group['logical']['E2'],E3_logical=group['logical']['E3'],
                          E1_unique_if_separate=len(package_local['E1']),E2_unique_if_separate=len(package_local['E2']),E3_unique_if_separate=len(package_local['E3']),
                          logical_pair_samples=sum(group['logical'].values()),within_case_unique_samples=sum(group['case_unique'].values()),
                          evaluated_unique_samples=unique_samples,endpoint_forward_batches=batch_calls,
                          smoke_scalar_calls=scalar_checks,heldout_quality_samples=quality_samples,
                          heldout_quality_batches=quality_calls,total_seconds=perf_counter()-t))
    return predictions,costs,quality,checks,raw

def scores(pairs,predictions):
    for r in pairs:
        x,y=r.pop('original'),r.pop('counterfactual')
        r['original_wire_sha256']=fingerprint(x)
        r['counterfactual_wire_sha256']=fingerprint(y)
        if r['reason']:
            r.update(original_loss=None,removed_loss=None,score=None,sign=None,status='missing')
        else:
            ids=list(map(int,r['panel_ids'].split(',')))
            data=predictions[r['checkpoint']]
            b=np.mean([abs(data[mid,x]-r['target']) for mid in ids])
            a=np.mean([abs(data[mid,y]-r['target']) for mid in ids])
            r.update(original_loss=b,removed_loss=a,score=a-b,sign=signs(a-b),status='valid')
    return pairs

def run(args):
    repo=args.experiment_root.resolve()
    r3=args.round3_root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    inp=Inputs(repo,r3)
    for file in ('core/models.py','core/agent_client.py','experiments/shared/research_evaluation.py',
                 'experiments/contribution/whole_task_roles/formal/run.py',
                 'experiments/contribution/whole_task_roles/method.py',
                 'contribution_analysis/full_removal_budget_experiment_v1_20261016/full_removal_budget_preregistration_20261016.md'):
        inp.freeze(repo/file)
    t=perf_counter()
    plans,pairs,frozen=load_frozen(args,inp)
    grouped=defaultdict(list)
    for row in pairs:
        grouped[row['checkpoint']].append(row)
    pred,costs,quality,checks,raw=infer(args,inp,frozen,grouped)
    results=scores(pairs,pred)
    coverage={p:dict(cases=sum(r['package']==p for r in plans),
                     eligible_cases=sum(r['package']==p and r['status']=='eligible' for r in plans),
                     valid_scores=sum(r['package']==p and r['status']=='valid' for r in results),
                     missing_scores=sum(r['package']==p and r['status']=='missing' for r in results)) for p in ('E1','E2','E3')}
    if not args.smoke:
        assert [coverage[p]['eligible_cases'] for p in ('E1','E2','E3')]==[178,178,600]
        assert len(results)==4068 and len(plans)==960 and len(quality)==60
    for name,rows in [('frozen-cases',plans),('scores',results),('prediction-cache',raw),
                      ('execution-cost',costs),('pooled-heldout-quality',quality),('smoke-parity',checks)]:
        if rows:
            pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    manifest=dict(mode='smoke' if args.smoke else 'full',scope='model removal only',
                  score='removed minus original; equal mean absolute target residual on identical frozen panel',
                  endpoint_inputs='float32/little endian on CPU; wire-byte dedup per checkpoint and provider; loss arithmetic float64',
                  batch_size=BATCH,tau=TAU,seconds=perf_counter()-t,python=platform.python_version(),
                  torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,inputs={str(p):h for p,h in inp.hashes.items()},
                  outputs={p.name:sha(p) for p in sorted(out.glob('*.csv'))},script_sha256=sha(Path(__file__)),coverage=coverage)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(coverage))
    if checks:
        print('Maximum smoke batched-vs-single prediction difference',max(c['max_abs_batch_single_difference'] for c in checks))
    print('Total seconds',manifest['seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment-root','round3-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
