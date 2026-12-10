"""Recompute frozen true loss and anchor-geometry diagnostics without inference."""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from r3_b1_support import TAU, source_hash, summary, table, truth

GEOMETRY_TOL = 1e-8
RANK_SCREEN = 1e-10

def basis(rows, directional):
    origin = rows[0] if directional else np.zeros(rows.shape[1])
    matrix = rows[1:] - origin if directional else rows
    _, values, vectors = np.linalg.svd(matrix, full_matrices=False)
    scale = values[0] if len(values) else 0
    cutoff = max(matrix.shape) * scale * np.finfo(float).eps
    retained = values > cutoff
    return origin, vectors[retained].T, int(sum(retained)), int(sum(values > RANK_SCREEN*max(1,scale)))

def residual(vectors, q):
    return float(np.max(np.abs(vectors - q @ (q.T @ vectors)), initial=0))

def classify(anchors, retain, directional, original_rank, reduced_rank, valid):
    orig, u, r0, stable0 = basis(anchors,directional)
    new, v, r1, stable1 = basis(anchors[retain],directional)
    r = residual(v,u)
    s = residual(u,v)
    t = residual(new-orig,u)
    if not valid:
        category = 'invalid_arm'
    elif (r0,r1)!=(original_rank,reduced_rank) or (r0,r1)!=(stable0,stable1) or r > GEOMETRY_TOL or t > GEOMETRY_TOL:
        category = 'unconfirmed_geometry'
    elif r0==r1 and s<=GEOMETRY_TOL and residual(orig-new,v)<=GEOMETRY_TOL:
        category = 'equivalent_within_tolerance'
    elif r1<r0 and np.max(np.abs(anchors.mean(axis=0) if directional else orig)) < 1-GEOMETRY_TOL:
        category = 'proper_box_subset'
    else:
        category = 'unconfirmed_geometry'
    return dict(geometry=category,reconstructed_original_rank=r0,reconstructed_reduced_rank=r1,
                stable_original_rank=stable0,stable_reduced_rank=stable1,forward_basis_residual=r,
                reverse_basis_residual=s,origin_residual=t)

def cohort(job):
    return ('incompatible' if job['marked'] else 'clean') if job['rho'] is None else ('rho_0.3' if job['rho'] else 'rho_0')

def verify_number(a,b):
    if np.isnan(b):
        assert a is None
    else:
        assert a is not None and abs(a-b)<1e-12, (a,b)

def read_endpoints(root, out, cache):
    formal=root/'outputs/round2_whole_task_roles/formal_v1'
    original_cases=pd.read_csv(formal/'analysis/cases.csv').set_index(['package','key'],verify_integrity=True)
    original_arms=pd.read_csv(formal/'analysis/arms.csv').set_index(['package','key','owner','role'],verify_integrity=True)
    anchors=[]; models=[]; invalid=[]
    for package,count in [('E1',180),('E2',180),('E3',600)]:
        run=formal/package
        manifest=json.loads((run/'manifest.json').read_text())
        certificate=json.loads((run/'independent_acceptance.json').read_text())
        assert certificate['passed'] and source_hash(run/'manifest.json',cache)==certificate['manifest_sha256']
        files=sorted(run.glob('*.json.gz'))
        assert len(files)==count==len(manifest['outputs'])
        for file in files:
            key=file.name.removesuffix('.json.gz')
            assert source_hash(file,cache)==manifest['outputs'][key]
            with gzip.open(file,'rt') as handle:
                job=json.load(handle)
            old=original_cases.loc[package,key]
            target=job['target']; baseline=truth(job['endpoint'],target)
            verify_number(baseline,old['true_error'])
            roster=job['roster']
            assert len(roster)==len(job['alpha']) and np.allclose(job['alpha'],1/len(roster),rtol=0,atol=1e-12)
            refs=np.array(job['anchors'])
            directional=job['engine']=='custom'
            for provider in job['roles']:
                owner=provider['owner']; mark=owner in job['marked']
                for role,arm in provider['roles'].items():
                    prior=original_arms.loc[(package,key,owner,role),:]
                    status=arm['status']; valid=status=='valid'
                    assert status==prior['status']
                    value=truth(arm['search']['X'],target) if valid else None
                    verify_number(value,prior['true_error'])
                    score=arm.get('scores',{})
                    peer=score.get('peer_delta')
                    full=score.get('full_delta')
                    verify_number(peer,prior['peer']); verify_number(full,prior['full'])
                    unit=key if package!='E3' else job['team']
                    row=dict(package=package,key=key,target=target,dimension=job['dimension'],group=cohort(job),
                             team=job.get('team',''),seed=job['seed'],unit=unit,solver=job['engine'],
                             owner=owner,owner_type='incompatible' if mark else 'ordinary')
                    if not valid:
                        invalid.append({**row,'role':role,'status':status,'reason':arm.get('reason')})
                    if role=='model':
                        models.append(dict(**row,status=status,true_original=baseline,true_removed=value,
                                           true_delta=None if value is None else value-baseline,peer=peer,full=full))
                    if role=='anchor':
                        remain=np.array([roster.index(i) for i in arm['anchor_ids']])
                        assert set(arm['anchor_ids'])==set(roster)-{owner}
                        rank0=int(old['affine_rank' if directional else 'linear_rank'])
                        rank1=int(prior['span_rank']) if np.isfinite(prior['span_rank']) else None
                        add=classify(refs,remain,directional,rank0,rank1,valid)
                        comparison=('rank_reduced' if rank1<rank0 else 'rank_unchanged') if valid and rank1 is not None and rank1<=rank0 and add['geometry']!='unconfirmed_geometry' else 'unknown_or_invalid'
                        anchors.append(dict(**row,status=status,rank_class=comparison,original_rank=rank0,
                                            reduced_rank=rank1,moved=arm.get('start',{}).get('moved'),
                                            peer=peer,full=full,**add))
    models=pd.DataFrame(models)
    assert len(models)==4068 and models.groupby('package').true_delta.count().to_dict()=={'E1':834,'E2':834,'E3':2400}
    for judge in ('true_delta','peer','full'):
        models[judge+'_sign']=np.sign(models[judge].where(models[judge].abs()>TAU,0)).where(models[judge].notna())
    for judge in ('peer','full'):
        models['matches_'+judge]=(models.true_delta_sign==models[judge+'_sign']).where(models[judge].notna())
    anchors=pd.DataFrame(anchors)
    assert len(anchors)==4068 and anchors.peer.count()==4062 and len(invalid)==9
    for frame,col,stem in [(models,'true_delta','B01'),(anchors,'peer','B05')]:
        table(out,f'{stem}-arms',frame)
        group_sets={'B01':[['package'],['package','target'],['package','target','owner_type'],
                           ['package','target','dimension','group'],['package','target','dimension','group','owner_type']],
                    'B05':[['package','rank_class'],['package','geometry'],['package','rank_class','solver'],
                           ['package','target','dimension','group','solver','rank_class','moved']]}
        for i,fields in enumerate(group_sets[stem],1):
            summary(frame,col,fields).to_csv(out/f'{stem}-summary-{i}.csv',index=False)
    a_b=np.array([1,0,2])
    pairs=models[models.package.isin(['E1','E2'])].pivot(index=['key','owner'],columns='package',values='true_delta')
    assert len(pairs)==834 and pairs.notna().all().all()
    delta=models[models.package=='E1'][['key','owner','dimension','group','owner_type']].merge(
        pairs.reset_index(),on=['key','owner'],validate='one_to_one')
    delta['unit']=delta.key
    delta['target_difference']=delta.E2-delta.E1
    table(out,'B01-E2-minus-E1-pairs',delta)
    summary(delta,'target_difference',['dimension','group']).to_csv(out/'B01-cross-target-summary.csv',index=False)
    for phase,g in models.groupby('package'):
        for judge in ('peer','full'):
            x=pd.crosstab(g.true_delta_sign,g[judge+'_sign']).reindex(index=a_b-1,columns=a_b-1,fill_value=0)
            table(out,f'B01-{phase}-{judge}-sign-table',x.rename_axis('truth_sign').reset_index())
    table(out,'B01-B05-invalid-arms',invalid)
    return models,anchors
