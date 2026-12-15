"""Round 4 C, approved frozen-checkpoint plan B only."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from archived_paths import local_path
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd

TAU = 1e-10
E0 = .05
BUDGET = 500
LIMIT = 200
TOTAL = 1298764
METHODS = ('U', 'E', 'U-Pred', 'E-Pred', 'peer', 'full', 'truth')
EXT = METHODS[:4]
PARTS = {'A': 'anchor', 'M': 'model'}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def zipped(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def js(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def write_run(path, obj):
    with path.open('xb') as physical:
        with gzip.GzipFile(fileobj=physical, mode='wb', compresslevel=3, mtime=0) as f:
            f.write(json.dumps(obj, allow_nan=False, ensure_ascii=False,
                               separators=(',', ':')).encode())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def wire(x):
    return np.asarray(x, dtype='<f4')


def role_truth(x, target):
    a = np.asarray(x, dtype=float)
    return abs(float(a.sum() + (a[:-1] * a[1:]).sum()) - target)


def loss_ext(pred, weights, target):
    if any(x is None for x in pred):
        return dict.fromkeys(EXT)
    r = np.asarray(pred) - target
    e = np.asarray(weights)
    return dict(U=float(abs(r).mean()), E=float(e @ abs(r)),
                **{'U-Pred':float(abs(r.mean())), 'E-Pred':float(abs(e @ r))})


def sign(s):
    return None if s is None else int(s>TAU)-int(s < -TAU)


def allocate(s):
    if any(x is None for x in s):
        return None
    mat = np.asarray(s)
    pos = np.where(mat > TAU, mat, 0)
    return np.r_[pos/pos.sum(),0.].tolist() if pos.any() else np.r_[pos,1.].tolist()


def subtract(a,b):
    return None if a is None or b is None else a-b


def settlement(loss):
    if loss is None:
        return [None,None]
    p = math.exp(-loss/E0)
    return [p, BUDGET*p]


def make_specs(args, out):
    import scipy
    import torch
    from experiments.contribution.whole_task_roles.method import warm_start

    repo = args.experiment
    base = repo/'outputs/round2_whole_task_roles/formal_v1'
    src = args.round4/'results/C-design-review/matched-plan-cases.csv'
    weights = args.round3/'results/I2-external-evaluator-supplement/weights.csv'
    prior = read(args.round4/'results/C-design-review/verification.json')
    q = pd.read_csv(src, float_precision='round_trip').query('dimension in [2,10]')
    e = pd.read_csv(weights, float_precision='round_trip').query("judge=='E'")
    require(len(q)==40 and q.seed.nunique()==10 and q.groupby('rho').seed.nunique().eq(5).all(),
            'C sample differs from approved 40/10')
    def relocate(path):
        return str(local_path(path, repo, args.round3, args.round4))
    frozen = {relocate(k): v for k, v in prior['inputs'].items()}
    require(len(frozen) == len(prior['inputs']), 'Ambiguous relocated fingerprints')
    q['checkpoint'] = q.checkpoint.map(relocate)
    paths = set(q.checkpoint) | {str(base/r.package/(r.key+'.json.gz')) for r in q.itertuples()}
    for path in sorted(paths | set(frozen)):
        require(digest(Path(path)) == frozen[path], f'Frozen input drift: {path}')
    starts = []
    specs = []
    for row in q.sort_values(['dimension','rho','seed','target']).itertuples(index=False):
        archive = base/row.package/(row.key+'.json.gz')
        old = zipped(archive)
        roster = list(map(int,row.saved_roster_ids.split(',')))
        panel = list(map(int,row.external_panel_ids.split(',')))
        ee = e[(e.package==row.package)&(e.key==row.key)].set_index('agent_id').loc[panel].weight.to_numpy()
        require(sha256(np.asarray(ee,dtype='<f8').tobytes()).hexdigest()==row.E_weight_sha256,
                'E fit differs from design audit')
        require(len(roster)==row.K and len(panel)==row.H and old['roster']==roster and
                not set(roster)&set(panel) and old['target']==row.target, 'Wrong panel, roster or target')
        points = np.asarray(old['anchors'])
        salt = f'R4-C-start-v1|{row.dimension}|{row.rho:.1f}|{row.seed}'
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(sha256(salt.encode()).digest()[:16],'big')))
        combos = rng.dirichlet(np.ones(row.K),size=4)
        seen = {wire(old['original_start']['original']).tobytes()}
        for index, coefficients in enumerate(combos,1):
            point = coefficients @ points
            binary = wire(point)
            notes = {}
            invalid = 'duplicate_wire_start' if binary.tobytes() in seen else None
            seen.add(binary.tobytes())
            for branch in ('coefficient','custom'):
                try:
                    _, rep = warm_start(points, point, branch, project=False,
                                        coefficients_original=coefficients)
                    notes[branch] = rep
                except Exception as exc:
                    notes[branch] = {'error':str(exc)}
                    invalid = invalid or 'start_representation_invalid'
            label = f'{row.package}/{row.key}/s{index}'
            item = dict(id=label, package=row.package,key=row.key,index=index,seed=row.seed,
                        dimension=row.dimension,rho=row.rho,target=row.target, roster=roster, panel=panel,
                        weights_e=ee.tolist(),alpha=old['alpha'], anchors=old['anchors'],
                        start=point.tolist(), coefficients=coefficients.tolist(),wire=binary.tolist(),
                        wire_hex=binary.tobytes().hex(),preflight=notes,dropped_start_reason=invalid,
                        checkpoint=row.checkpoint,checkpoint_sha256=row.model_sha256,history=str(archive),
                        affine_rank=row.affine_anchor_rank, rng_input=salt,
                        replay=bool(row.sampled_full_pipeline_case and index==row.replay_sample_start_index),
                        ceiling={'delivery':400*row.K,'A':200*row.K**2,'M':200*row.K*(row.K-1),
                                 'internal':row.K*(1+2*row.K),'external':row.H*(1+2*row.K)})
            specs.append(item)
            starts.append({k:(json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v)
                          for k,v in item.items() if k not in ('ceiling','preflight')})
    s = pd.DataFrame(starts)
    require(len(specs)==160 and len({z['id'] for z in specs})==160 and sum(k['replay'] for k in specs)==8,
            'Frozen start or replay count differs')
    for _, g in s.groupby(['dimension','rho','seed','index']):
        require(len(g)==2 and g.coefficients.nunique()==1, 'Paired seed generated different coefficients')
    ceiling = lambda z:sum(z['ceiling'].values())
    require(sum(map(ceiling,specs))==1236960 and
            sum(ceiling(z) for z in specs if z['replay'])==61804,'Unauthorized cost schedule')
    require(np.__version__=='1.24.3' and torch.__version__=='2.2.1',
            'Environment does not match pinned PCG64/checkpoint environment')
    js(out/'frozen-starts.json', specs)
    s.to_csv(out/'starts.csv',index=False)
    s[s.replay].to_csv(out/'replay-sample.csv',index=False)
    files=[src,weights,Path(__file__), args.protocol, out/'frozen-starts.json',
           repo/'experiments/contribution/whole_task_roles/formal/run.py',
           repo/'experiments/contribution/whole_task_roles/method.py',
           repo/'experiments/baselines/paired_benchmark/search.py',
           repo/'experiments/baselines/paired_benchmark/run.py',repo/'core/host_server.py',
           repo/'core/agent_client.py', repo/'core/models.py', Path(__file__).with_name('archived_paths.py')]
    js(out/'frozen-protocol.json', dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
         pandas=pd.__version__,scipy=scipy.__version__,platform=platform.platform(),
         thread_env={key:os.getenv(key) for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','KMP_USE_SHM']},
         path_hashes={str(p):digest(p) for p in files if p.is_file()},
         tolerances={'positions':1e-10,'values':1e-12,'cap_units':5e-10},
         ceiling=TOTAL,starts=160,full_replay=8,created_utc=time.time()))
    return specs


class Meter:
    def __init__(self, item, stage_name):
        self.item = item
        self.stage = stage_name
        self.calls = Counter()
        self.logical = Counter()
        self.cache_hits = Counter()
        self.truth = 0
        self.cache = {}

    def predict(self, node, x):
        group = self.stage
        self.calls[group] += 1
        require(self.calls[group] <= self.item['ceiling'][group], 'Per-case forward cap exceeded')
        return node.api_predict(x)

    def frozen_points(self, nodes, ids, x, group):
        if x is None:
            return [None]*len(ids)
        a = wire(x)
        self.stage = group
        values = []
        for i in ids:
            self.logical[group] += 1
            key = (group,i,a.tobytes())
            if key in self.cache:
                self.cache_hits[group]+=1
            else:
                try:
                    val=float(np.asarray(self.predict(nodes[i],a)).reshape(-1)[0])
                    self.cache[key]=(val if math.isfinite(val) else None,
                                     'nonfinite_endpoint_prediction' if not math.isfinite(val) else None)
                except Exception as exc:
                    self.cache[key]=(None,repr(exc))
            values.append(self.cache[key][0])
        return values

    def truth_loss(self, x):
        if x is None:
            return None
        self.truth+=1
        return role_truth(x,self.item['target'])

    def output(self):
        return dict(actual=dict(self.calls), logical_scoring=dict(self.logical),
                    cache_hits=dict(self.cache_hits), truth_evaluations=self.truth,
                    failed_predictions=[dict(panel=k[0],model_id=k[1],wire_hex=k[2].hex(),reason=v[1])
                                        for k,v in self.cache.items() if v[1] is not None])


class CountedNode:
    def __init__(self,node,meter):
        self.node = node
        self.agent_id = node.agent_id
        self.meter = meter

    def api_predict(self,x):
        return self.meter.predict(self.node,x)


def lookup_state(path, ids, dimension):
    import torch
    from experiments.baselines.paired_benchmark.run import Node
    data = torch.load(path,map_location='cpu',weights_only=True)
    all_states = data['agents'] if 'agents' in data else dict(enumerate(data['local_states'],1))
    return {i:Node(i,all_states[i],dimension,0,0) for i in ids}


def regenerate(item):
    combo_rng = np.random.Generator(np.random.PCG64(int.from_bytes(
        sha256(item['rng_input'].encode()).digest()[:16],'big')))
    c = combo_rng.dirichlet(np.ones(len(item['roster'])),size=4)[item['index']-1]
    x = c @ np.asarray(item['anchors'])
    require(c.tolist()==item['coefficients'] and x.tolist()==item['start'] and
            wire(x).tobytes().hex()==item['wire_hex'],'Frozen RNG, point or wire changed')


def run_case(item):
    from experiments.contribution.whole_task_roles.formal.run import choose, fresh_dual
    from experiments.contribution.whole_task_roles.method import score_endpoints, solve_role
    tic = time.perf_counter()
    meter = Meter(item,'delivery')
    result = dict(spec=item,status='missing',reason=None,branches=[],winner=None,
                  endpoint=None,endpoint_predictions=None,original_losses={},arms=[],pools={},
                  achievement={})
    panel, alpha, roster = item['panel'],np.asarray(item['alpha']),item['roster']
    anchors, start, coeff = (np.asarray(item[k]) for k in ('anchors','start','coefficients'))
    target = item['target']
    nodes = None
    try:
        regenerate(item)
        if item['dropped_start_reason']:
            result['reason']=item['dropped_start_reason']
        else:
            nodes = lookup_state(item['checkpoint'],roster+panel,item['dimension'])
            counted = [CountedNode(nodes[i],meter) for i in roster]
            dual = fresh_dual(item,counted,LIMIT)
            result['branches'] = dual
            winner = choose(dual)
            if winner is None:
                result['reason'] = 'no_valid_delivery_branch'
            else:
                endpoint = winner['X']
                engine = winner['method']
                result.update(winner=engine,endpoint=endpoint,status='valid')
                cf = {}
                for index,owner in enumerate(roster):
                    for role, label in PARTS.items():
                        meter.stage=role
                        arm=solve_role(counted,anchors,alpha,target,engine,LIMIT,start,coeff,index,label,True)
                        cf[role,owner]=arm
                def point_info(x):
                    ip=meter.frozen_points(nodes,roster,x,'internal')
                    ep=meter.frozen_points(nodes,panel,x,'external')
                    t=meter.truth_loss(x)
                    full=None if any(s is None for s in ip) else float(alpha @ abs(np.asarray(ip)-target))
                    return dict(internal=ip,external=ep),dict(full=full,truth=t,**loss_ext(ep,item['weights_e'],target))
                p, loss = point_info(endpoint)
                expected=next(e['predictions'] for e in winner['events']
                              if e.get('X')==endpoint and e.get('loss')==winner['loss'])
                if p['internal']!=expected:
                    result['status']='missing'
                    result['reason']='baseline_endpoint_reply_mismatch'
                for (role, owner), arm in cf.items():
                    x = arm['search']['X'] if arm['status']=='searched' else None
                    record = dict(role=role,owner=owner,arm=arm,endpoint=x,predictions=None,
                                  losses={},scores=dict.fromkeys(METHODS),signs=dict.fromkeys(METHODS))
                    if x is not None and result['status']=='valid':
                        preds, alt=point_info(x)
                        internal_delta=score_endpoints(
                            [{'agent_id':i,'loss':None if v is None else abs(v-target)}
                             for i,v in zip(roster,p['internal'])],
                            [{'agent_id':i,'loss':None if v is None else abs(v-target)}
                             for i,v in zip(roster,preds['internal'])],owner,alpha/alpha.sum())
                        scores={m:subtract(alt[m],loss[m]) for m in (*EXT,'truth')}
                        scores.update(peer=internal_delta['peer_delta'],full=internal_delta['full_delta'])
                        record.update(predictions=preds,losses=alt,scores=scores,
                                      signs={m:sign(v) for m,v in scores.items()},reference_status=internal_delta['reason'])
                    result['arms'].append(record)
                result.update(endpoint_predictions=p,original_losses=loss,
                              achievement={m:settlement(v) for m,v in loss.items()})
    except Exception as exc:
        result.update(status='missing',reason=f'uncaught_execution_error: {exc}', traceback=traceback.format_exc())
    present={(a['role'],a['owner']) for a in result['arms']}
    for role in PARTS:
        for owner in roster:
            if (role,owner) not in present:
                result['arms'].append(dict(role=role,owner=owner,arm={'status':'missing',
                    'reason':result['reason'] or 'missing_execution_arm'},endpoint=None,predictions=None,
                    losses={},scores=dict.fromkeys(METHODS),signs=dict.fromkeys(METHODS)))
    if result['status']!='valid':
        for a in result['arms']:
            a['scores']=dict.fromkeys(METHODS)
            a['signs']=dict.fromkeys(METHODS)
    for role in PARTS:
        by_owner = {a['owner']:a for a in result['arms'] if a['role']==role}
        result['pools'][role]={m:allocate([by_owner[i]['scores'][m] for i in roster]) for m in METHODS}
    result['cost']=meter.output()
    result['elapsed']=time.perf_counter()-tic
    if nodes:
        require(sum(n.remote_samples for n in nodes.values())==sum(meter.calls.values()),
                'Actual Node API samples do not reconcile')
    return result


def compare(a,b):
    discrepancies = []
    ignore={'seconds','elapsed','setup_seconds','scoring_seconds'}
    def walk(x,y,parts):
        if type(x)!=type(y):
            discrepancies.append(['/'.join(parts),'type',str(type(x)),str(type(y))]);return
        if isinstance(x,dict):
            if set(x)-ignore != set(y)-ignore:
                discrepancies.append(['/'.join(parts),'dict_keys',sorted(set(x)-ignore),sorted(set(y)-ignore)]);return
            for k in x:
                if k not in ignore:
                    walk(x[k],y[k],parts+[k])
        elif isinstance(x,list):
            if len(x)!=len(y):
                discrepancies.append(['/'.join(parts),'length',len(x),len(y)]);return
            for idx,(u,v) in enumerate(zip(x,y)):
                walk(u,v,parts+[str(idx)])
        elif isinstance(x,float):
            as_text='/'.join(parts)
            if any(k in parts for k in ('wire','wire_X','coefficients')) or 'spec' in parts:
                ok = x==y and math.copysign(1,x)==math.copysign(1,y)
            else:
                tol=5e-10 if 'achievement' in parts and parts[-1]=='1' else (
                    1e-10 if any(k in parts for k in ('X','endpoint','direction_states','start','projection',
                                                     'supplied','represented','original','projection_distance')) else 1e-12)
                ok=abs(x-y)<=tol
            if not ok:
                discrepancies.append([as_text,'continuous',x,y])
        elif x!=y:
            discrepancies.append(['/'.join(parts),'discrete',x,y])
    walk(a,b,[])
    return discrepancies


def slug(spec):
    return f"{spec['package']}-{spec['key']}-s{spec['index']}"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','round3','round4','protocol','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    for key,val in vars(args).items():
        setattr(args,key,val.resolve())
    sys.path.insert(0,str(args.experiment))
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root=args.output
    root.mkdir(parents=True,exist_ok=False)
    specs=make_specs(args,root)
    for name in ('primary','replay','attempts'):
        (root/name).mkdir()
    total=Counter()
    replay_report = []
    runtime=time.perf_counter()
    for phase, jobs in [('primary',specs),('replay',[z for z in specs if z['replay']])]:
        for start in jobs:
            stem=slug(start)
            marker=root/'attempts'/f'{phase}-{stem}.json'
            js(marker,dict(spec=start['id'],phase=phase,ceiling=start['ceiling'],timestamp=time.time()))
            row=run_case(start)
            write_run(root/phase/(stem+'.json.gz'),row)
            total.update(row['cost']['actual'])
            require(sum(total.values())<=TOTAL,'Authorized ceiling exceeded')
            if phase=='replay':
                first=zipped(root/'primary'/(stem+'.json.gz'))
                mismatch=compare(first,row)
                replay_report.append(dict(id=start['id'],valid_delivery=row['status']=='valid',
                                          equivalent=not mismatch,discrepancies=mismatch,
                                          actual_model_points=sum(row['cost']['actual'].values())))
            print(phase,stem,row['status'],sum(row['cost']['actual'].values()),flush=True)
    js(root/'replay-verification.json',replay_report)
    js(root/'execution-receipt.json',dict(primary=len(specs),replays=8,actual_counts=dict(total),
        model_points=sum(total.values()),elapsed_seconds=time.perf_counter()-runtime,
        additional_attempts=0,training_calls=0,replay_discrepancy_runs=sum(not z['equivalent'] for z in replay_report)))


if __name__=='__main__':
    main()
