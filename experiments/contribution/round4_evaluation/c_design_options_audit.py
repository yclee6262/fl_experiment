"""Audit saved inputs and calculate C design ceilings without running experiments."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from archived_paths import local_path

import numpy as np
import pandas as pd


GROUP = ['dimension', 'rho', 'seed']
KEY = ['package', 'key']
OPTIONS = {'A': [2], 'B': [2, 10], 'C': [2, 5, 10]}
PANEL_CAP = 200
NEW_STARTS = 4


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ids(value):
    return tuple(int(i) for i in str(value).split(',')) if pd.notna(value) and str(value) else ()


def read_json(path):
    return json.loads(path.read_text())


def read_gzip_json(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def bytes_mib(n):
    return n / (1024 * 1024)


class Inputs:
    def __init__(self):
        self.fingerprints = {}

    def record(self, path):
        path = Path(path).resolve(strict=True)
        key = str(path)
        if key not in self.fingerprints:
            self.fingerprints[key] = digest(path)
        return self.fingerprints[key]

    def csv(self, path):
        self.record(path)
        return pd.read_csv(path, float_precision='round_trip', low_memory=False)

    def json(self, path):
        self.record(path)
        return read_json(path)


def inspect_start(case, archive, manifests, experiment, sources):
    identity = f'{case.package}/{case.key}'
    archived_sha = sources.record(archive)
    require(archived_sha == manifests[case.package]['outputs'][case.key],
            f'{identity}: saved formal artifact differs from registered SHA')
    obj = read_gzip_json(archive)
    start = obj['original_start']
    roster, anchors = obj['roster'], np.asarray(obj['anchors'])
    represented = np.asarray(start['represented'])
    point = np.asarray(start['original'])
    branch = obj['replay']
    observed = obj['original']
    roles = {r['owner']:r['roles'] for r in obj['roles']}
    require(obj['key'] == case.key and obj['target'] == case.target and obj['rho'] == case.rho and
            obj['dimension'] == case.dimension and tuple(roster) == ids(case.roster),
            f'{identity}: original role study identity mismatch')
    require(anchors.shape == (case.K, case.dimension) and np.isfinite(anchors).all() and
            np.max(np.abs(anchors)) <= 1 + 1e-8, f'{identity}: anchor shape or box bounds')
    require(np.allclose(obj['alpha'], np.full(case.K, 1/case.K), atol=1e-14, rtol=0),
            f'{identity}: saved search objective not uniform')
    require(all(len(x) == case.dimension and np.isfinite(x).all() for x in (point, represented, obj['endpoint'])) and
            max(abs(represented)) <= 1 + 1e-8 and start['projection_kind'] == 'unchanged' and
            np.allclose(represented, point, atol=1e-8, rtol=0), f'{identity}: original start not reconstructible')
    require(branch['panel_budget'] == PANEL_CAP and observed['panel_budget'] == 2*PANEL_CAP and
            observed['per_engine_budget'] == PANEL_CAP and
            all(obj['replay_checks'].values()) and obj['fresh_original_matches_trace'],
            f'{identity}: original delivery or replay invalid')
    require(set(roles) == set(roster), f'{identity}: owner identities differ')
    for label in ('anchor', 'model'):
        require(all(roles[i][label]['panel_cap'] == PANEL_CAP for i in roster),
                f'{identity}: saved A/M panel ceilings differ')
    ck = (experiment / case.checkpoint).resolve()
    require(str(ck) == str(local_path(obj['model'], experiment).resolve()), f'{identity}: checkpoint path mismatch')
    trace = local_path(obj['trace'], experiment)
    return dict(package=case.package, key=case.key, seed=case.seed, dimension=case.dimension,
                rho=case.rho, target=case.target, K=case.K, H=case.H, checkpoint=str(ck),
                anchor_sha256=sha256(np.asarray(anchors, dtype='<f8').tobytes()).hexdigest(),
                start_sha256=sha256(np.asarray(point, dtype='<f8').tobytes()).hexdigest(),
                original_start=json.dumps(point.tolist(), separators=(',', ':')),
                saved_coefficients=json.dumps(start['coefficients'], separators=(',', ':')),
                chosen_engine=obj['engine'], saved_start_rank=start['rank'],
                affine_anchor_rank=int(np.linalg.matrix_rank(anchors[1:] - anchors[:1])),
                starts_at_mean=bool(np.allclose(point, anchors.mean(0), atol=1e-8, rtol=0)),
                archived_valid_A=sum(r['anchor']['status']=='valid' for r in roles.values()),
                archived_valid_M=sum(r['model']['status']=='valid' for r in roles.values()),
                formal_case_sha256=archived_sha, archive_bytes=archive.stat().st_size,
                original_trace=str(trace), trace_exists=trace.is_file(),
                trace_bytes=trace.stat().st_size if trace.is_file() else 0)


def audit(args):
    source = Inputs()
    i2 = args.round3 / 'results/I2-external-evaluator-supplement'
    formal = args.experiment / 'outputs/round2_whole_task_roles/formal_v1'
    candidates = source.csv(i2 / 'case-inventory.csv')
    prov = source.json(i2 / 'input-provenance.json')['hashes']
    weights = source.csv(i2 / 'weights.csv').query("judge=='E'")
    blind = source.csv(i2 / 'blind-predictions.csv')
    prov = {str(local_path(k, args.experiment)): v for k, v in prov.items()
            if k.endswith('models.pt')}
    providers = source.csv(i2 / 'provider-inventory.csv')
    baseline = source.csv(args.round4 / 'results/B01-B04/deliveries.csv')
    arms = source.csv(args.round4 / 'results/B01-B04/role-arms.csv')
    old = source.csv(args.round4 / 'results/C-design/prospective-selected.csv')
    case_timing = source.csv(formal / 'analysis/cases.csv').set_index(KEY, verify_integrity=True)
    manifests = {p:source.json(formal / p / 'manifest.json') for p in ('E1', 'E2')}
    protocol = source.json(args.experiment / 'experiments/contribution/whole_task_roles/formal/protocol.json')
    require(protocol['budget'] == {'delivery':400, 'branch':200, 'direction_rounds':30, 'cache':False},
            'Registered 400/200/30 protocol changed')
    require(len(candidates) == 360 and not candidates.duplicated(KEY).any(), 'Inventory dimensions changed')
    require(not weights.duplicated(KEY+['agent_id']).any() and
            not blind.duplicated(['checkpoint','agent_id','blind_index']).any(), 'Duplicate blind or weight keys')
    base_count = arms.groupby(KEY+['role']).size().unstack().fillna(0)
    base_keys = set(map(tuple, baseline[KEY].to_numpy()))
    panel_eligibility = providers[providers.member_kind.eq('outside')].groupby(KEY).agent_id.apply(set)
    w_index = weights.set_index(KEY).sort_index()
    blind_groups = {cp:g for cp,g in blind.groupby('checkpoint')}
    frozen_cp = {}
    blocks, all_records = [], []
    for (d,r,seed), group in candidates.groupby(GROUP, sort=True):
        require(len(group) == 2 and group.package.nunique() == 2 and set(group.target) == {0.,.5},
                f'{d,r,seed}: E1/E2 pairing changed')
        require(all(group[k].nunique(dropna=False) == 1 for k in ('key','checkpoint','K','H','roster','outside')),
                f'{d,r,seed}: matched input or panel differs')
        row = group.iloc[0]
        outside, roster = ids(row.outside), ids(row.roster)
        require(len(outside)==row.H and len(set(outside)) == row.H and len(roster)==row.K and
                len(set(roster))==row.K and not set(outside)&set(roster), f'{d,r,seed}: roster overlap or invalid cardinality')
        eligible = len(outside)>0
        meta = dict(dimension=d, rho=r, seed=seed, K=row.K, H=row.H, eligible=eligible,
                    exclusion='' if eligible else 'no_qualified_unselected_provider_in_both_targets')
        blocks.append(meta)
        paired = []
        for case in group.itertuples(index=False):
            key = (case.package, case.key)
            side = inspect_start(case, formal / case.package / (case.key+'.json.gz'), manifests, args.experiment, source)
            timing = case_timing.loc[key]
            side.update(meta)
            side.update({v:float(timing[v]) for v in ('original_seconds','role_am_seconds',
                         'role_am_scoring_seconds','replay_seconds')})
            side['historical_core_seconds'] = sum(side[k] for k in
                ('original_seconds','role_am_seconds','role_am_scoring_seconds'))
            require(side['trace_exists'], f'{key}: original trace reference not present')
            cp = side['checkpoint']
            if cp not in frozen_cp:
                frozen_cp[cp] = source.record(cp)
                if cp in prov:
                    require(frozen_cp[cp] == prov[cp], f'{key}: historical checkpoint SHA differs')
            side['model_sha256'] = frozen_cp[cp]
            side['checkpoint_hash_in_I2'] = cp in prov
            side['external_panel_ids'] = ','.join(map(str,outside))
            side['saved_roster_ids'] = ','.join(map(str,roster))
            side['external_valid_A'], side['external_valid_M'] = (0,0)
            side['E_fit_key'] = ''
            side['blind_rows_per_member'] = 0
            if eligible:
                require(cp in prov and key in base_keys and outside and panel_eligibility.loc[key] == set(outside),
                        f'{key}: matched outside credentials or frozen delivery unavailable')
                e = w_index.loc[key].sort_values('agent_id')
                require(set(e.agent_id) == set(outside) and e.checkpoint.eq(case.checkpoint).all() and
                        np.isfinite(e.weight).all() and e.weight.ge(0).all() and abs(e.weight.sum()-1)<1e-12 and
                        e.fit_key.nunique()==1, f'{key}: frozen External-E mismatch')
                b = blind_groups[case.checkpoint]
                y = b[b.agent_id.isin(outside)]
                require(np.isfinite(y[['y','prediction']]).all().all(), f'{key}: invalid blind record')
                grid = y.pivot(index='blind_index',columns='agent_id',values='y')
                require(len(grid)>0 and grid.shape[1]==case.H and grid.notna().all().all() and
                        np.all(grid.to_numpy() == grid.to_numpy()[:,:1]), f'{key}: common labels/grid mismatch')
                side['blind_rows_per_member'] = len(grid)
                side['E_fit_key'] = str(e.fit_key.iloc[0])
                side['E_weight_sha256'] = sha256(np.asarray(e.weight, dtype='<f8').tobytes()).hexdigest()
                side['external_valid_A'] = int(base_count.loc[key,'A'])
                side['external_valid_M'] = int(base_count.loc[key,'M'])
                require(side['archived_valid_A']==side['external_valid_A']==case.A_valid and
                        side['archived_valid_M']==side['external_valid_M']==case.M_valid,
                        f'{key}: frozen A/M coverage differs')
            paired.append(side)
        require(paired[0]['model_sha256']==paired[1]['model_sha256'], f'{d,r,seed}: checkpoint changes by target')
        if eligible:
            require(paired[0]['E_fit_key']==paired[1]['E_fit_key'] and
                    paired[0]['E_weight_sha256']==paired[1]['E_weight_sha256'],
                    f'{d,r,seed}: frozen E fit/weights change by target')
        all_records.extend(paired)
    population = pd.DataFrame(blocks)
    records = pd.DataFrame(all_records)
    for identity, expected in {('E1',360//2),('E2',360//2)}:
        require(records.package.eq(identity).sum()==expected, 'Formal deliveries missing')
    fixed = old[['rho','seed']].drop_duplicates()
    require(len(fixed)==fixed.seed.nunique()==10, 'Original A sample changed')
    selected = records.merge(fixed, on=['rho','seed'], how='inner', validate='many_to_one')
    require(len(selected)==60 and selected.eligible.all(), 'Original D=2 candidates fail matching at D=5 or D=10')
    require(set(selected[selected.dimension.eq(2)][KEY].itertuples(index=False,name=None))==
            set(old[KEY].itertuples(index=False,name=None)), 'Original D=2 design was modified')
    return source, population, records, selected


def budget(selected):
    q = selected.copy()
    k, h = q.K, q.H
    q['added_starts'] = NEW_STARTS
    q['new_A_arms'] = NEW_STARTS*k
    q['new_M_arms'] = NEW_STARTS*k
    q['new_deliveries_max'] = NEW_STARTS * 2*PANEL_CAP*k
    q['new_A_search_max'] = NEW_STARTS * PANEL_CAP*k*k
    q['new_M_search_max'] = NEW_STARTS * PANEL_CAP*k*(k-1)
    q['external_score_max'] = NEW_STARTS*h*(1+2*k)
    q['internal_score_max'] = NEW_STARTS*k*(1+2*k)
    q['truth_unique_role_endpoint_max'] = NEW_STARTS*(1+2*k)
    q['network_model_point_ceiling'] = q[['new_deliveries_max','new_A_search_max','new_M_search_max',
                                         'external_score_max','internal_score_max']].sum(axis=1)
    q['all_winner_replay_max'] = NEW_STARTS * PANEL_CAP*k
    q['one_winner_replay_max'] = PANEL_CAP*k
    q['all_dual_delivery_replay_max'] = q.new_deliveries_max
    q['all_end_to_end_replay_max'] = q.network_model_point_ceiling
    q['panel_event_ceiling'] = NEW_STARTS*PANEL_CAP*(2+2*k)
    q['original_archive_plus_trace_sample_mib'] = bytes_mib(NEW_STARTS*(q.archive_bytes+q.trace_bytes))
    # Upper planning allocation for event JSON and endpoint-scoring sidecars.
    q['trace_event_allowance_mib'] = bytes_mib(2048*q.panel_event_ceiling+
                                            256*(q.external_score_max+q.internal_score_max))
    q['historical_core_time_reference_seconds'] = NEW_STARTS*q.historical_core_seconds
    q['historical_all_winner_replay_time_reference_seconds'] = NEW_STARTS*q.replay_seconds
    q['replay_sample_start_index'] = [1+int(sha256(f'R4-C-replay-v1|{d}|{r:.1f}|{s}|{t:g}'.encode()).hexdigest(),16)%4
                                      for d,r,s,t in q[['dimension','rho','seed','target']].itertuples(index=False,name=None)]
    q['replay_pipeline_case_order'] = [sha256(f'R4-C-replay-audit-v1|{d}|{r:.1f}|{s}|{t:g}'.encode()).hexdigest()
                                         for d,r,s,t in q[['dimension','rho','seed','target']].itertuples(index=False,name=None)]
    q['sampled_full_pipeline_case'] = q.groupby(['dimension','rho','target']).replay_pipeline_case_order.transform('min').eq(q.replay_pipeline_case_order)
    q['sampled_full_pipeline_replay_max'] = np.where(q.sampled_full_pipeline_case, q.network_model_point_ceiling/NEW_STARTS,0).astype(int)
    return q


def aggregate(q):
    fields = ['added_starts','new_A_arms','new_M_arms','external_valid_A','external_valid_M',
              'new_deliveries_max','new_A_search_max','new_M_search_max','external_score_max','internal_score_max',
              'truth_unique_role_endpoint_max','network_model_point_ceiling','all_winner_replay_max',
              'one_winner_replay_max','all_dual_delivery_replay_max','all_end_to_end_replay_max',
              'sampled_full_pipeline_replay_max','panel_event_ceiling','original_archive_plus_trace_sample_mib',
              'trace_event_allowance_mib','historical_core_time_reference_seconds',
              'historical_all_winner_replay_time_reference_seconds']
    totals = {k:float(q[k].sum()) for k in fields}
    for key in fields[:-4]:
        totals[key]=int(totals[key])
    core = totals['network_model_point_ceiling']
    return dict(seed_labels=q.seed.nunique(), dimension_seed_conditions=len(q)//2, case_configurations=len(q),
                baseline_complete_dual=int(((q.external_valid_A==q.K)&(q.external_valid_M==q.K)).sum()),
                maximum_one_start_pairs=10*len(q), one_winner_replay_total=core+totals['one_winner_replay_max'],
                all_winner_replay_total=core+totals['all_winner_replay_max'],
                all_dual_delivery_replay_total=core+totals['all_dual_delivery_replay_max'],
                sampled_full_pipeline_replay_total=core+totals['sampled_full_pipeline_replay_max'],
                all_end_to_end_replay_total=core+totals['all_end_to_end_replay_max'], **totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('experiment','round3','round4','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source,population,cases,selected = audit(args)
    q = budget(selected)
    summary = pd.DataFrame([dict(option=opt,dimensions=','.join(map(str, dims)),**aggregate(q[q.dimension.isin(dims)]))
                           for opt,dims in OPTIONS.items()])
    require(summary.loc[0,'network_model_point_ceiling']==345520 and
            summary.loc[0,'all_winner_replay_total']==393520, 'Original ceilings changed')
    dim = pd.DataFrame([dict(dimension=d,**aggregate(g)) for d,g in q.groupby('dimension')])
    cell = pd.DataFrame([dict(dimension=d,rho=r,target=t,**aggregate(g))
                         for (d,r,t),g in q.groupby(['dimension','rho','target'])])
    pop = population.groupby(['dimension','rho'],as_index=False).agg(
        paired_seeds=('seed','size'), eligible_seeds=('eligible','sum'),
        K_min=('K','min'),K_max=('K','max'),H_min_including_missing=('H','min'),H_max=('H','max'))
    pos = population.query('eligible').groupby(['dimension','rho']).H.min().rename('H_min_eligible')
    pop = pop.merge(pos.reset_index(),on=['dimension','rho'])
    files = {'eligibility-by-stratum':pop,'inventory-by-seed':population,'archived-case-audit':cases,
             'matched-plan-cases':q,'cost-by-option':summary,'cost-by-dimension':dim,'cost-by-cell':cell}
    for name,df in files.items():
        df.to_csv(args.output / (name+'.csv'),index=False)
    receipt=dict(audit_script_sha256=digest(Path(__file__)), preserved_artifact_count=len(source.fingerprints),
                 model_forward_queries=0,new_searches=0,training_runs=0,weight_refits=0,
                 unique_checkpoint_paths=cases.checkpoint.nunique(),original_starts_verified=len(cases),
                 frozen_weight_paired_cases=int(cases.eligible.sum()),all_selected_archives_complete=bool(
                     ((q.external_valid_A==q.K)&(q.external_valid_M==q.K)).all()), inputs=source.fingerprints)
    (args.output/'verification.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
