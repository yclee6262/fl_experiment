"""Inventory saved rows and tensor paths. This does not score or load any model."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

def records(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source, delimiter='\t' if path.suffix == '.tsv' else ','))

def case(row):
    return row['package'], row['key']

def arm(row):
    return *case(row), row['role'], row['owner']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    ext = args.results/'I2-external-evaluator-supplement'
    i7 = args.results/'I7-integration'
    cases = {case(row): row for row in records(ext/'case-inventory.csv')}
    model_points = defaultdict(set)
    predicted = defaultdict(set)
    for row in records(ext/'endpoint-predictions.csv'):
        assert row['agent_id'] not in predicted[arm(row)]
        predicted[arm(row)].add(row['agent_id'])
        model_points[case(row)].add(row['agent_id'])
    weights = defaultdict(set)
    for row in records(ext/'weights.csv'):
        if row['judge'] == 'E':
            weights[case(row)].add(row['agent_id'])
    score_rows = records(ext/'base-arms.csv')
    both = Counter()
    discrepancy = Counter()
    for row in score_rows:
        key = arm(row)
        if key in predicted:
            if not row['origin_wire'] or not row['removed_wire']:
                discrepancy['missing wire'] += 1
            if len(predicted[key]) == int(cases[case(row)]['H']):
                both[row['role']] += 1
            else:
                discrepancy['incomplete prediction panel'] += 1
            if predicted[key] != weights[case(row)]:
                discrepancy['E weight ID mismatch'] += 1
    assert set(predicted) <= {arm(row) for row in score_rows}
    endpoints = records(i7/'endpoint-achievement.csv')
    missing = [{k: row[k] for k in ('package','key','dimension','rho','target','K','full_panel_error',
                                   'truth_error','full_panel_psi','truth_psi')}
               for row in endpoints if row['package'] in ('E1','E2') and not int(row['outside_N'])]
    cohorts = records(args.results/'A03-case-inventory.tsv')
    v4 = args.experiment/'outputs/round2_whole_task_roles/formal_v1'
    case_counts = {g: len(list((v4/g).glob('*.json.gz'))) for g in ('E1','E2','E3','E4','E5')}
    spec = next((v4/'E1').glob('*.json.gz'))
    with gzip.open(spec,'rt') as file:
        specimen_keys = sorted(json.load(file))
    analysis = v4/'analysis'
    run_rows = records(analysis/'cases.csv')
    # Timing observed previously; this script performs no timing experiments.
    historical = {}
    for group in ('E1','E2','E3'):
        rows = [x for x in run_rows if x['package']==group]
        historical[group] = {
            'original_calls': sum(int(x['original_calls']) for x in rows),
            'A_M_calls': sum(int(x['role_am_calls']) for x in rows),
            'A_M_original_recorded_seconds': round(sum(float(x['original_seconds']) + float(x['role_am_seconds']) for x in rows),2)
        }
    ranks=records(args.results/'R2-anchor-supplement/anchor-scores.csv')
    data={
        'external_case_counts': dict(Counter(k[0] for k in model_points)),
        'complete_external_arms_by_role': dict(both),
        'complete_external_cases_by_role': {role: sum(
            len([owner for pkg,key,which,owner in predicted if (pkg,key)==c and which==role])==int(cases[c]['K'])
            for c in model_points) for role in both},
        'field_join_discrepancies':dict(discrepancy),
        'external_case_checkpoints': len({r['checkpoint'] for r in cases.values() if int(r['H'])}),
        'external_case_size_range':[min(int(cases[k]['H']) for k in model_points),max(int(cases[k]['H']) for k in model_points)],
        'eligible_models_pt_paths_present':sum((args.experiment/p).is_file() for p in {r['checkpoint'] for r in cases.values() if int(r['H'])}),
        'E1_E2_without_external':missing,
        'E3_total':sum(r['package']=='E3' for r in cohorts),
        'E3_with_qualified_unselected_ids':sum(r['package']=='E3' and r['unselected_qualified_ids'] not in ('','[]','N/A') for r in cohorts),
        'E3_quality_statuses':dict(Counter(r['qualification_status'] for r in cohorts if r['package']=='E3')),
        'raw_case_archive_counts': case_counts,
        'E1_specimen_keys': specimen_keys,
        'anchor_support_cells': [{'package':p,'D':d,'geometry':g,'n':n} for (p,d,g),n in sorted(
            Counter((r['package'],r['dimension'],r['geometry']) for r in ranks).items())],
        'historical_local_timing': historical,
    }
    print(json.dumps(data,indent=2))

if __name__=='__main__':
    main()
