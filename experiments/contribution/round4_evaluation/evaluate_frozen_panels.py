"""R4-B01–B04: compare scoring on frozen E1/E2 predictions without model calls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CASE = ['package', 'key']
ARM = CASE + ['role', 'owner']
META = CASE + ['seed', 'target', 'dimension', 'rho', 'H', 'K']
EXTERNAL = ['U', 'E', 'U-Pred', 'E-Pred']
SCORES = EXTERNAL + ['peer', 'full', 'truth']
ACHIEVEMENT = EXTERNAL + ['full', 'truth']
CONTRASTS = {
    'A: U-Pred minus U': ('U-Pred', 'U'),
    'B: E-Pred minus E': ('E-Pred', 'E'),
    'C: E minus U': ('E', 'U'),
    'D: E-Pred minus U-Pred': ('E-Pred', 'U-Pred'),
}
TAU = 1e-10
NEAR = 1e-7
TIE = 1e-12
CAP = 500
SEEDS = np.arange(30000, 30030)
BOOT_SEED = 20261211
BOOT_N = 10000
BOOT = np.random.default_rng(BOOT_SEED).multinomial(
    len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=BOOT_N
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sign(values):
    values = np.asarray(values)
    return (values > TAU).astype(int) - (values < -TAU).astype(int)


def allocate(scores):
    positive = np.where(scores > TAU, scores, 0.)
    return np.r_[positive / positive.sum(), 0.] if positive.any() else np.r_[positive, 1.]


def tv(a, b):
    return float(np.abs(a - b).sum() / 2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(args):
    i2 = args.round3 / 'results/I2-external-evaluator-supplement'
    i7 = args.round3 / 'results/I7-integration'
    paths = {n: i2 / f'{n}.csv' for n in (
        'case-inventory', 'base-arms', 'endpoint-predictions', 'weights',
        'host-observables-arms', 'metrics', 'dual-pools',
    )}
    paths['endpoint-achievement'] = i7 / 'endpoint-achievement.csv'
    paths['achievement-by-condition'] = i7 / 'achievement-by-condition.csv'
    paths['formal-arms'] = args.formal / 'analysis/arms.csv'
    audit = {'inputs': {str(p.resolve()): digest(p) for p in paths.values()},
             'formal_case_sha256': {}, 'max_rebuild_error': {}, 'scopes': {},
             'script_sha256': digest(Path(__file__)), 'model_calls': 0, 'searches': 0, 'training_runs': 0,
             'bootstrap_seed': BOOT_SEED, 'bootstrap_n': BOOT_N}
    tables = {n: pd.read_csv(p, float_precision='round_trip', low_memory=False)
              for n, p in paths.items()}
    return tables, audit


def equal(actual, recorded, label, audit, atol=1e-12):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(recorded))))
    previous = audit['max_rebuild_error'].get(label, 0.)
    audit['max_rebuild_error'][label] = max(previous, error)
    require(error <= atol, f'{label}: discrepancy {error:.6g} exceeds {atol:g}')


def true_delivery(path, saved, audit):
    sha = digest(path)
    require(sha == saved.delivery_sha256, f'{path}: formal file hash changed')
    audit['formal_case_sha256'][str(path.resolve())] = sha
    with gzip.open(path, mode='rt') as stream:
        case = json.load(stream)
    require(case['target'] == saved.target and case['roster'] == ids(saved.roster),
            f'{path}: formal case differs from I7')
    point = np.asarray(case['endpoint'], dtype=float)
    require(point.shape == (saved.dimension,) and np.isfinite(point).all(),
            f'{path}: malformed saved delivery')
    truth_y = float(point.sum() + (point[:-1] * point[1:]).sum())
    full_error = np.asarray(case['alpha']) @ [p['loss'] for p in case['original_evaluation']]
    return truth_y, full_error


def ids(cell):
    return [int(x) for x in str(cell).split(',')]


def reconstruct(args, t, audit):
    case_inv = t['case-inventory'].set_index(CASE, verify_integrity=True).sort_index()
    i7 = t['endpoint-achievement'].set_index(CASE, verify_integrity=True)
    archived = t['host-observables-arms'].set_index(ARM, verify_integrity=True).sort_index()
    weights = t['weights'].set_index(CASE + ['judge', 'agent_id'], verify_integrity=True).sort_index()
    base = t['base-arms'].set_index(ARM, verify_integrity=True).sort_index()
    preds = t['endpoint-predictions'].set_index(ARM + ['agent_id'], verify_integrity=True).sort_index()
    require(len(case_inv) == 360 and len(preds) == 34743, 'I2 counts differ from inventory')
    keys = set(preds.index.droplevel('agent_id'))
    require(set(archived.index) == keys and keys <= set(base.index),
            'I2 score and prediction keys differ')
    require({arm[:2] for arm in set(base.index) - keys} == set(case_inv.query('H == 0').index),
            'Unscored reference arms outside the no-panel deliveries')
    formal = t['formal-arms'].query("package in ['E1', 'E2'] and role in ['anchor', 'model']").copy()
    formal['role'] = formal.role.map({'anchor': 'A', 'model': 'M'})
    formal = formal.set_index(ARM, verify_integrity=True).sort_index()
    arms, deliveries, coverage = [], [], []
    for (pkg, key), case in case_inv.iterrows():
        pair = (pkg, key)
        metadata = dict(zip(META, (pkg, key, int(case.seed), case.target, int(case.dimension),
                                  case.rho, int(case.H), int(case.K))))
        saved = i7.loc[pair]
        roster = ids(case.roster)
        require(roster == ids(saved.roster) and case.H == saved.outside_N and
                case.target == saved.target and case.dimension == saved.dimension and
                case.rho == saved.rho and case.K == saved.K, f'{pair}: I2/I7 metadata')
        if not case.H:
            require(pair not in preds.index.droplevel(['role', 'owner', 'agent_id']),
                    f'{pair}: unexpected panel predictions')
            coverage.append(dict(**metadata, status='no_eligible_external_panel',
                                 role='', owner='', reason='H=0'))
            continue
        panel = ids(case.outside)
        require(len(set(panel)) == case.H and not set(panel) & set(roster), f'{pair}: panel IDs')
        fitted = weights.loc[(pkg, key, 'E')].loc[panel]
        require(set(weights.loc[(pkg, key, 'E')].index) == set(panel) and
                fitted.checkpoint.eq(case.checkpoint).all() and fitted.fit_key.nunique() == 1,
                f'{pair}: E panel, fit key or checkpoint mismatch')
        e = fitted.weight.to_numpy()
        require(np.isfinite(e).all() and (e >= 0).all() and abs(e.sum() - 1) <= 1e-12,
                f'{pair}: invalid saved E weights')
        u = np.full(case.H, 1 / case.H)
        equal(weights.loc[(pkg, key, 'U')].loc[panel].weight, u, 'saved_U_weight', audit)
        scores = base.loc[pair].sort_index()
        scores_ref = archived.loc[pair].loc[scores.index]
        per_case = preds.loc[pair]
        observed_panels = per_case.reset_index().groupby(['role', 'owner']).agent_id.agg(set)
        require(all(members == set(panel) for members in observed_panels), f'{pair}: arm panel IDs')
        original = per_case.original.unstack().loc[scores.index, panel].to_numpy()
        removed = per_case.removed.unstack().loc[scores.index, panel].to_numpy()
        require(np.isfinite(original).all() and np.isfinite(removed).all(), f'{pair}: nonfinite forecasts')
        equal(original, original[0], 'frozen_original_prediction_by_arm', audit, atol=0.)
        require(scores.origin_wire.nunique() == 1 and scores.removed_wire.notna().all(),
                f'{pair}: endpoint wire missing or inconsistent')
        truth_y, full_error = true_delivery(args.formal / pkg / (key + '.json.gz'), saved, audit)
        signed_truth = truth_y - case.target
        equal(abs(signed_truth), saved.truth_error, 'frozen_true_delivery', audit)
        equal(full_error, saved.full_panel_error, 'frozen_full_delivery', audit)
        formal_rows = formal.loc[pair].loc[scores.index]
        require(formal_rows.status.eq('valid').all() and
                all(i in roster for i in scores.index.get_level_values('owner')),
                f'{pair}: archived arm not valid or unknown owner')
        equal(formal_rows.peer, scores.peer, 'frozen_peer_score', audit)
        equal(formal_rows.full, scores.full, 'frozen_full_score', audit)
        equal(formal_rows.true_error - formal_rows.original_true_error, scores.truth,
              'frozen_truth_score', audit)
        signed_original = original - case.target
        signed_removed = removed - case.target
        y0 = {'full': saved.full_panel_error, 'truth': saved.truth_error}
        y1 = {}
        for name, w in [('U', u), ('E', e)]:
            pred = name + '-Pred'
            y0[name] = float(np.abs(signed_original[0]) @ w)
            y0[pred] = float(abs(signed_original[0] @ w))
            y1[name] = np.abs(signed_removed) @ w
            y1[pred] = np.abs(signed_removed @ w)
            require(y0[name] + TIE >= y0[pred] and np.all(y1[name] + TIE >= y1[pred]),
                    f'{pair}: triangle inequality violated')
            equal(y1[name] - y0[name], scores_ref[f'score_{name}'], f'frozen_{name}_score', audit)
            equal((y1[pred] - y0[pred]) - (y1[name] - y0[name]),
                  (y0[name] - y0[pred]) - (y1[name] - y1[pred]),
                  f'{name}_Jensen_identity', audit)
        equal(y1['U'] - y0['U'], scores.saved_external, 'frozen_External_U_reference', audit)
        equal(y0['U'], saved.external_u_error, 'frozen_External_U_delivery', audit)
        for name, field in [('U', 'external_u'), ('full', 'full_panel'), ('truth', 'truth')]:
            equal(np.exp(-y0[name] / .05), getattr(saved, field + '_psi'), f'frozen_psi_{name}', audit)
        residuals = original[0] - truth_y
        deliveries.append(dict(**metadata, delivery_sha256=saved.delivery_sha256, origin_wire=scores.origin_wire.iloc[0],
                               truth_signed=signed_truth, forecast_sd=float(np.std(original[0])),
                               avg_model_bias_U=float(residuals @ u), avg_model_bias_E=float(residuals @ e),
                               same_bias_direction=bool(np.all(residuals >= 0) or np.all(residuals <= 0)),
                               E_fallback=str(fitted.ensemble_fit_fallback.fillna('').iloc[0]),
                               **y0))
        for (role, owner), old in scores.iterrows():
            row = dict(**metadata, role=role, owner=int(owner), origin_wire=old.origin_wire,
                       removed_wire=old.removed_wire, truth=old.truth, peer=old.peer, full=old.full)
            for method in EXTERNAL:
                after = float(y1[method][scores.index.get_loc((role, owner))])
                row.update({method: after - y0[method], f'{method}_original': y0[method],
                            f'{method}_removed': after})
            for method in ('U', 'E'):
                pred = method + '-Pred'
                g0 = row[f'{method}_original'] - row[f'{pred}_original']
                g1 = row[f'{method}_removed'] - row[f'{pred}_removed']
                row.update({f'{method}_G_original': g0, f'{method}_G_removed': g1,
                            f'{method}_G_delta': g0 - g1})
            arms.append(row)
        for role in ('A', 'M'):
            present = set(scores.loc[role].index) if role in scores.index.get_level_values('role') else set()
            for owner in sorted(set(roster) - present):
                row = formal.loc[pair + (role, owner)]
                coverage.append(dict(**metadata, status='missing_or_invalid_arm',
                                     role=role, owner=owner, reason=row.reason))
    return pd.DataFrame(arms), pd.DataFrame(deliveries), pd.DataFrame(coverage)


def pool_data(arms):
    pools, combined, allocations = [], [], []
    for _, group in arms.groupby(CASE):
        pool_vectors = {}
        for role, data in group.groupby('role'):
            data = data.sort_values('owner')
            if len(data) != data.K.iloc[0]:
                continue
            meta = data.iloc[0][META].to_dict()
            pool_vectors[role] = {m: allocate(data[m].to_numpy()) for m in SCORES}
            truth = pool_vectors[role]['truth']
            truth_sign = sign(data.truth)
            for method, a in pool_vectors[role].items():
                owners = data.owner.astype(str).tolist() + ['reserve']
                allocations.extend(dict(**meta, role=role, method=method, owner=owner, share=share)
                                   for owner, share in zip(owners, a))
                pools.append(dict(**meta, role=role, method=method, tv=tv(a, truth),
                                  tv_from_U=tv(a, pool_vectors[role]['U']), reserve=a[-1],
                                  false_positive_share=a[:-1][truth_sign < 0].sum(),
                                  winners=int((a[:-1] > 0).sum())))
        if len(pool_vectors) == 2:
            a, m = pool_vectors['A'], pool_vectors['M']
            require(list(group.query("role == 'A'").sort_values('owner').owner) ==
                    list(group.query("role == 'M'").sort_values('owner').owner), 'A/M rosters differ')
            for method in SCORES:
                da, dm = tv(a[method], a['truth']), tv(m[method], m['truth'])
                ca = (a[method] + m[method]) / 2
                truth = (a['truth'] + m['truth']) / 2
                combined.append(dict(**meta, method=method, tv=tv(ca, truth),
                                     tv_from_U=tv(ca, (a['U'] + m['U']) / 2),
                                     role_labeled_tv=(da + dm) / 2, anchor_tv=da, model_tv=dm,
                                     joint_at_20_vs_truth=float(max(da, dm) <= .2),
                                     combined_at_20_vs_truth=float(tv(ca, truth) <= .2),
                                     both_reserved=float(a[method][-1] == m[method][-1] == 1)))
    return pd.DataFrame(pools), pd.DataFrame(combined), pd.DataFrame(allocations)


def fold(seed, values, denominator=None, root=False):
    """Estimate an observation-weighted metric under a common seed bootstrap."""
    values = np.asarray(values, dtype=float)
    denominator = np.ones(len(values)) if denominator is None else np.asarray(denominator)
    aggregates = pd.DataFrame({'seed': seed, 'num': values, 'den': denominator})
    counts = aggregates.groupby('seed')[['num', 'den']].sum().reindex(SEEDS, fill_value=0).to_numpy()
    sums = counts.sum(axis=0)
    simulated = BOOT @ counts
    ratio = np.divide(simulated[:, 0], simulated[:, 1], out=np.full(BOOT_N, np.nan),
                      where=simulated[:, 1] > 0)
    point = sums[0] / sums[1] if sums[1] else np.nan
    return (np.sqrt(point), np.sqrt(ratio)) if root else (point, ratio)


def interval(sample):
    finite = sample[np.isfinite(sample)]
    return tuple(np.quantile(finite, [.025, .975])) if len(finite) else (np.nan, np.nan)


def summary_metrics(data, specs):
    return {name: fold(data.seed.to_numpy(), *args) for name, args in specs.items()}


def estimates(metrics):
    result = {}
    for key, (point, samples) in metrics.items():
        result[key] = point
        result[key + '_lo'], result[key + '_hi'] = interval(samples)
    return result


def paired(rows, left, right, left_metrics, right_metrics, context):
    for metric in left_metrics:
        point_a, arr_a = left_metrics[metric]
        point_b, arr_b = right_metrics[metric]
        low, high = interval(arr_a - arr_b)
        rows.append(dict(**context, candidate=left, reference=right, metric=metric,
                         diff=point_a - point_b, lo=low, hi=high,
                         finite_bootstrap=int(np.isfinite(arr_a - arr_b).sum())))


def role_specs(col, truth):
    z, y = sign(col), sign(truth)
    error = np.asarray(col - truth)
    nonzero_near = (np.abs(truth) <= NEAR) & (y != 0)
    return {
        'sign_rate': (z == y,), 'positive_rate': (z == 1,), 'negative_rate': (z == -1,),
        'zero_rate': (z == 0,), 'near_score_rate': ((np.abs(col) <= NEAR) & (z != 0),),
        'near_truth_sign_rate': ((z == y) & nonzero_near, nonzero_near),
        'fp_rate': ((z == 1) & (y == -1), y == -1),
        'fn_negative_rate': ((z == -1) & (y == 1), y == 1),
        'fn_nonpositive_rate': ((z != 1) & (y == 1), y == 1),
        'precision': ((z == 1) & (y == 1), z == 1),
        'recall': ((z == 1) & (y == 1), y == 1),
        'negative_recall': ((z == -1) & (y == -1), y == -1),
        'bias': (error,), 'mae': (np.abs(error),), 'rmse': (error**2, None, True),
    }


def role_analysis(arms):
    rows, comparisons, confusion, flips, examples = [], [], [], [], []
    for role, group in arms.groupby('role'):
        metrics = {}
        truth_sign = sign(group.truth)
        for method in SCORES:
            scores = group[method]
            predicted = sign(scores)
            specs = role_specs(scores, group.truth)
            metrics[method] = summary_metrics(group, specs)
            rows.append(dict(role=role, method=method, n=len(group), seed_n=group.seed.nunique(),
                             truth_negative=int(sum(truth_sign == -1)), truth_zero=int(sum(truth_sign == 0)),
                             truth_positive=int(sum(truth_sign == 1)), n_called_positive=int(sum(predicted == 1)),
                             n_predicted_near_nonzero=int(sum((np.abs(scores) <= NEAR) & (predicted != 0))),
                             n_truth_near_nonzero=int(sum((np.abs(group.truth) <= NEAR) & (truth_sign != 0))),
                             **estimates(metrics[method])))
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    confusion.append(dict(role=role, method=method, truth_sign=y, estimated_sign=z,
                                          n=int(sum((truth_sign == y) & (predicted == z)))))
        for label, (new, old) in CONTRASTS.items():
            paired(comparisons, new, old, metrics[new], metrics[old], dict(contrast=label, scope=role, n=len(group)))
            new_sign, old_sign = sign(group[new]), sign(group[old])
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    for truth in (-1, 0, 1):
                        flips.append(dict(role=role, contrast=label, old_sign=y, new_sign=z, truth_sign=truth,
                                          n=int(sum((old_sign == y) & (new_sign == z) & (truth_sign == truth)))))
            if label.startswith(('A:', 'B:')):
                example = group.copy()
                example['absolute_error_change'] = abs(group[new] - group.truth) - abs(group[old] - group.truth)
                example['truth_abs'] = abs(group.truth)
                choices = {'largest_error_reduction': example.loc[example.absolute_error_change < 0].nsmallest(1, 'absolute_error_change'),
                           'largest_error_increase': example.loc[example.absolute_error_change > 0].nlargest(1, 'absolute_error_change'),
                           'positive_to_negative': example[(old_sign == 1) & (new_sign == -1)].nlargest(1, 'truth_abs'),
                           'negative_to_positive': example[(old_sign == -1) & (new_sign == 1)].nlargest(1, 'truth_abs')}
                for tag, entry in choices.items():
                    for row in entry.to_dict(orient='records'):
                        examples.append(dict(example=tag, contrast=label, **row))
    return map(pd.DataFrame, (rows, comparisons, confusion, flips, examples))


def summarize_grouped(scopes, columns, contrast_map, scope_name):
    rows, contrasts = [], []
    for scope, group in scopes:
        metrics = {}
        for method, rows_one in group.groupby('method'):
            rows_one = rows_one.sort_values(CASE)
            metrics[method] = summary_metrics(rows_one, {c: (rows_one[c],) for c in columns})
            rows.append(dict(**{scope_name: scope}, method=method, n=len(rows_one),
                             seed_n=rows_one.seed.nunique(), **estimates(metrics[method])))
        for label, (new, old) in contrast_map.items():
            paired(contrasts, new, old, metrics[new], metrics[old],
                   dict(contrast=label, scope=scope, n=len(group) // group.method.nunique()))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def gaps_analysis(arms):
    rows, summary = [], []
    for role, group in arms.groupby('role'):
        for base in ('U', 'E'):
            old, new = sign(group[base]), sign(group[base + '-Pred'])
            y = sign(group.truth)
            delta = group[f'{base}_G_delta']
            for label, keep in [('all', old == old), ('same', old == new),
                                ('changed', old != new), ('direct_flip', old * new == -1),
                                ('to_correct', (old != y) & (new == y)),
                                ('to_wrong', (old == y) & (new != y))]:
                data = group.loc[keep]
                summary.append(dict(role=role, weight=base, category=label, n=len(data),
                                    original_gap=data[f'{base}_G_original'].mean(),
                                    removed_gap=data[f'{base}_G_removed'].mean(),
                                    change=delta[keep].mean(), change_abs=delta[keep].abs().mean()))
            rows.append(dict(role=role, weight=base, n=len(group),
                                   positive_to_negative=int(sum((old == 1) & (new == -1))),
                                   negative_to_positive=int(sum((old == -1) & (new == 1))),
                                   changed=int(sum(old != new)), to_correct=int(sum((old != y) & (new == y))),
                                   to_wrong=int(sum((old == y) & (new != y))),
                                   delta_positive=int(sum(delta > TIE)),
                                   delta_negative=int(sum(delta < -TIE))))
    return pd.DataFrame(rows), pd.DataFrame(summary)


def ach_analysis(deliveries):
    scopes = [('overall', 'all', deliveries)]
    scopes += [('dimension', str(d), g) for d, g in deliveries.groupby('dimension')]
    scopes += [('dimension-target-rho', f'D{d}/T{t:+g}/rho{r:g}', g)
               for (d, t, r), g in deliveries.groupby(['dimension', 'target', 'rho'])]
    points, differences, cases, strata = [], [], [], []
    for level, scope, data in scopes:
        for (d, target, rho), sub in data.groupby(['dimension', 'target', 'rho']):
            strata.append(dict(level=level, scope=scope, dimension=d, target=target, rho=rho,
                               n=len(sub), seed_n=sub.seed.nunique(), mean_truth_error=sub.truth.mean()))
        for e0 in (.02, .05, .10):
            metrics = {}
            truth_psi = np.exp(-data.truth / e0)
            for method in ACHIEVEMENT:
                error_hat = data[method]
                psi = np.exp(-error_hat / e0)
                psi_delta = psi - truth_psi
                error_delta = error_hat - data.truth
                specs = {
                    'mean_error': (error_hat,), 'error_bias': (error_delta,),
                    'error_mae': (abs(error_delta),), 'error_rmse': (error_delta**2, None, True),
                    'mean_psi': (psi,), 'psi_bias': (psi_delta,),
                    'psi_mae': (abs(psi_delta),), 'psi_rmse': (psi_delta**2, None, True),
                    'psi_over_rate': (psi_delta > TIE,), 'psi_under_rate': (psi_delta < -TIE,),
                    'psi_equal_rate': (abs(psi_delta) <= TIE,),
                    'cap_mean': (CAP * psi,), 'cap_bias': (CAP * psi_delta,),
                    'cap_mae': (CAP * abs(psi_delta),),
                    'cap_over_mean_given_over': (CAP * psi_delta.where(psi_delta > TIE, 0.), psi_delta > TIE),
                    'cap_under_mean_given_under': (-CAP * psi_delta.where(psi_delta < -TIE, 0.), psi_delta < -TIE),
                }
                metrics[method] = summary_metrics(data, specs)
                record = dict(level=level, scope=scope, e0=e0, method=method, n=len(data), seed_n=data.seed.nunique(),
                              n_over=int(sum(psi_delta > TIE)), n_under=int(sum(psi_delta < -TIE)))
                for tag, values in [('psi_error', psi_delta), ('deviation_error', error_delta), ('cap_error', CAP * psi_delta)]:
                    for q, v in zip(('min', 'p05', 'median', 'p95', 'max'), np.quantile(values, [0, .05, .5, .95, 1])):
                        record[f'{tag}_{q}'] = v
                points.append(dict(**record, **estimates(metrics[method])))
                if level == 'overall':
                    frame = data[META].copy()
                    frame = frame.assign(e0=e0, method=method, estimated_deviation=error_hat, truth_deviation=data.truth,
                                         deviation_bias=error_delta, psi=psi, psi_truth=truth_psi, psi_delta=psi_delta,
                                         cap=CAP * psi, cap_delta=CAP * psi_delta)
                    cases.extend(frame.to_dict(orient='records'))
            if level in ('overall', 'dimension'):
                for label, (new, old) in CONTRASTS.items():
                    paired(differences, new, old, metrics[new], metrics[old],
                           dict(contrast=label, level=level, scope=scope, e0=e0, n=len(data)))
                for method in ('E-Pred', 'full'):
                    paired(differences, method, 'U', metrics[method], metrics['U'],
                           dict(contrast='reference', level=level, scope=scope, e0=e0, n=len(data)))
    return map(pd.DataFrame, (points, differences, cases, strata))


def ach_diagnostics(deliveries, raw):
    data = raw.query('e0 == 0.05').merge(deliveries, on=META, validate='many_to_one')
    data['H_group'] = pd.cut(data.H, [0, 4, 9, 17], labels=['1–4', '5–9', '10–17'])
    data['psi_abs'] = abs(data.psi_delta)
    rows, examples = [], []
    for method, sub in data.groupby('method'):
        error = sub.psi_delta.to_numpy()
        if method == 'truth':
            continue
        x = sub.copy()
        x['absolute_avg_model_bias_U'] = abs(x.avg_model_bias_U)
        x['absolute_estimated_psi_error'] = abs(error)
        for col in ('H', 'forecast_sd', 'avg_model_bias_U', 'absolute_avg_model_bias_U'):
            for response in ('psi_delta', 'absolute_estimated_psi_error'):
                rows.append(dict(method=method, diagnostic='Spearman', feature=col, response=response,
                                 n=len(x), value=x[col].rank().corr(x[response].rank())))
        for grouping in ('H_group', 'same_bias_direction'):
            for group, rows_one in x.groupby(grouping, observed=True):
                rows.append(dict(method=method, diagnostic='group_mean', feature=grouping, group=group,
                                 response='psi_delta', n=len(rows_one), value=rows_one.psi_delta.mean(),
                                 psi_abs_mean=rows_one.psi_abs.mean(),
                                 psi_over_rate=(rows_one.psi_delta > TIE).mean()))
        if method in ('U-Pred', 'E-Pred'):
            baseline = method.split("-")[0]
            old = raw.query("e0 == 0.05 and method == @baseline")
            join = sub.merge(old[CASE + ['psi_delta', 'psi', 'cap', 'estimated_deviation']],
                             on=CASE, suffixes=('', '_old'), validate='one_to_one')
            join['absolute_error_change'] = abs(join.psi_delta) - abs(join.psi_delta_old)
            options = {'most_optimistic': join.nlargest(1, 'psi_delta'),
                       'largest_error_reduction': join.loc[join.absolute_error_change < 0].nsmallest(1, 'absolute_error_change'),
                       'largest_error_increase': join.loc[join.absolute_error_change > 0].nlargest(1, 'absolute_error_change'),
                       'under_to_over': join[(join.psi_delta_old < -TIE) & (join.psi_delta > TIE)].nlargest(1, 'psi_delta')}
            for tag, row in options.items():
                examples.extend(dict(example=tag, **one) for one in row.to_dict(orient='records'))
    return pd.DataFrame(rows), pd.DataFrame(examples)


def archived_verification(t, audit, roles, pool_summary, dual_summary, achievement):
    i2 = t['metrics'].query("scope == 'all' and judge in ['U','E','full','peer','truth']")
    for archived in i2.itertuples():
        one = roles[(roles.role == archived.role) & (roles.method == archived.judge)].iloc[0]
        equal(one[['sign_rate', 'mae', 'rmse']].to_numpy(float),
              [archived.sign_rate, archived.mae, archived.rmse], 'I2_role_aggregate', audit)
        require(one.n == archived.arms and one.seed_n == archived.teams, 'I2 role denominator changed')
        pool = pool_summary.query('pool == @archived.role and method == @archived.judge').iloc[0]
        equal(pool.tv, archived.tv, 'I2_pool_TV', audit)
        require(pool.n == archived.pools, 'I2 complete pool denominator changed')
    for method in ('U', 'E', 'full', 'peer', 'truth'):
        old = t['dual-pools'].query('A == @method and M == @method')
        one = dual_summary.query('method == @method').iloc[0]
        require(len(old) == one.n, 'I2 dual denominator changed')
        equal(one.tv, old.combined_tv.mean(), 'I2_dual_TV', audit)
    reference = t['achievement-by-condition'].query("scope == 'common_E1_E2' and level == 'overall'")
    for method, name in [('U', 'external_u'), ('full', 'full_panel'), ('truth', 'truth')]:
        one = achievement.query("level == 'overall' and e0 == .05 and method == @method").iloc[0]
        archived = reference.query('evaluator == @name').iloc[0]
        require(one.n == archived.n and one.n_over == archived.n_above_truth and one.n_under == archived.n_below_truth,
                f'I7 {name} count changed')
        equal(one[['mean_error', 'mean_psi', 'psi_bias', 'psi_mae', 'psi_rmse', 'cap_mean', 'cap_mae']].to_numpy(float),
              archived[['mean_error', 'mean_psi', 'psi_bias', 'psi_MAE', 'psi_RMSE', 'mean_release_cap',
                        'release_cap_MAE']].to_numpy(float), 'I7_aggregate', audit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round3', type=Path, required=True)
    parser.add_argument('--formal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), f'Refusing to overwrite {args.output}')
    t, audit = load(args)
    arms, deliveries, coverage = reconstruct(args, t, audit)
    pools, dual, allocations = pool_data(arms)
    roles, role_paired, confusion, flips, examples = role_analysis(arms)
    pool_summary, pool_paired = summarize_grouped(
        pools.groupby('role'), ['tv', 'tv_from_U', 'reserve', 'false_positive_share', 'winners'],
        CONTRASTS, 'pool',
    )
    dual_summary, dual_paired = summarize_grouped(
        [('combined', dual)], ['tv', 'tv_from_U', 'role_labeled_tv', 'anchor_tv', 'model_tv',
                                     'combined_at_20_vs_truth', 'joint_at_20_vs_truth', 'both_reserved'],
        CONTRASTS, 'pool',
    )
    gap_counts, gap_summary = gaps_analysis(arms)
    ach, ach_paired, ach_rows, strata = ach_analysis(deliveries)
    diagnostics, achievement_examples = ach_diagnostics(deliveries, ach_rows)
    archived_verification(t, audit, roles, pool_summary, dual_summary, ach)
    audit['scopes'] = dict(arm_A=int(sum(arms.role == 'A')), arm_M=int(sum(arms.role == 'M')),
                           E1=int(sum(deliveries.package == 'E1')), E2=int(sum(deliveries.package == 'E2')),
                           common_complete_dual=int(sum(dual.method == 'U')),
                           pools_A=int(sum((pools.role == 'A') & (pools.method == 'U'))),
                           pools_M=int(sum((pools.role == 'M') & (pools.method == 'U'))),
                           no_panel=int(sum(coverage.status == 'no_eligible_external_panel')),
                           missing_in_panel_cases=int(sum(coverage.status == 'missing_or_invalid_arm')),
                           E_fit_fallback_cases=int(sum(deliveries.E_fallback != '')))
    require(audit['scopes']['common_complete_dual'] == 355 and len(deliveries) == 356,
            'Common sample inconsistent with R4-A')
    args.output.mkdir(parents=True)
    tables = {
        'T1-anchor': roles.query("role == 'A'"), 'T2-model': roles.query("role == 'M'"),
        'T3-pools': pool_summary, 'T3-dual': dual_summary,
        'T4-paired-scores': role_paired, 'T4-paired-pools': pd.concat([pool_paired, dual_paired], ignore_index=True),
        'T5-achievement': ach.query("level == 'overall' and e0 == .05"),
        'T6-scale-dimension': ach.query("level in ('dimension', 'overall')"),
        'T6-design-counts': strata, 'T7-role-examples': examples, 'T7-achievement-examples': achievement_examples,
        'achievement-paired': ach_paired, 'achievement-exploratory-strata': ach.query("level == 'dimension-target-rho'"),
        'achievement-risk-diagnostics': diagnostics, 'achievement-joint-rows': ach_rows, 'deliveries': deliveries,
        'allocations': allocations, 'pool-rows': pools, 'dual-rows': dual, 'role-arms': arms,
        'confusion': confusion, 'sign-transitions': flips, 'jensen-transition-counts': gap_counts,
        'jensen-gap-by-transition': gap_summary, 'coverage-exclusions': coverage,
    }
    for name, frame in tables.items():
        frame.to_csv(args.output / f'{name}.csv', index=False)
    (args.output / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({'scopes': audit['scopes'], 'max_rebuild_error': audit['max_rebuild_error']}, indent=2))


if __name__ == '__main__':
    main()
