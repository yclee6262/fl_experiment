"""B05: disaggregate previously audited anchor geometry and paired evaluator outcomes."""
import numpy as np
import pandas as pd

from r4_saved import ARM, CASE, CANDIDATES, SEEDS, Run, boot_weights, estimate, require, sign

SAME = 'equivalent_within_tolerance'
SMALL = 'proper_box_subset'
GEOMETRY = (SAME, SMALL)
SCOPES = [
    ('domain', ['geometry']),
    ('package', ['package', 'geometry']),
    ('dimension', ['dimension', 'geometry']),
    ('crossed', ['package', 'dimension', 'target', 'condition', 'geometry']),
    ('start', ['geometry', 'start_treatment']),
    ('crossed_start', ['package', 'dimension', 'target', 'condition', 'geometry', 'start_treatment']),
]


def paired_summary(group, differences):
    if group.package.eq('E3').all():
        ids = group.team.to_numpy()
        blocks = np.sort(group.team.unique())
    elif group.package.ne('E3').all():
        ids = group.seed.to_numpy()
        blocks = SEEDS
    else:
        return np.nan, np.nan, np.nan
    d = pd.DataFrame({'block': ids, 'delta': differences, 'n': 1}).groupby('block').sum()
    d = d.reindex(blocks, fill_value=0).to_numpy()
    boot = boot_weights(len(blocks)) @ d
    ratios = np.divide(boot[:, 0], boot[:, 1], out=np.full(len(boot), np.nan), where=boot[:, 1] > 0)
    low, high = estimate(ratios)
    return int(group.assign(block=ids).block.nunique()), low, high


def main():
    run = Run(__doc__)
    formal = run.read('formal', 'analysis/arms.csv').query(
        "package in ['E1', 'E2', 'E3'] and role == 'anchor'").copy()
    formal['role'] = 'A'
    case = run.read('round3', 'results/I7-integration/endpoint-achievement.csv')[CASE + ['condition']]
    formal = formal.merge(case, on=CASE, validate='many_to_one')
    formal['condition'] = np.where(formal.package.eq('E3'), formal.condition,
                                   np.where(formal.rho.eq(.3), 'rho_0.3', 'rho_0'))
    r2 = run.read('round3', 'results/R2-anchor-supplement/anchor-scores.csv').assign(role='A')
    previous = run.read('round3', 'results/R3-B1/B05-arms.csv').assign(role='A')
    previous = previous.query("status == 'valid'").set_index(ARM).sort_index()
    saved = r2.set_index(ARM).sort_index()
    require(saved.index.equals(previous.index) and saved.geometry.equals(previous.geometry),
            'Historical R2 and B05 classifications differ')
    formal['truth_rebuilt'] = formal.true_error - formal.original_true_error
    data = formal.merge(r2[ARM + ['geometry', 'truth', 'rank_class']], on=ARM,
                        how='left', validate='one_to_one')
    require(data.geometry.notna().equals(data.status.eq('valid')), 'geometry availability differs from formal validity')
    valid = data.status.eq('valid')
    require(np.allclose(data.loc[valid].truth, data.loc[valid].truth_rebuilt, rtol=0, atol=1e-12),
            'Archived truth arm does not match frozen endpoint errors')
    require(data.geometry.value_counts().to_dict() == {SAME: 2817, SMALL: 1245} and (~valid).sum() == 6,
            'C.25 totals not reproduced')
    data['geometry'] = data.geometry.fillna('unclassified_invalid')
    data['start_treatment'] = data.projection_kind.fillna('unrecorded')
    ext = run.read('round4', 'results/B01-B04/role-arms.csv').query("role=='A'")
    data = data.merge(ext[ARM + CANDIDATES], on=ARM, validate='one_to_one', how='left')
    require(data.U.notna().sum() == 1653 and (data.U.notna() <= data.status.eq('valid')).all(), 'External join coverage')
    rows, diffs = [], []
    comp = [('full', 'peer'), ('U-Pred', 'U'), ('E-Pred', 'E'), ('E', 'U'), ('E-Pred', 'U-Pred')]
    for scope, columns in SCOPES:
        for keys, group in data.groupby(columns, sort=True, dropna=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            meta = dict(scope=scope, **dict(zip(columns, keys)))
            is_valid = group.status.eq('valid')
            for method in ['truth', 'peer', 'full'] + CANDIDATES:
                usable = group[is_valid & np.isfinite(group[method])]
                truth = usable.truth
                diff = usable[method] - truth
                sig = sign(usable[method])
                rows.append(dict(**meta, evaluator=method, arms_total=len(group), n_valid=int(is_valid.sum()),
                                 n_invalid=int((~is_valid).sum()), n_scores=len(usable),
                                 positive=int(sum(sig == 1)), zero=int(sum(sig == 0)), negative=int(sum(sig == -1)),
                                 positive_rate=np.mean(sig == 1) if len(usable) else np.nan,
                                 mean_signed=usable[method].mean(), truth_mean_on_same=truth.mean(),
                                 truth_positive_on_same=np.mean(sign(truth) == 1) if len(usable) else np.nan,
                                 sign_agreement=np.mean(sig == sign(truth)) if len(usable) else np.nan,
                                 bias=diff.mean(), mae=abs(diff).mean(), rmse=np.sqrt((diff**2).mean())))
            for left, right in comp:
                usable = group[is_valid & group[[left, right]].notna().all(axis=1)]
                if not len(usable):
                    continue
                series = {'sign_agreement': (sign(usable[left]) == sign(usable.truth)).astype(float)
                          - (sign(usable[right]) == sign(usable.truth)).astype(float),
                          'absolute_error': (usable[left] - usable.truth).abs() - (usable[right] - usable.truth).abs(),
                          'signed_score': usable[left] - usable[right]}
                for metric, d in series.items():
                    blocks, lo, hi = paired_summary(usable, d)
                    diffs.append(dict(**meta, candidate=left, reference=right,
                                      metric=metric, n=len(usable), blocks=blocks, difference=d.mean(),
                                      lo=lo, hi=hi))
    support, standard = [], []
    columns = ['package', 'dimension', 'target', 'condition']
    for method in ['truth', 'peer', 'full'] + CANDIDATES:
        valid_scores = data[data.status.eq('valid') & data[method].notna()]
        for keys, block in data[data.status.eq('valid')].groupby(columns):
            sel = block[block[method].notna()]
            parts = [sel[sel.geometry.eq(domain)] for domain in GEOMETRY]
            n = [len(p) for p in parts]
            base = dict(evaluator=method, **dict(zip(columns, keys)), n_same=n[0], n_reduced=n[1],
                        n_base_same=int(block.geometry.eq(SAME).sum()),
                        n_base_reduced=int(block.geometry.eq(SMALL).sum()),
                        supported=all(n), weight_raw=sum(n))
            for metric in ('positive_rate', 'mean_signed', 'sign_agreement', 'mae'):
                metrics = []
                for p in parts:
                    if not len(p):
                        metrics.append(np.nan)
                        continue
                    values = p[method]
                    v = {'positive_rate': (sign(values) == 1).mean(), 'mean_signed': values.mean(),
                         'sign_agreement': (sign(values) == sign(p.truth)).mean(),
                         'mae': abs(values - p.truth).mean()}
                    metrics.append(v[metric])
                support.append(dict(**base, metric=metric, same=metrics[0], reduced=metrics[1],
                                    reduced_minus_same=metrics[1] - metrics[0]))
        for metric in ('positive_rate', 'mean_signed', 'sign_agreement', 'mae'):
            s = [r for r in support if r['evaluator'] == method and r['metric'] == metric and r['supported']]
            w = [r['weight_raw'] for r in s]
            standard.append(dict(evaluator=method, metric=metric, supported_cells=len(s),
                                 arms_supported=sum(w), unsupported_arms=len(valid_scores) - sum(w),
                                 same=np.average([r['same'] for r in s], weights=w),
                                 reduced=np.average([r['reduced'] for r in s], weights=w),
                                 reduced_minus_same=np.average([r['reduced_minus_same'] for r in s], weights=w)))
    run.finish({'geometry-strata': rows, 'evaluator-paired': diffs, 'geometry-arms': data,
                'common-support-cells': support, 'standardized-domains': standard},
               {'same': 2817, 'reduced': 1245, 'invalid': 6, 'external_common': 1653,
                'r2_geometry_matches_saved_b05': True, 'c25_rebuilt': True})


if __name__ == '__main__':
    main()
