"""B06: repeat historical W2/W4 and compare predeclared thresholds offline."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from r4_saved import ARM, CASE, BUDGET, CANDIDATES, TAU, THRESHOLDS, Run, allocate, boot_weights, estimate, require, tv

METHODS = ('signed_mean', 'allocation_mean')
PARTS = ('anchor', 'model', 'bonus')
SIZES = (1, 3, 5, 15)


def grid(m):
    ix = np.asarray(list(combinations(range(15), m)))
    mask = (1 << ix).sum(axis=1)
    lo, hi = np.triu_indices(len(ix), k=1)
    use = (mask[lo] & mask[hi]) == 0
    return ix, lo[use], hi[use]


def mean(x):
    finite = np.asarray(x)[np.isfinite(x)]
    return float(finite.mean()) if len(finite) else np.nan


def rate(a, b):
    return float(a / b) if b else np.nan


def pools(selected, threshold, method):
    # The original SF and AF use identical valid subsets, and retain reserve as a coordinate.
    if method == 'signed_mean':
        return allocate(selected.mean(axis=1), threshold)
    return allocate(selected, threshold).mean(axis=1)


def positive_diagnostics(score, truth, threshold):
    valid = np.isfinite(score) & np.isfinite(truth)
    old = valid & (score > TAU)
    own = valid & (score > threshold)
    outcome = valid & (truth > TAU)
    negative = valid & (truth < -TAU)
    return dict(input_n=int(valid.sum()), original_positive=int(old.sum()), current_positive=int(own.sum()),
                positive_excluded=rate((old & ~own).sum(), old.sum()),
                truth_positive=int(outcome.sum()),
                truth_positive_retained=rate((own & outcome).sum(), outcome.sum()),
                truth_positive_missed=rate((~own & outcome).sum(), outcome.sum()),
                truth_negative=int(negative.sum()),
                false_positive=rate((own & negative).sum(), negative.sum()),
                current_negative_rate=rate((valid & (score < -TAU)).sum(), valid.sum()),
                current_zero_or_screened_rate=rate((valid & ~own & (score >= -TAU)).sum(), valid.sum()))


def w4_compare(record, archived):
    key = (record['team'], record['target'], record['m'], record['method'])
    old = archived.loc[key]
    discrepancy = record['joint_hits'] - old.joint_success
    require(record['paired_valid'] == old.paired_valid and abs(discrepancy) <= record['borderline_pairs'],
            f'Historical W4 mismatch beyond cutoff roundoff margin: {key}')
    record['archived_boundary_difference'] = int(discrepancy)
    record['joint_hits_rebuilt'] = record['joint_hits']
    # Preserve the original integer baselines, leaving boundary-sensitive diagnostics separate.
    record['joint_hits'] = int(old.joint_success)
    record['joint'] = rate(old.joint_success, old.paired_valid)


def mechanisms_single(ordered, data, truth, psi, labels, rows, volatility):
    score = np.asarray(data)
    valid = np.isfinite(score).all(axis=2)
    positive = np.where(score > TAU, score, 0).sum(axis=2)
    positive[~valid] = np.nan
    for i, role in enumerate(PARTS[:2]):
        use = valid[:, i]
        v = score[use, i]
        std = v.std(axis=0, ddof=1) if len(v) > 1 else np.full(score.shape[-1], np.nan)
        shifts = tv(allocate(v)[:, None], allocate(v)[None])
        volatility.append(dict(**labels, role=role, valid_starts=int(use.sum()),
                               score_sd_across_starts=mean(std),
                               mean_pairwise_tv=mean(shifts[np.triu_indices(len(v), k=1)])))
        for j, start in enumerate(ordered.itertuples(index=False)):
            rows.append(dict(**labels, role=role, key=start.key, valid=bool(valid[j, i]),
                             truth_positive=int(np.count_nonzero(truth[j, i] > TAU)),
                             positive_mass=positive[j, i], psi=psi[j],
                             near_nonzero_n=np.count_nonzero((abs(score[j, i]) > TAU) &
                                                             (abs(score[j, i]) <= 1e-7)),
                             weakest_active_positive=mean(np.sort(score[j, i][score[j, i] > TAU])[:1]),
                             share_tv_to_truth=tv(allocate(score[j, i]), allocate(truth[j, i]))))


def historical(run):
    cases = run.read('round3', 'results/I7-integration/endpoint-achievement.csv').query("package=='E3'").copy()
    formal = run.read('formal', 'analysis/arms.csv').query("package=='E3' and role in ['anchor','model']").copy()
    formal['truth'] = formal.true_error - formal.original_true_error
    formal.loc[~formal.status.eq('valid'), ['peer', 'full', 'truth']] = np.nan
    original = run.read('stage4', 'W4_team_joint.csv').query(
        'anchor_tv_percent==20 and model_tv_percent==20').set_index(['team', 'target', 'm', 'method'])
    original_w2 = run.read('stage4', 'W2_team.csv').set_index(['team', 'target', 'm', 'method', 'part'])
    hists, joints, mechanism, volatility = [], [], [], []
    grids = {m: grid(m) for m in SIZES}
    _, solo_lo, solo_hi = grids[1]
    mass_pair = []
    for (team, target), data in cases.groupby(['team', 'target']):
        data = data.sort_values(['r', 'w'])
        roster = sorted(map(int, data.roster.iloc[0].split(',')))
        require(len(data) == 15 and {(r.r, r.w) for r in data.itertuples()} ==
                {(r, w) for r in range(5) for w in range(3)} and data.roster.nunique() == 1,
                f'inconsistent 15-start roster {team}, {target}')
        block = formal[formal.key.isin(data.key)].set_index(['key', 'role', 'owner'], verify_integrity=True)
        index = pd.MultiIndex.from_product([data.key, PARTS[:2], roster], names=block.index.names)
        block = block.reindex(index)
        require(len(block) == 15 * 2 * len(roster), 'saved data or arm identity mismatch')
        truth = block.truth.to_numpy().reshape(15, 2, -1)
        psi = data.full_panel_psi.to_numpy()
        cohort = 'marked' if data.condition.iloc[0] == 'marked' else 'clean'
        for evaluator in ('peer', 'full'):
            labels = dict(team=team, target=target, cohort=cohort, evaluator=evaluator)
            scores = block[evaluator].to_numpy().reshape(15, 2, -1)
            valid = np.isfinite(scores).all(axis=2)
            require(np.array_equal(valid, np.isfinite(truth).all(axis=2)), 'Truth scoring coverage mismatch')
            mechanisms_single(data, block[evaluator].to_numpy().reshape(15, 2, -1),
                              truth, psi, labels, mechanism, volatility)
            allocations = allocate(scores)
            changes = np.mean(abs(scores[solo_lo] - scores[solo_hi]), axis=-1)
            denominator = np.where(scores > TAU, scores, 0).sum(axis=-1)
            distances = tv(allocations[solo_lo], allocations[solo_hi])
            for i, role in enumerate(PARTS[:2]):
                for j in np.flatnonzero(valid[solo_lo, i] & valid[solo_hi, i]):
                    lo, hi = solo_lo[j], solo_hi[j]
                    mass_pair.append(dict(**labels, role=role, left=data.key.iloc[lo], right=data.key.iloc[hi],
                                          mass_left=denominator[lo, i], mass_right=denominator[hi, i],
                                          mean_abs_score_change=changes[j, i], tv=distances[j, i]))
            for m, (ix, lo, hi) in grids.items():
                t, s = truth[ix], scores[ix]
                subset_valid = np.isfinite(s).all(axis=(1, 3))
                psi_subset = psi[ix].mean(axis=1)
                for method in METHODS:
                    truth_ref = pools(t, TAU, method)
                    for threshold in THRESHOLDS:
                        values = pools(s, threshold, method)
                        positive_share = 1 - values[:, :, -1]
                        both_values = values.mean(axis=1)
                        meta = dict(**labels, m=m, method=method, threshold=threshold)
                        for i, part in enumerate(PARTS):
                            x, ref = ((values[:, i], truth_ref[:, i]) if i < 2 else
                                      (both_values, truth_ref.mean(axis=1)))
                            keep = np.isfinite(x).all(axis=-1)
                            pair = keep[lo] & keep[hi]
                            left, right = lo[pair], hi[pair]
                            diff = tv(x[left], x[right])
                            hit = diff <= .2
                            both_active = (x[left, -1] < 1 - 1e-12) & (x[right, -1] < 1 - 1e-12)
                            support = {}
                            if i < 2:
                                if method == 'signed_mean':
                                    z, zt = s[subset_valid[:, i], :, i].mean(axis=1), t[subset_valid[:, i], :, i].mean(axis=1)
                                else:
                                    z, zt = s[subset_valid[:, i], :, i], t[subset_valid[:, i], :, i]
                                support = positive_diagnostics(z, zt, threshold)
                            record = dict(**meta, part=part, valid_subsets=int(keep.sum()), all_subsets=len(ix),
                                          valid_pairs=int(pair.sum()), all_pairs=len(lo), hits=int(hit.sum()),
                                          agreement=rate(hit.sum(), len(diff)), repeat_tv=mean(diff),
                                          both_active_pairs=int(both_active.sum()),
                                          agreement_both_active=rate((hit & both_active).sum(), both_active.sum()),
                                          full_reserve=mean(x[keep, -1] >= 1 - 1e-12),
                                          share_distributed=mean(1 - x[keep, -1]),
                                          truth_tv=mean(tv(x[keep], ref[keep])),
                                          availability=keep.mean(),
                                          mean_shadow_units=(BUDGET if i < 2 else 2 * BUDGET) *
                                          mean((1 - x[keep, -1]) * psi_subset[keep]), **support)
                            hists.append(record)
                            if threshold == TAU and evaluator == 'peer':
                                prior = original_w2.loc[(team, target, m, method, part)]
                                require(record['valid_subsets'] == prior.valid_subsets and
                                        record['valid_pairs'] == prior.valid_pairs and
                                        np.isclose(record['repeat_tv'], prior.mean_tv, atol=1e-12, rtol=0, equal_nan=True) and
                                        np.isclose(record['full_reserve'], prior.full_reserve, atol=1e-12, rtol=0, equal_nan=True),
                                        f'W2 mismatch {team}/{target}/{m}/{method}/{part}: {record} vs {prior.to_dict()}')
                        if m == 15:
                            continue
                        clean = subset_valid.all(axis=1)
                        pair = clean[lo] & clean[hi]
                        left, right = lo[pair], hi[pair]
                        dist = tv(values[left], values[right])
                        hit = (dist <= .2).all(axis=1)
                        borderline = np.any(abs(dist - .2) <= 5e-15, axis=1)
                        active = (positive_share[left] > 1e-12).all(axis=1) & (positive_share[right] > 1e-12).all(axis=1)
                        held = (positive_share[left] <= 1e-12).all(axis=1) & (positive_share[right] <= 1e-12).all(axis=1)
                        row = dict(**meta, paired_valid=int(pair.sum()), joint_hits=int(hit.sum()),
                                   borderline_pairs=int(borderline.sum()),
                                   joint=rate(hit.sum(), pair.sum()), both_subsets_all_active=int(active.sum()),
                                   joint_if_all_active=rate((hit & active).sum(), active.sum()),
                                   both_subsets_all_held=int(held.sum()), joint_hits_all_held=int((hit & held).sum()),
                                   no_all_held_joint=rate((hit & ~held).sum(), (~held).sum()),
                                   A_pair_full_reserve=float(np.mean((positive_share[left, 0] <= 1e-12) &
                                                                     (positive_share[right, 0] <= 1e-12))),
                                   M_pair_full_reserve=float(np.mean((positive_share[left, 1] <= 1e-12) &
                                                                     (positive_share[right, 1] <= 1e-12))))
                        if threshold == TAU and evaluator == 'peer':
                            w4_compare(row, original)
                        joints.append(row)
    return list(map(pd.DataFrame, (hists, joints, mechanism, mass_pair, volatility)))


def summarize(frame, keys, indexed, metrics, counts):
    by = frame.groupby(keys, dropna=False)
    points = pd.concat([by[metrics].mean(), by[counts].sum()], axis=1).reset_index()
    paired = []
    for key, selected in by:
        if selected.threshold.iloc[0] == TAU:
            continue
        match = np.ones(len(frame), dtype=bool)
        for name, val in zip(keys, key):
            match &= frame[name].eq(TAU if name == 'threshold' else val)
        base = frame.loc[match].set_index(indexed)
        diffs = selected.set_index(indexed)[metrics] - base[metrics]
        unit = diffs.index.get_level_values(0)
        # Historic inputs have one equally weighted row per team; external pools
        # retain case weights by aggregating sums and counts within each seed.
        sums = diffs.groupby(unit).sum().to_numpy()
        counts = diffs.notna().groupby(unit).sum().to_numpy(dtype=float)
        bootstrap = boot_weights(len(sums))
        ns = bootstrap @ counts
        bs = np.divide(bootstrap @ sums, ns, out=np.full(ns.shape, np.nan), where=ns > 0)
        for col, metric in enumerate(metrics):
            lo, hi = estimate(bs[:, col])
            paired.append(dict(**dict(zip(keys, key)), metric=metric, units=len(sums),
                               difference=rate(sums[:, col].sum(), counts[:, col].sum()), lo=lo, hi=hi))
    return points, pd.DataFrame(paired)


def external_study(run):
    a = run.read('round4', 'results/B01-B04/role-arms.csv')
    d = run.read('round4', 'results/B01-B04/achievement-joint-rows.csv').query("method=='U' and e0==.05")
    data = a.merge(d[CASE + ['psi']], on=CASE, validate='many_to_one')
    points, duals, diagnostics = [], [], []
    for role, g in data.groupby('role'):
        for evaluator in CANDIDATES:
            for threshold in THRESHOLDS:
                diagnostics.append(dict(role=role, evaluator=evaluator, threshold=threshold,
                                        **positive_diagnostics(g[evaluator].to_numpy(), g.truth.to_numpy(), threshold)))
    for _, group in data.groupby(CASE):
        meta = group.iloc[0][CASE + ['seed', 'target', 'dimension', 'rho']].to_dict()
        complete = {role: g.sort_values('owner') for role, g in group.groupby('role')
                    if len(g) == int(g.K.iloc[0])}
        for evaluator in CANDIDATES:
            for threshold in THRESHOLDS:
                eligible = {}
                for role, g in complete.items():
                    s = g[evaluator].to_numpy()
                    truth = g.truth.to_numpy()
                    alloc = allocate(s, threshold)
                    ref = allocate(truth)
                    allocated = 1 - alloc[-1]
                    points.append(dict(**meta, evaluator=evaluator, threshold=threshold, role=role,
                                       n=1, full_reserve=float(alloc[-1] == 1.), share_distributed=allocated,
                                       truth_tv=tv(alloc, ref), mean_positive_mass=np.where(s > threshold, s, 0).sum(),
                                       shadow_units=BUDGET * allocated * g.psi.iloc[0],
                                       **positive_diagnostics(s, truth, threshold)))
                    eligible[role] = (alloc, ref, g.owner.to_list())
                if len(eligible) == 2:
                    a, m = eligible['A'], eligible['M']
                    require(a[2] == m[2], 'rosters mismatch')
                    at, mt = tv(a[0], a[1]), tv(m[0], m[1])
                    duals.append(dict(**meta, evaluator=evaluator, threshold=threshold, n=1,
                                      truth_combined_tv=tv((a[0] + m[0]) / 2, (a[1] + m[1]) / 2),
                                      truth_labeled_tv=(at + mt) / 2,
                                      both_roles_within20_vs_truth=float(max(at, mt) <= .2),
                                      both_roles_all_reserve=float(a[0][-1] == m[0][-1] == 1.),
                                      shadow_units=BUDGET * (2 - a[0][-1] - m[0][-1]) * group.psi.iloc[0]))
    return pd.DataFrame(points), pd.DataFrame(duals), diagnostics


def mechanism_correlations(pair, volatility):
    data = []
    for (evaluator, role), g in pair.groupby(['evaluator', 'role']):
        positive = g[(g.mass_left > 0) & (g.mass_right > 0)].copy()
        positive['smaller_positive_mass'] = positive[['mass_left', 'mass_right']].min(axis=1)
        for feat in ['smaller_positive_mass', 'mean_abs_score_change']:
            data.append(dict(evaluator=evaluator, role=role, level='pair_both_positive',
                             feature=feat, n=len(positive), spearman=spearmanr(positive[feat], positive.tv).statistic))
        v = volatility[(volatility.evaluator == evaluator) & (volatility.role == role)]
        data.append(dict(evaluator=evaluator, role=role, level='team_target',
                         feature='score_sd_across_starts', n=len(v),
                         spearman=spearmanr(v.score_sd_across_starts, v.mean_pairwise_tv).statistic))
    return data


def main():
    run = Run(__doc__)
    hist, joint, m1, den, vol = historical(run)
    hist_keys = ['cohort', 'target', 'evaluator', 'm', 'method', 'threshold', 'part']
    hist_mean, hist_paired = summarize(hist, hist_keys, ['team'],
        ['agreement', 'agreement_both_active', 'repeat_tv', 'full_reserve', 'share_distributed',
         'truth_tv', 'availability', 'mean_shadow_units', 'positive_excluded', 'truth_positive_retained',
         'truth_positive_missed', 'false_positive'],
        ['valid_subsets', 'all_subsets', 'valid_pairs', 'all_pairs', 'hits', 'both_active_pairs'])
    joint_mean, joint_paired = summarize(joint, hist_keys[:-1], ['team'],
        ['joint', 'joint_if_all_active', 'no_all_held_joint', 'A_pair_full_reserve', 'M_pair_full_reserve'],
        ['paired_valid', 'joint_hits', 'both_subsets_all_active', 'both_subsets_all_held', 'joint_hits_all_held'])
    baseline = joint_mean.query("evaluator=='peer' and threshold <= 1e-10").nlargest(1, 'joint').iloc[0]
    require(np.isclose(baseline.joint, .09765567765567766, atol=1e-15, rtol=0) and baseline.paired_valid == 1022
            and baseline.joint_hits == 99, 'v4 W4 9.77% benchmark not reproduced')
    ex, dual, diag = external_study(run)
    ex_keys = ['evaluator', 'threshold']
    ex_mean, ex_paired = summarize(ex, ex_keys + ['role'], ['seed', 'package', 'key'],
        ['full_reserve', 'share_distributed', 'truth_tv', 'mean_positive_mass', 'shadow_units',
         'positive_excluded', 'truth_positive_retained', 'truth_positive_missed', 'false_positive'], ['n'])
    dual_mean, dual_paired = summarize(dual, ex_keys, ['seed', 'package', 'key'],
        ['truth_combined_tv', 'truth_labeled_tv', 'both_roles_within20_vs_truth', 'both_roles_all_reserve', 'shadow_units'], ['n'])
    historical_top = joint_mean.loc[joint_mean.groupby(['evaluator', 'threshold']).joint.idxmax()]
    run.finish({
        'historical-team-pools': hist, 'historical-team-joint': joint, 'historical-pools': hist_mean,
        'historical-pools-paired-threshold': hist_paired, 'historical-joint': joint_mean,
        'historical-joint-paired-threshold': joint_paired, 'historical-max-by-threshold': historical_top,
        'external-arm-classification': diag, 'external-pool-rows': ex, 'external-dual-rows': dual,
        'external-pools': ex_mean, 'external-dual': dual_mean, 'external-pool-paired-threshold': ex_paired,
        'external-dual-paired-threshold': dual_paired, 'mechanism-solo-pools': m1,
        'mechanism-solo-pairs': den, 'mechanism-start-variation': vol,
        'mechanism-correlations': mechanism_correlations(den, vol),
    }, {'w2_peer_validity_repeat_tv_reserve_match': True, 'w4_peer_240_rows_match_or_within_roundoff_margin': True,
        'w4_team_rows_with_boundary_difference': int(joint.archived_boundary_difference.fillna(0).ne(0).sum()),
        'w4_max_abs_hit_count_roundoff': int(joint.archived_boundary_difference.abs().max()),
        'v4_peer_maximum_joint': float(baseline.joint), 'v4_joint_pairs': int(baseline.paired_valid),
        'v4_joint_hits': int(baseline.joint_hits), 'thresholds': list(THRESHOLDS),
        'external_full_pools': {'A': 355, 'M': 356, 'dual': 355}})


if __name__ == '__main__':
    main()
