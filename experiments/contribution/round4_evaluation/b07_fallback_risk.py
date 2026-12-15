"""B07: audit observed unavailable-panel cases and risk on the matched panels."""
import numpy as np
import pandas as pd

from r4_saved import ARM, CASE, BUDGET, CANDIDATES, SEEDS, TAU, Run, allocate, boot_weights, estimate, require, tv

METHODS = CANDIDATES + ['full']
LAMBDAS = (1, 1.5, 2, 3, 5)
TOL = 1e-12
BOOT = boot_weights(len(SEEDS))


def counts(s):
    return s.groupby('seed').size().reindex(SEEDS, fill_value=0).to_numpy()


def paired_mean(data, scores):
    scores = np.asarray(scores)
    num = pd.DataFrame(scores, index=data.seed.to_numpy()).groupby(level=0).sum()
    den = BOOT @ counts(data)
    simulated = (BOOT @ num.reindex(SEEDS, fill_value=0).to_numpy()) / den[:, None]
    return scores.mean(axis=0), simulated


def actual(run, endpoints):
    cases = endpoints.query("package in ['E1','E2'] and outside_N==0").copy()
    require(len(cases) == 4 and cases.seed.nunique() == 2 and cases.dimension.eq(10).all()
            and cases.rho.eq(.3).all(), 'Unexpected actual no-panel cohort')
    cases['full_cap'] = BUDGET * cases.full_panel_psi
    cases['truth_cap'] = BUDGET * cases.truth_psi
    cases['signed_cap_difference'] = cases.full_cap - cases.truth_cap
    cases['cap_ratio'] = cases.full_cap / cases.truth_cap
    x, y = cases.full_panel_psi.mean(), cases.truth_psi.mean()
    require(abs(x - .6875) < .000055 and abs(y - .2694) < .000055, 'C.6 means not recovered')
    ledger = run.read('round3', 'results/I7-integration/role-pool-ledger.csv')
    rows = cases[CASE + ['seed', 'full_cap', 'truth_cap']].merge(ledger, on=CASE, validate='one_to_many')
    require(len(rows) == 8 and rows.H_observed.eq('unverified').all() and
            rows.release_under_missing_verification.eq(0).all(), 'I7 acceptance assumption changed')
    summary = dict(n_cases=len(cases), n_seed=cases.seed.nunique(), mean_full_psi=x, mean_truth_psi=y,
                   average_difference=x-y, ratio_of_means=x/y, mean_of_case_ratios=cases.cap_ratio.mean(),
                   mean_full_cap=BUDGET*x, mean_truth_cap=BUDGET*y, mean_difference=BUDGET*(x-y),
                   average_assumed_pass_release_per_role=rows.conditional_assume_gate_pass_release.mean(),
                   ledger_release_under_missing_verification=rows.release_under_missing_verification.sum())
    return cases, rows, summary


def fit_risk_tables(ach):
    frame = ach.pivot(index=CASE + ['seed', 'dimension', 'target', 'rho'],
                      columns='method', values='psi_delta').reset_index()
    require(len(frame) == 356 and frame[METHODS + ['truth']].notna().all().all(), 'Missing paired predictions')
    require(np.array_equal(frame.truth.to_numpy(), np.zeros(len(frame))), 'truth error is not zero')
    groups = [('all', 'all', frame)] + [('dimension', str(d), g) for d, g in frame.groupby('dimension')]
    extra = [('dimension-target-rho', f'D{d}/T{target:g}/rho{r:g}', g)
             for (d, target, r), g in frame.groupby(['dimension','target','rho'])]
    table, comparison, risk, risk_diffs, cross = [], [], [], [], []
    for level, scope, g in groups + extra:
        methods = METHODS + ['truth']
        d = g[methods].to_numpy()
        positive, negative = np.maximum(d, 0), np.maximum(-d, 0)
        meta = dict(level=level, scope=scope, n=len(g), seeds=g.seed.nunique())
        metric_vectors = {
            'bias': d, 'mae': abs(d), 'rmse': d**2,
            'over_rate': d > TOL, 'under_rate': d < -TOL, 'equal_rate': abs(d) <= TOL,
        }
        arrays = {}
        for key, values in metric_vectors.items():
            point, bs = paired_mean(g, values)
            arrays[key] = (np.sqrt(point), np.sqrt(bs)) if key == 'rmse' else (point, bs)
        for i, method in enumerate(methods):
            row = dict(**meta, method=method, n_over=int((d[:, i] > TOL).sum()),
                       n_under=int((d[:, i] < -TOL).sum()))
            for key, (pt, bs) in arrays.items():
                row[key] = pt[i]
                row[key+'_lo'], row[key+'_hi'] = estimate(bs[:, i])
            row['cap_mae'] = BUDGET * row['mae']
            row['cap_bias'] = BUDGET * row['bias']
            for name, val in zip(['min', 'p05', 'p50', 'p95', 'max'], np.quantile(BUDGET*d[:, i], [0,.05,.5,.95,1])):
                row['cap_'+name] = val
            for tag, pos in [('min', d[:, i].argmin()), ('max', d[:, i].argmax())]:
                key = g.iloc[pos]
                row[tag+'_case'] = f'{key.package}/{key.key}'
            table.append(row)
        f_idx = methods.index('full')
        for j, other in enumerate(methods):
            if other == 'full':
                continue
            for key, (pt, bs) in arrays.items():
                lo, hi = estimate(bs[:, f_idx] - bs[:, j])
                comparison.append(dict(**meta, fallback='full', reference=other, metric=key,
                                       difference=pt[f_idx] - pt[j], lo=lo, hi=hi))
        if level not in ('all', 'dimension'):
            continue
        pos, pos_boot = paired_mean(g, positive)
        neg, neg_boot = paired_mean(g, negative)
        for penalty in LAMBDAS:
            da = penalty*positive + negative
            same = ((penalty+1)*abs(d)+(penalty-1)*d)/2
            require(np.allclose(da, same, atol=1.e-13, rtol=0.), 'Loss identity mismatch')
            pt, bs = paired_mean(g, da)
            for index, method in enumerate(METHODS):
                lo, hi = estimate(bs[:, index])
                risk.append(dict(**meta, method=method, penalty=penalty, risk=pt[index], lo=lo, hi=hi,
                                 cap_shadow_cost=BUDGET*pt[index], mean_over_component=pos[index],
                                 mean_under_component=neg[index]))
                lo, hi = estimate(bs[:, index] - bs[:, 0])
                risk_diffs.append(dict(**meta, method=method, reference='U', penalty=penalty,
                                       difference=pt[index]-pt[0], lo=lo, hi=hi,
                                       lower_risk_bootstrap_share=np.mean(bs[:,index]<bs[:,0])))
        for method in ('U-Pred','E-Pred'):
            i = methods.index(method)
            slope, intercept = pos[i]-pos[0], neg[i]-neg[0]
            b_s = pos_boot[:,i]-pos_boot[:,0]
            b_i = neg_boot[:,i]-neg_boot[:,0]
            roots = np.divide(-b_i, b_s, where=abs(b_s)>TOL, out=np.full(len(b_s),np.nan))
            signed = roots[np.isfinite(roots)]
            positive_roots = signed[signed > 0]
            diff1 = b_s + b_i
            diff5 = 5*b_s + b_i
            lo, hi = estimate(positive_roots)
            lo_s, hi_s = estimate(b_s)
            root = -intercept/slope if abs(slope) > TOL else np.nan
            cross.append(dict(**meta, method=method, reference='U', increment_over=slope, increment_under=intercept,
                              equality_lambda_any_real=root, positive_crossing=bool(root>0),
                              cross_at_or_above_one=bool(root>=1), cross_in_evaluated_grid=bool(1<=root<=5),
                              positive_root_interval_lo=lo, positive_root_interval_hi=hi, slope_lo=lo_s, slope_hi=hi_s,
                              bootstrap_finite=np.mean(np.isfinite(roots)),
                              bootstrap_positive_root=np.mean(roots>0),
                              bootstrap_root_ge_one=np.mean(roots>=1),
                              bootstrap_cross_in_1_5=np.mean((diff1*diff5 <= 0) & np.isfinite(roots)),
                              candidate_lower_at_lambda1=np.mean(diff1<0),
                              candidate_lower_at_lambda5=np.mean(diff5<0)))
    return table, comparison, risk, risk_diffs, cross


def role_fallback(run, achievement):
    scores = run.read('round4','results/B01-B04/role-arms.csv')
    endpoint = achievement.query("method=='U'")[CASE+['psi']].set_index(CASE).psi
    pool_rows, joint = [], []
    for (p, k), data in scores.groupby(CASE):
        source = data.iloc[0]
        meta = dict(package=p,key=k,seed=int(source.seed),dimension=source.dimension,
                    target=source.target,rho=source.rho)
        roles = {}
        psi = endpoint.loc[(p,k)]
        for r, s in data.groupby('role'):
            if len(s) != source.K:
                continue
            s = s.sort_values('owner')
            q = {m: allocate(s[m]) for m in METHODS + ['truth']}
            require(s.owner.is_unique, 'duplicate role owner')
            roles[r] = q, s.owner.tolist()
            for m in CANDIDATES + ['truth']:
                full, ref, truth = q['full'], q[m], q['truth']
                pool_rows.append(dict(**meta,role=r,reference=m,allocation_change=tv(full,ref),
                                      truth_tv_full=tv(full,truth),truth_tv_reference=tv(ref,truth),
                                      reserve_full=full[-1],reserve_reference=ref[-1],
                                      full_shadow_given_U_psi=BUDGET*psi*(1-full[-1]),
                                      ref_shadow_given_U_psi=BUDGET*psi*(1-ref[-1])))
        if len(roles)==2:
            a, m = roles['A'],roles['M']
            require(a[1]==m[1], 'inconsistent role order for dual fallback')
            combined = {method: (a[0][method]+m[0][method])/2 for method in METHODS+['truth']}
            for ref in CANDIDATES + ['truth']:
                joint.append(dict(**meta,role='dual',reference=ref,allocation_change=tv(combined['full'],combined[ref]),
                                  truth_tv_full=tv(combined['full'],combined['truth']),
                                  truth_tv_reference=tv(combined[ref],combined['truth']),
                                  joint_within20_of_reference=float(max(tv(a[0]['full'],a[0][ref]),tv(m[0]['full'],m[0][ref])) <= .2)))
    rows = pd.DataFrame(pool_rows + joint)
    require(rows.query("reference=='U'").role.value_counts().to_dict()=={'M':356,'A':355,'dual':355},
            'unmatched fallback allocation pools')
    fields = ['allocation_change','truth_tv_full','truth_tv_reference','reserve_full','reserve_reference',
              'joint_within20_of_reference','full_shadow_given_U_psi','ref_shadow_given_U_psi']
    summaries = []
    collections = [('all', rows)] + [(f'D{d}', g) for d,g in rows.groupby('dimension')]
    for scope, subset in collections:
        for (role, ref), g in subset.groupby(['role','reference']):
            result = dict(scope=scope, role=role, reference=ref, n=len(g))
            for field in fields:
                if g[field].isna().all():
                    continue
                require(g[field].notna().all(), 'Unexpected missing fallback amounts')
                est, dist = paired_mean(g, g[[field]].to_numpy())
                result[field] = est[0]
                result[field+'_lo'], result[field+'_hi'] = estimate(dist[:,0])
            summaries.append(result)
    return rows, summaries


def main():
    run = Run(__doc__)
    ep = run.read('round3','results/I7-integration/endpoint-achievement.csv')
    inventory = run.read('round3','results/I2-external-evaluator-supplement/case-inventory.csv')[CASE + ['seed']]
    ep = ep.merge(inventory, on=CASE, how='left', validate='one_to_one')
    observed, obs_ledger, summary = actual(run, ep)
    ach = run.read('round4','results/B01-B04/achievement-joint-rows.csv').query("e0==.05")
    totals = ach.groupby('method').size()
    require(totals.eq(356).all() and not set(observed.key) & set(ach.key), 'Actual and simulated cohorts overlap')
    source = ep.query("package in ['E1','E2'] and outside_N>0").set_index(CASE).sort_index()
    current = ach.query("method=='full'").set_index(CASE).sort_index()
    require(current.index.equals(source.index) and np.allclose(current.psi,source.full_panel_psi,atol=1e-12,rtol=0)
            and np.allclose(current.psi_truth,source.truth_psi,atol=1e-12,rtol=0)
            and np.allclose(current.estimated_deviation,source.full_panel_error,atol=1e-12,rtol=0),
            'Simulated fallback not matched to the archived full panel and truth')
    table, diffs, risk, risk_diffs, cross = fit_risk_tables(ach)
    pool_rows, pool_summary = role_fallback(run, ach)
    run.finish({'actual-no-panel-cases':observed,'actual-no-panel-ledger':obs_ledger,
                'actual-no-panel-summary':[summary],'simulated-achievement':table,
                'simulated-achievement-paired':diffs,'simulated-role-rows':pool_rows,
                'simulated-role-summary':pool_summary,'asymmetric-risk':risk,
                'asymmetric-risk-paired':risk_diffs,'crossings':cross},
               {'actual_cases':4,'actual_seeds':2,'simulated_cases':356,'simulated_seeds':30,
                'truth_and_full_reproduced':True,'loss_identity_reproduced':True,
                'actual_summary':summary})


if __name__=='__main__':
    main()
