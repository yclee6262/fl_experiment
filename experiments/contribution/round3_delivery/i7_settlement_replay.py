"""Verify achievement-scaled settlement using saved tables and endpoint replies only."""
import argparse
import gzip
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

E0 = 0.05  # Illustrative only. Absolute error in the synthetic response units.
ROLE_BUDGET = 500
FULFILLED_FEE = 100
KEY = ["package", "key"]
ROLES = ("A", "M")


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def coefficient(error):
    return math.exp(-error / E0) if math.isfinite(error) and error >= 0 else math.nan


def split(cap, psi, gate):
    """Continuous ledger. A missing achievement estimate leaves attribution undefined."""
    if not math.isfinite(psi):
        return 0., math.nan, math.nan, cap
    released = cap * psi if gate else 0.
    achievement = cap * (1. - psi)
    settlement = 0. if gate else cap * psi
    assert math.isclose(released + achievement + settlement, cap, abs_tol=1e-10)
    return released, achievement, settlement, achievement + settlement


def integer_example(cap_units, psi, shares, ids):
    """Test-only candidate: floor the released pool, then apportion. No policy choice."""
    released = math.floor(cap_units * psi)
    quotas = [released * share for share in shares]
    paid = [math.floor(q) for q in quotas]
    order = sorted(range(len(ids)), key=lambda i: (-(quotas[i] - paid[i]), str(ids[i])))
    for i in order[:released - sum(paid)]:
        paid[i] += 1
    return paid, cap_units - released


def ledger_tests(allocate):
    result = {}

    def check(name, condition):
        assert condition, name
        result[name] = "PASS"

    check("range_and_strict_decrease_in_real_arithmetic", 0 < coefficient(.15) < coefficient(.05) < coefficient(0) == 1)
    check("scale_example_exp_minus_one", math.isclose(coefficient(.05), 1 / math.e))
    check("nonfinite_or_negative_error_unavailable", all(math.isnan(coefficient(x)) for x in [math.nan, math.inf, -1.]))
    check("extreme_finite_error_may_underflow_numerically", coefficient(100.) == 0.)
    shares = allocate([.03, -.2, .01])
    payment = shares[:-1] * split(500, .4, True)[0]
    check("common_scale_preserves_continuous_shares", np.allclose(payment / payment.sum(), shares[:-1]))
    fees = [100, 100, 100]
    for psi in (0, .4, 1):
        bonus, _, _, reserve = split(500, psi, True)
        assert math.isclose(sum(fees + list(shares[:-1] * bonus)) + reserve, 800)
    check("verified_base_fees_stay_separate_and_budget_balances", True)
    check("zero_error_is_ceiling_and_gate_stays_required", split(500, 1, True) == (500, 0, 0, 0)
          and split(500, 1, False) == (0, 0, 500, 500))
    check("one_pool_can_release_while_other_stays_reserved", split(500, .4, True) == (200, 300, 0, 300)
          and split(500, .4, False) == (0, 300, 200, 500))
    check("no_positive_score_and_zero_threshold", np.array_equal(allocate([0, 1e-10, -2]), [0, 0, 0, 1]))
    check("missing_scores_exclude_entire_pool", np.isnan(allocate([.1, math.nan])).all())
    check("K1_or_K0_with_unavailable_roles_cannot_release", all(split(500, .4, k >= 2)[0] == 0 for k in [0, 1]))
    missing = split(500, math.nan, True)
    check("unavailable_achievement_holds_pool_without_split", missing[0] == 0 and math.isnan(missing[1])
          and math.isnan(missing[2]) and missing[3] == 500)
    paid, reserve = integer_example(500, Fraction(503, 1000), [Fraction(1, 2)] * 2, ["9", "2"])
    check("illustrative_integer_conservation_and_id_tie_break", paid == [125, 126] and reserve == 249)
    check("zero_funded_pool", split(0, .4, True) == (0, 0, 0, 0))
    return result


def endpoint_data(roster, b01, panel, formal, costs, hashes):
    truth = b01.groupby(KEY).true_original.agg(["min", "max"])
    assert np.allclose(truth["min"], truth["max"], atol=1e-14, rtol=0)
    external = {}
    for key, rows in panel.groupby(KEY + ["agent_id"]):
        assert rows.original.nunique() == 1 and math.isfinite(rows.original.iloc[0]), key
        external.setdefault(key[:2], {})[int(key[-1])] = float(rows.original.iloc[0])
    cost = costs.set_index(KEY, verify_integrity=True)
    manifests = {}
    for exp in ("E1", "E2", "E3"):
        path = formal / exp / "manifest.json"
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
        manifests[exp] = json.loads(path.read_text())["outputs"]
    output = []
    for row in roster.itertuples(index=False):
        key = (row.package, row.key)
        path = formal / row.package / (row.key + ".json.gz")
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        assert digest == manifests[row.package][row.key], key
        case = json.loads(gzip.decompress(raw))
        ids = [int(i) for i in row.roster.split(",")]
        records = case["original_evaluation"]
        assert case["key"] == row.key and case["target"] == row.target and ids == case["roster"], key
        assert [rec["agent_id"] for rec in records] == ids and all(rec["error"] is None for rec in records), key
        assert case["status"] in ("valid", "incomplete_roles") and len(records) == row.k
        alpha = np.asarray(case["alpha"], dtype=float)
        assert (alpha >= 0).all() and math.isclose(alpha.sum(), 1.) and np.allclose(alpha, 1 / row.k, atol=1e-14, rtol=0)
        errors = [rec["loss"] for rec in records]
        assert all(math.isfinite(x) and x >= 0 for x in errors)
        full = float(alpha @ errors)
        x = np.asarray(case["endpoint"], dtype=float)
        assert x.shape == (row.dimension,) and np.isfinite(x).all()
        true_error = float(abs(x.sum() + (x[:-1] * x[1:]).sum() - row.target))
        assert math.isclose(true_error, truth.loc[key, "min"], abs_tol=1e-12, rel_tol=0), key
        forecasts = external.get(key, {})
        outside = [int(i) for i in row.unselected_qualified_ids.split(",")] if row.unselected_qualified_ids else []
        assert set(outside) == set(forecasts) and not set(ids) & set(outside), key
        ext = float(np.mean([abs(forecasts[i] - row.target) for i in outside])) if outside else math.nan
        selected = "external_u" if outside else "full_panel"
        work = cost.loc[key]
        assert work.k == len(ids) and work.target == row.target
        output.append(dict(package=row.package, key=row.key, team=row.team, target=row.target, dimension=row.dimension,
                           condition=work.cohort, rho=row.rho, roster=row.roster, K=row.k, outside_N=len(outside),
                           r=case.get("r"), w=case.get("w"), delivery_sha256=digest,
                           outside_status="saved_qualified_panel" if outside else
                           ("archived_E3_no_qualified_panel" if row.package == "E3" else "no_qualified_unselected_provider"),
                           full_panel_error=full, external_u_error=ext, truth_error=true_error,
                           full_panel_psi=coefficient(full), external_u_psi=coefficient(ext), truth_psi=coefficient(true_error),
                           offline_achievement_choice=selected,
                           original_search_calls=int(work.original_delivery_calls), A_search_calls=int(work.anchor_calls),
                           M_search_calls=int(work.model_calls), original_full_reply_calls=int(work.original_endpoint_calls),
                           saved_full_counterfactual_scoring_calls=int(work.anchor_peer_calls+work.anchor_own_calls+
                                                                       work.model_peer_calls+work.model_own_calls)))
    return pd.DataFrame(output)


def achievement_summary(cases):
    rows = []
    strata = [
        ("common_E1_E2", cases[cases.external_u_psi.notna()], ("external_u", "full_panel")),
        ("all_E1_E2", cases[cases.package.ne("E3")], ("full_panel",)),
        ("E1_E2_no_panel", cases[cases.package.ne("E3") & cases.external_u_psi.isna()], ("full_panel",)),
        ("all_E3", cases[cases.package.eq("E3")], ("full_panel",)),
    ]
    for scope, joined, evaluators in strata:
        by = ["package", "target", "dimension", "rho", "condition"]
        groups = [("overall", joined)]
        groups += [("package", g) for _, g in joined.groupby("package", sort=True)]
        groups += [("condition", g) for _, g in joined.groupby(by, sort=True)]
        for level, sample in groups:
            meta = dict(package="all", target="", dimension="", rho="", condition="")
            if level == "package":
                meta["package"] = sample.package.iloc[0]
            if level == "condition":
                meta.update({col: sample[col].iloc[0] for col in by})
            for method in (*evaluators, "truth"):
                error = sample[f"{method}_error"]
                psi = sample[f"{method}_psi"]
                difference = psi - sample.truth_psi
                rows.append(dict(scope=scope, level=level, **meta, evaluator=method, n=len(sample),
                                 mean_error=error.mean(), median_error=error.median(),
                                 mean_psi=psi.mean(), median_psi=psi.median(), psi_bias=difference.mean(),
                                 psi_MAE=difference.abs().mean(), psi_RMSE=math.sqrt((difference ** 2).mean()),
                                 n_above_truth=int((difference > 0).sum()), n_below_truth=int((difference < 0).sum()),
                                 mean_release_cap=ROLE_BUDGET * psi.mean(), release_cap_MAE=ROLE_BUDGET * difference.abs().mean()))
    return pd.DataFrame(rows)


def score_sources(b01, read_results):
    anchors = read_results("R2-anchor-supplement/anchor-scores.csv").rename(columns={"truth": "truth_score"})
    model = b01.rename(columns={"true_delta": "truth_score"})
    scores = pd.concat([s.assign(role=r) for r,s in [("A", anchors), ("M",model)]],ignore_index=True)
    index = KEY + ["role", "owner"]
    scores = scores.set_index(index, verify_integrity=True)
    exterior = read_results("I2-external-evaluator-supplement/base-arms.csv").set_index(index,verify_integrity=True)
    assert np.allclose(scores.loc[exterior.index, "truth_score"], exterior.truth, atol=1e-13, rtol=0)
    assert np.allclose(scores.loc[exterior.index, "full"], exterior.full, atol=1e-13, rtol=0)
    scores["external"] = exterior.saved_external.reindex(scores.index)
    return scores[["full","truth_score","external"]]


def replay_pools(cases, scores, saved_i2_allocations, allocate):
    pools, providers = [], []
    vectors = {}
    i2 = saved_i2_allocations.query("judge == 'U'").set_index(KEY + ["role"], verify_integrity=True)
    for case in cases.itertuples(index=False):
        ids = [int(i) for i in case.roster.split(",")]
        case_key = (case.package, case.key)
        preferred = case.offline_achievement_choice
        psi = getattr(case, preferred + "_psi")
        for role in ROLES:
            raw = scores.reindex([(*case_key,role, i) for i in ids])
            available = raw["external" if preferred == "external_u" else "full"].to_numpy()
            q = allocate(available)
            truth_q = allocate(raw.truth_score.to_numpy())
            valid = case.K >= 2 and np.isfinite(q).all()
            positive = valid and q[-1] == 0
            reason = "positive_allocation" if positive else ("no_positive_score" if valid else "required_score_missing_or_invalid")
            if case.K < 2:
                reason = "coalition_below_minimum"
            if preferred == "external_u" and valid:
                saved = np.asarray(json.loads(i2.loc[(*case_key,role),"vector"]))
                eids = [int(i) for i in i2.loc[(*case_key,role),"roster"].split(",")]
                if set(eids) != set(ids):
                    raise ValueError(f"Saved roster mismatch for {case_key}")
                expected = np.asarray([saved[eids.index(i)] for i in ids] + [saved[-1]])
                assert np.allclose(q, expected, atol=2e-12,rtol=0), (case_key,role,q,expected)
            # Unknown validation evidence is held in a separate conservative, no-release view.
            cap, ach_hold, settlement_hold, _ = split(ROLE_BUDGET, psi, positive)
            held = split(ROLE_BUDGET, psi, False)
            truth_factor_cap = ROLE_BUDGET * case.truth_psi if positive else 0.
            vectors[(*case_key, role)] = q
            pools.append(dict(package=case.package,key=case.key,role=role, target=case.target, condition=case.condition,
                              dimension=case.dimension,rho=case.rho,K=case.K,role_evaluator=preferred,
                              achievement_evaluator=preferred,psi=psi,truth_psi=case.truth_psi,role_budget=ROLE_BUDGET,
                              relative_status=reason,H_observed="unverified",release_under_missing_verification=held[0],
                              achievement_reserve_without_verification=held[1],
                              settlement_reserve_without_verification=held[2],total_reserve_without_verification=held[3],
                              conditional_assume_gate_pass_release=cap,conditional_achievement_reserve=ach_hold,
                              conditional_settlement_reserve=settlement_hold,
                              conditional_truth_factor_release_same_relative_allocation=truth_factor_cap,
                              conditional_factor_release_difference=cap-truth_factor_cap,
                              original_relative_tv_to_truth=float(np.abs(q-truth_q).sum()/2) if valid else math.nan))
            for i, owner in enumerate(ids):
                providers.append(dict(package=case.package,key=case.key,role=role,owner=owner,
                                      score=available[i],full_score=raw.full.iloc[i],external_u_score=raw.external.iloc[i],
                                      truth_score=raw.truth_score.iloc[i],relative_share=q[i] if valid else math.nan,
                                      relative_status=reason,conditional_bonus=cap*q[i] if positive else 0.,
                                      conditional_bonus_at_truth_factor=truth_factor_cap*q[i] if positive else 0.,
                                      bonus_under_missing_verification=0.,
                                      fee_if_fulfilled_example=FULFILLED_FEE if role=="A" else math.nan))
    return pd.DataFrame(pools), pd.DataFrame(providers), vectors


def distance(left, right):
    return float(np.abs(left - right).sum() / 2)


def scaled(q, factor):
    vector = factor * q
    vector[-1] += 1 - factor
    return vector


def stability(cases, vectors):
    e3 = cases.query("package == 'E3'")
    rows = []
    for (condition, target, team), group in e3.groupby(["condition", "target", "team"], sort=True):
        assert len(group) == 15 and {(r.r,r.w) for r in group.itertuples()} == {(i,j) for i in range(5) for j in range(3)}
        assert group.roster.nunique() == 1
        for left, right in combinations(group.sort_values(["r","w"]).itertuples(index=False), 2):
            assert left.offline_achievement_choice == right.offline_achievement_choice == "full_panel"
            a, b = left.full_panel_psi, right.full_panel_psi
            row = dict(condition=condition, target=target, team=team,
                       left=left.key, right=right.key, psi_left=a, psi_right=b,
                       unequal_psi=abs(a-b)>1e-12)
            ql, qr, pl, pr = [], [], [], []
            for role in ROLES:
                u, v = (vectors[("E3",k,role)] for k in (left.key,right.key))
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    row.update({f"{role}_{suffix}": math.nan for suffix in ["base_TV","adjusted_TV","reallocated_amount"]})
                    continue
                uu, vv = scaled(u,a), scaled(v,b)
                assert math.isclose(uu.sum(),1.) and math.isclose(vv.sum(),1.)
                row[f"{role}_base_TV"] = distance(u,v)
                row[f"{role}_adjusted_TV"] = distance(uu,vv)
                row[f"{role}_reallocated_amount"] = ROLE_BUDGET*distance(uu,vv)
                ql.append(u); qr.append(v); pl.append(uu); pr.append(vv)
            if len(ql)==len(ROLES):
                row["combined_base_TV"] = distance(np.mean(ql,axis=0),np.mean(qr,axis=0))
                row["combined_adjusted_TV"] = distance(np.mean(pl,axis=0),np.mean(pr,axis=0))
                row["combined_reallocated_amount"] = 2*ROLE_BUDGET*row["combined_adjusted_TV"]
                row["sum_role_reallocated_amount"] = row["A_reallocated_amount"]+row["M_reallocated_amount"]
            rows.append(row)
    pairs = pd.DataFrame(rows)
    fields = [c for c in pairs if c.endswith(("_TV","_amount"))]
    counts = ["A_base_TV","M_base_TV","combined_base_TV"]
    grouped = pairs.groupby(["condition","target","team"])
    summary = grouped[fields].mean().join(grouped[counts].count().add_suffix("_pairs")).reset_index()
    by_cohort = summary.groupby(["condition","target"])[fields].mean()
    by_cohort = by_cohort.join(summary.groupby(["condition","target"])[[x+"_pairs" for x in counts]].sum())
    return pairs, summary, by_cohort.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("round3", "experiment", "output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    args.round3 = args.round3.resolve()
    args.experiment = args.experiment.resolve()
    if args.output.exists():
        parser.error("output directory already exists")
    stats_module = args.experiment / "experiments/contribution/whole_task_roles/formal/statistics.py"
    sys.path.insert(0,str(args.experiment))
    from experiments.contribution.whole_task_roles.formal.statistics import allocate
    checks = ledger_tests(allocate)
    root = args.round3 / "results"
    paths = {}
    def read_results(name, **kwargs):
        path=root/name
        paths[str(path)] = sha256(path.read_bytes()).hexdigest()
        return read(path,**kwargs)
    roster=read_results("A03-case-inventory.tsv",sep="\t",keep_default_na=False)
    b01=read_results("R3-B1/B01-arms.csv")
    panel=read_results("I2-external-evaluator-supplement/endpoint-predictions.csv")
    stage=args.experiment/"outputs/round2_revision/stage4_v1"
    costs_path=stage/"W3_per_case.csv"
    costs=read(costs_path)
    for path in (costs_path,stats_module):
        paths[str(path)] = sha256(path.read_bytes()).hexdigest()
    paths[str(args.round3 / "scripts" / Path(__file__).name)] = sha256(Path(__file__).read_bytes()).hexdigest()
    cases=endpoint_data(roster,b01,panel,args.experiment/"outputs/round2_whole_task_roles/formal_v1",costs,paths)
    assert cases.groupby("package").size().to_dict()=={"E1":180,"E2":180,"E3":600}
    assert cases.groupby("package").external_u_psi.count().to_dict()=={"E1":178,"E2":178,"E3":0}
    scores=score_sources(b01,read_results)
    pools, providers, vectors=replay_pools(cases,scores,
        read_results("I2-external-evaluator-supplement/pool-allocations.csv").merge(
            read_results("I2-external-evaluator-supplement/case-inventory.csv")[KEY+["roster"]],
            on=KEY,validate="many_to_one"),allocate)
    assert len(pools)==1920 and len(providers)==8136
    assert pools.relative_status.eq("required_score_missing_or_invalid").sum()==6
    assert np.allclose(pools.conditional_assume_gate_pass_release+pools.conditional_achievement_reserve+
                       pools.conditional_settlement_reserve,pools.role_budget)
    pool_keys=KEY+["role"]
    conditional=providers.groupby(pool_keys).conditional_bonus.sum()
    assert np.allclose(conditional.reindex(pools.set_index(pool_keys).index),pools.conditional_assume_gate_pass_release)
    pairs, teams, stability_conditions=stability(cases,vectors)
    assert len(pairs)==4200 and teams.shape[0]==40
    pools["relative_valid"] = pools.relative_status.ne("required_score_missing_or_invalid")
    pools["positive_configuration"] = pools.relative_status.eq("positive_allocation")
    outcomes=(pools.groupby(["package","role","role_evaluator"],as_index=False)
        .agg(pools=("key","size"),relative_valid=("relative_valid","sum"),positive=("positive_configuration","sum"),
             mean_conditional_release=("conditional_assume_gate_pass_release","mean"),
             mean_achievement_reserve=("conditional_achievement_reserve","mean"),
             mean_settlement_reserve_if_gate_pass=("conditional_settlement_reserve","mean"),
             mean_abs_factor_dollar_error=("conditional_factor_release_difference",lambda d:d.abs().mean())))
    cost_summary=cases.groupby("package",as_index=False)[["original_search_calls","A_search_calls","M_search_calls",
                   "original_full_reply_calls","saved_full_counterfactual_scoring_calls"]].sum()
    ext_cost=read_results("I2-external-evaluator-supplement/case-cost.csv")
    ext_cost=ext_cost.groupby("package",as_index=False)[["after_shared_base_logical_samples","observed_case_endpoint_samples"]].sum()
    cost_summary=cost_summary.merge(ext_cost,on="package",how="left")
    results={"endpoint-achievement":cases,"achievement-by-condition":achievement_summary(cases),"role-pool-ledger":pools,
             "provider-conditional-amounts":providers,"ledger-summary":outcomes,"e3-m1-paired-tv":pairs,
             "e3-m1-team-tv":teams,"e3-m1-tv-by-condition":stability_conditions,"historical-costs":cost_summary}
    args.output.mkdir(parents=True)
    for name, frame in results.items():
        frame.to_csv(args.output/(name+".csv"),index=False,na_rep="NA")
    receipt=dict(input_sha256=paths, raw_deliveries_validated_against_manifests=len(cases),
                 output_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.csv"))},
                 checks=checks, E0=E0,E0_status="illustrative",budget_per_role=ROLE_BUDGET,
                 assumed_basic_fee=FULFILLED_FEE, actual_payout_verification="not observed",
                 new_searches=0,new_model_queries=0,python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,
                 output_rows={k:len(v) for k,v in results.items()})
    (args.output/"verification.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"rows":receipt["output_rows"],"synthetic_checks":len(checks)},indent=2))


if __name__=="__main__":
    main()
