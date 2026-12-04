"""Build reproducible descriptive results and query projections from the pilot records."""

from collections import defaultdict
import csv
from statistics import fmean, median

from experiments.baselines.round2_followups.common import atomic_json
from experiments.contribution.whole_task_roles.method import IDENTITY_TOL, ROLES


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def numeric_sign(value):
    if value is None:
        return None
    return 1 if value > IDENTITY_TOL else -1 if value < -IDENTITY_TOL else 0


def make_tables(cases):
    case_rows, score_rows = [], []
    for case in cases:
        for owner in case["roles"]:
            for role, data in owner["roles"].items():
                run, start, scores = (data.get(field, {}) for field in ("search", "start", "scores"))
                peer, full = scores.get("peer_delta"), scores.get("full_delta")
                sign, full_sign = numeric_sign(peer), numeric_sign(full)
                score_rows.append(dict(
                    case=case["key"], dimension=case["dimension"], rho=case["rho"], engine=case["engine"],
                    delivery=case["delivery"], size=case["k"], owner=owner["owner"], role=role,
                    status=data["status"], invalid_reason=data.get("reason"), peer_score=peer, full_score=full,
                    own_loss_change=scores.get("own_delta"), peer_sign=sign, full_sign=full_sign,
                    sign_changes=None if None in (sign, full_sign) else sign != full_sign,
                    projection_kind=start.get("projection_kind"), projection_distance=start.get("projection_distance"),
                    projection_moved=start.get("moved"), numerical_repair=start.get("numerical_repair"),
                    domain_rank=start.get("rank"), panels=run.get("panel_evaluations", 0),
                    search_queries=run.get("model_queries", 0),
                    peer_queries=len(data.get("endpoint_peer", [])),
                    diagnostic_queries=len(data.get("endpoint_owner_diagnostic", [])),
                    optimizer_success=run.get("optimizer_success"), stop_reason=run.get("stop_reason"),
                    elapsed_search=run.get("seconds", 0.0), elapsed_setup=data.get("setup_seconds", 0.0),
                    elapsed_scoring=data.get("scoring_seconds", 0.0)))
        valid = sum(r["status"] == "valid" for r in score_rows if r["case"] == case["key"])
        case_rows.append(dict(case=case["key"], dimension=case["dimension"], rho=case["rho"], engine=case["engine"],
            delivery=case["delivery"], size=case["k"], status=case["status"],
            valid_roles=valid, planned_roles=3*case["k"], exact_replay=all(case["replay_checks"].values())
                if case["replay_checks"] else False, replay_queries=(case["replay"] or {}).get("model_queries", 0),
            original_dual_archived=case["historical_dual_queries"], baseline_scoring=len(case["original_evaluation"]),
            seconds=case["seconds"]))
    return case_rows, score_rows


def stats(roles):
    good = [r for r in roles if r["status"] == "valid"]
    values = [r["peer_score"] for r in good]
    full = [r["full_score"] for r in good if r["full_score"] is not None]
    return dict(valid=len(good), planned=len(roles), signed_negative=sum(r["peer_sign"] == -1 for r in good),
                signed_zero=sum(r["peer_sign"] == 0 for r in good), signed_positive=sum(r["peer_sign"] == 1 for r in good),
                peer_min=min(values, default=None), peer_median=median(values) if values else None,
                peer_max=max(values, default=None), peer_mean=fmean(values) if values else None,
                full_median=median(full) if full else None, scores_with_full_diagnostic=len(full),
                mean_abs_evaluator_difference=(fmean(abs(r["peer_score"]-r["full_score"]) for r in good if r["full_score"] is not None)
                                               if full else None),
                sign_class_changes=sum(r["sign_changes"] is True for r in good),
                total_panels=sum(r["panels"] for r in roles), mean_panels=fmean(r["panels"] for r in roles),
                query_min=min(r["search_queries"] for r in roles), query_max=max(r["search_queries"] for r in roles),
                search_queries=sum(r["search_queries"] for r in roles),
                peer_endpoint_queries=sum(r["peer_queries"] for r in roles),
                own_diagnostic_queries=sum(r["diagnostic_queries"] for r in roles),
                projected_starts=sum(r["projection_moved"] is True for r in roles),
                exhausted=sum(r["stop_reason"]=="budget_exhausted" for r in roles))


def project_population(population, cases, scores):
    rates = defaultdict(list)
    for row in scores:
        rates[row["engine"], row["dimension"], row["role"]].append(row["panels"]/200)
        rates[row["engine"], None, row["role"]].append(row["panels"]/200)
    groups = defaultdict(list)
    for item in population:
        if item["k"] >= 2:
            groups[item["dimension"], item["rho"], item["engine"]].append(item)
    forecast = []
    for (dimension,rho,engine), group in sorted(groups.items()):
        ks = [row["k"] for row in group]
        fractions = {role:fmean(rates.get((engine,dimension,role), rates[engine,None,role])) for role in ROLES}
        sums = {role:sum(k*(k if role=="anchor" else k-1)*200 for k in ks) for role in ROLES}
        forecast.append(dict(dimension=dimension,rho=rho,engine=engine,cases=len(group),
            fraction_basis="same_dimension_and_branch" if (engine,dimension,"anchor") in rates else "branch_pooled",
            **{f"{role}_mean_panel_fraction":fractions[role] for role in ROLES},
            **{f"{role}_projected_search":sums[role]*fractions[role] for role in ROLES},
            **{f"{role}_search_cap":sums[role] for role in ROLES},
            baseline_replay_queries=sum(r["historical_winner_queries"] for r in group),
            shared_original_scoring=sum(ks), peer_scoring_cap=sum(3*k*(k-1) for k in ks),
            own_diagnostic_cap=sum(3*k for k in ks)))
    pilot_queries = (sum(r["replay_queries"]+r["baseline_scoring"] for r in cases)
                     +sum(r["search_queries"]+r["peer_queries"]+r["diagnostic_queries"] for r in scores))
    search_forecast = {role:round(sum(row[f"{role}_projected_search"] for row in forecast)) for role in ROLES}
    base = sum(r["baseline_replay_queries"] for r in forecast)
    endpoint = sum(r["shared_original_scoring"]+r["peer_scoring_cap"]+r["own_diagnostic_cap"] for r in forecast)
    cap = {role:sum(row[f"{role}_search_cap"] for row in forecast) for role in ROLES}
    expected = sum(search_forecast.values())+base+endpoint
    seconds_per_query = sum(r["seconds"] for r in cases)/pilot_queries if pilot_queries else None
    return forecast, dict(cases=sum(r["cases"] for r in forecast),
        historical_winner_replay=base, endpoint_queries=endpoint, role_search_forecast=search_forecast,
        projected_with_replay_and_scoring=expected, role_search_cap=cap,
        cap_with_archived_replay_and_scoring=sum(cap.values())+base+endpoint,
        hard_cap_including_replay=sum(cap.values())+sum(200*r["k"] for r in population if r["k"]>=2)+endpoint,
        estimated_local_serial_seconds=None if seconds_per_query is None else expected*seconds_per_query)


def summarize(cases, population, output):
    case_rows, score_rows = make_tables(cases)
    role_rows = [dict(role=role, **stats([r for r in score_rows if r["role"]==role])) for role in ROLES]
    delivery_rows = []
    for delivery in sorted({c["delivery"] for c in case_rows}):
        members = [c for c in case_rows if c["delivery"]==delivery]
        group = [r for r in score_rows if r["delivery"]==delivery]
        delivery_rows.append(dict(delivery=delivery, cases=len(members),
            exact_replay=sum(c["exact_replay"] for c in members),
            complete_cases=sum(c["status"]=="valid" for c in members), **stats(group)))
    forecast, projected = project_population(population,case_rows,score_rows)
    for name, rows in (("cases",case_rows),("scores",score_rows),("by_role",role_rows),
                       ("by_delivery",delivery_rows),("projection_to_180",forecast)):
        write_csv(output/f"{name}.csv",rows)
    grand = stats(score_rows)
    archived = sum(c["original_dual_archived"] for c in case_rows)
    replay = sum(c["replay_queries"] for c in case_rows)
    base = sum(c["baseline_scoring"] for c in case_rows)
    new = replay+base+grand["search_queries"]+grand["peer_endpoint_queries"]+grand["own_diagnostic_queries"]
    summary = dict(cases=len(cases), complete_cases=sum(c["status"]=="valid" for c in case_rows),
        exact_replay=sum(c["exact_replay"] for c in case_rows), total=grand,
        by_role=role_rows, by_delivery=delivery_rows,
        cost=dict(historical_original_dual=archived, replay_new=replay,
                  role_searches_new=grand["search_queries"], fresh_shared_original_scoring=base,
                  counterfactual_peer_scoring=grand["peer_endpoint_queries"],
                  full_diagnostic_additional=grand["own_diagnostic_queries"], new_total=new,
                  sequential_case_seconds=sum(c["seconds"] for c in case_rows)),
        projection=projected)
    atomic_json(output/"summary.json",summary)
    return summary
