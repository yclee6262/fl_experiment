"""Verify frozen deliveries and summarize qualified and fixed-roster comparisons."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from experiments.alpha.small_shifts.eu_supplement.run import PROTOCOL, require, verify_hashes
from experiments.baselines.nonzero_subspace.run import h
from experiments.baselines.paired_benchmark.run import sha
from experiments.baselines.round2_followups.analyze import comparison, paired, write
from experiments.baselines.round2_followups.common import ROOT, atomic_json, read

METHODS = ("U", "Q", "EU")
CONTRASTS = (("Q", "U"), ("EU", "U"), ("Q", "EU"))


def check_search(row, target, weights):
    """Check best observed endpoints, query counts and truth from saved events."""
    events = [event for event in row["events"] if event["counted"]]
    require(row["panel_budget"] == 400 and row["per_engine_budget"] == 200
            and len(events) == row["panel_evaluations"], "Wrong budget or panel count")
    weights = np.asarray(weights)
    weights = weights / weights.sum()
    bests = []
    for branch in ("coefficient", "custom"):
        branch_events = [event for event in events if event["engine"] == branch]
        require(len(branch_events) <= 200, "Branch exceeded cap")
        for event in branch_events:
            if event["loss"] is None:
                continue
            require(np.max(np.abs(event["X"])) <= 1 and
                    event["loss"] == float(weights @ np.abs(np.asarray(event["predictions"]) - target)),
                    "Incorrect search loss")
        finite = [event for event in branch_events if event["loss"] is not None]
        if finite:
            bests.append(min(finite, key=lambda event: event["loss"]))
    require(row["model_queries"] == sum(event["model_queries"] for event in events), "Incorrect search query total")
    require(row["transmitted_bytes"] == 8 * row["model_queries"] + 4 * sum(len(e["predictions"]) for e in events),
            "Incorrect numerical payload")
    if bests:
        best = min(bests, key=lambda event: event["loss"])
        require(row["status"] == "valid" and row["chosen_engine"] == best["engine"]
                and row["X"] == best["X"] and row["loss"] == best["loss"]
                and row["truth_error"] == abs(h(row["X"]) - target), "Incorrect delivery")
    else:
        require(row["status"] == "no_valid_endpoint" and row["truth_error"] is None, "Invalid delivery handling")


def read_trials(run):
    prep = read(run / "preflight.json")
    manifest = read(run / "search/manifest.json")
    require(sha(PROTOCOL) == prep["protocol_sha256"] == manifest["protocol_sha256"], "Spec binding differs")
    require(manifest["status"] == "complete" and len(manifest["jobs"]) == 90
            and set(manifest["jobs"]) == set(manifest["completed"]), "Incomplete supplemental experiment")
    verify_hashes(manifest["sources"] | manifest["code"])
    source = ROOT / prep["protocol"]["original_run"]
    cases, weights, preparation = [], [], []
    for registered in prep["cases"]:
        key = f"seed{registered['seed']}"
        new_path = run / "search" / f"{key}.json"
        old_path = source / f"{key}.json"
        require(manifest["completed"][key] == sha(new_path), f"Result checksum mismatch {key}")
        new, old = read(new_path), read(old_path)
        require(new["original_case_sha256"] == sha(old_path) and new["seed"] == old["seed"]
                and new["ids"] == old["ids"] and new["source_artifact"] == old["source_artifact"], "Paired binding differs")
        for b, new_b, saved in zip(old["offsets"], new["offsets"], registered["offsets"]):
            require(all(new_b[k] == saved[k] for k in saved) and b["bias"] == new_b["offset"], "Original offset or fit binding differs")
            all_pass = all(b["qualified"])
            owner = old["ids"].index(b["owner_id"])
            k = len(old["ids"])
            require(all_pass == saved["eligible"] and b["owner_id"] == saved["owner_id"], "Qualification changed")
            common = dict(seed=old["seed"], offset=b["bias"], qualified=all_pass, owner_id=b["owner_id"], K=k)
            for method, alpha in saved["weights"].items():
                relative = k * alpha[owner]
                eff = float(1 / np.sum(np.square(alpha)))
                weights.append(dict(**common, method=method, owner_blind_mse=b["mse"][owner],
                                    owner_alpha=alpha[owner], owner_relative_uniform=relative,
                                    owner_downweight_pct=100 * (1 - relative),
                                    other_1_alpha=alpha[(owner + 1) % k], other_2_alpha=alpha[(owner + 2) % k],
                                    effective_models=eff, normalized_effective_models=eff / k,
                                    ensemble_blind_mse=saved["ensemble_mse"][method],
                                    fit_success=(not saved["eu_audit"]["fallback_reason"]) if method in ("E", "EU") else None,
                                    fit_fallback=saved["eu_audit"]["fallback_reason"] if method in ("E", "EU") else None))
            preparation.append(dict(**common, blind_requests=b["blind_requests"], blind_samples=b["blind_samples"],
                                    gate_checks=sum(g["inverse"]["X"] is not None for g in b["qualification"]),
                                    anchor_checks=sum(p["inverse"]["X"] is not None for t in b["targets"] for p in t["proposals"])))
            require(len(new_b["searches"]) == len(b["targets"]) == 2, "Missing target")
            for trial, result in zip(b["targets"], new_b["searches"]):
                require(trial["target"] == result["target"], "Target changed")
                check_search(result, trial["target"], saved["weights"]["EU"])
                cases.append(dict(**common, target=trial["target"], rows={**trial["rows"], "EU": result},
                                  weights={m: a[owner] for m, a in saved["weights"].items()}))
    require(len(cases) == 540 and sum(x["qualified"] for x in cases) == 502, "Unexpected trial counts")
    return prep, manifest, cases, weights, preparation


def mean(values):
    return float(np.mean(values)) if values else None


def group_cases(cases, spec):
    for population in ("qualified", "fixed_roster"):
        for offset in spec["offsets"]:
            for target in spec["targets"]:
                rows = [x for x in cases if x["offset"] == offset and x["target"] == target
                        and (x["qualified"] or population == "fixed_roster")]
                yield population, offset, target, rows


def paired_analysis(cases, prep):
    spec = prep["protocol"]
    stats = spec["analysis"]
    table_a, summaries, pairs = [], [], []
    for population, offset, target, rows in group_cases(cases, spec):
        family_prefix = "F" if population == "qualified" else "D"
        original_population = "qualified_fixed_roster" if population == "qualified" else population
        current = [x for x in rows if all(x["rows"][m]["truth_error"] is not None for m in METHODS)]
        common_seeds = {x["seed"] for x in current}
        tags = dict(population=population, offset=offset, target=target)
        wide = dict(**tags, planned_n=len(rows), common_valid_n=len(current))
        for m in METHODS:
            wide[f"{m}_valid_n"] = sum(x["rows"][m]["truth_error"] is not None for x in rows)
            wide[f"{m}_mean_error"] = mean([x["rows"][m]["truth_error"] for x in current])
        for left, right in CONTRASTS:
            label = f"{left}-{right}"
            paired_rows = [paired(x["seed"], x["rows"][left], x["rows"][right], qualified=x["qualified"],
                                  common_valid=x["seed"] in common_seeds) for x in rows]
            pairs.extend(dict(**tags, contrast=label, **pair) for pair in paired_rows)
            common = [dict(pair, delta=pair["delta"] if pair["common_valid"] else None) for pair in paired_rows]
            family = family_prefix + ("1" if label == "Q-U" else "2")
            if label == "Q-U":
                value = next(x for x in prep["original_comparisons"] if x["population"] == original_population
                             and x["bias"] == offset and x["target"] == target)
                primary = {k: v for k, v in value.items() if k not in ("population", "bias", "target")}
            else:
                primary = comparison(common, spec["families"][family], stats)
            sensitivity = comparison(common, spec["families"][family_prefix + "3"], stats)
            for key, result, records in ((family, primary, paired_rows if label == "Q-U" else common),
                                          (family_prefix + "3", sensitivity, common)):
                valid = [x["delta"] for x in records if x["delta"] is not None]
                tol = stats["tie_absolute_tolerance"]
                win = sum(v < -tol for v in valid)
                loss = sum(v > tol for v in valid)
                tie = len(valid) - win - loss
                n = len(valid)
                ref = result["baseline_mean"]
                normalized = dict(relative_improvement_pct=-100 * result["estimate"] / ref if ref else None,
                                  descriptive_relative_error_low_pct=100 * result["adjusted_low"] / ref if ref else None,
                                  descriptive_relative_error_high_pct=100 * result["adjusted_high"] / ref if ref else None)
                summaries.append(dict(**tags, family=key, contrast=label, **result, **normalized,
                                      wins=win, losses=loss, ties=tie, win_pct=100*win/n if n else None,
                                      loss_pct=100*loss/n if n else None, tie_pct=100*tie/n if n else None))
            for name, value in (("mean_difference", primary["estimate"]), ("adjusted_low", primary["adjusted_low"]),
                                ("adjusted_high", primary["adjusted_high"]), ("all18_adjusted_low", sensitivity["adjusted_low"]),
                                ("all18_adjusted_high", sensitivity["adjusted_high"])):
                wide[f"{label}_{name}"] = value
        table_a.append(wide)
    return table_a, summaries, pairs


def distribution(values):
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    return dict(mean=float(np.mean(values)), q1=float(q1), median=float(median), q3=float(q3),
                minimum=float(min(values)), maximum=float(max(values)))


def weight_tables(weights, spec):
    out = []
    metrics = ("owner_blind_mse", "owner_alpha", "owner_relative_uniform", "owner_downweight_pct",
               "effective_models", "normalized_effective_models", "ensemble_blind_mse")
    for population in ("qualified", "fixed_roster"):
        for offset in spec["offsets"]:
            for method in ("U", "Q", "E", "EU"):
                rows = [r for r in weights if r["offset"] == offset and r["method"] == method
                        and (r["qualified"] or population == "fixed_roster")]
                for key in (*metrics, "unshifted_alpha"):
                    values = ([r[name] for r in rows for name in ("other_1_alpha", "other_2_alpha")]
                              if key == "unshifted_alpha" else [r[key] for r in rows])
                    out.append(dict(population=population, offset=offset, method=method, metric=key,
                                    unique_seed_offset_n=len(rows), values_n=len(values), **distribution(values)))
    return out


def descriptive_diagnostics(cases, spec):
    records = []
    for pop, offset, target, group in group_cases(cases, spec):
        valid = [x for x in group if all(x["rows"][m]["truth_error"] is not None for m in METHODS)]
        for m in METHODS:
            x = [v["weights"][m] for v in valid]
            y = [v["rows"][m]["truth_error"] for v in valid]
            rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
            records.append(dict(population=pop, offset=offset, target=target, method=m, n=len(valid),
                                owner_weight_vs_truth_error_spearman=rho))
    return records


def cost_tables(cases, preparation, spec):
    summary, groups, prep = [], [], []
    init = {"U": "Roster size", "Q": "Saved individual blind-test MSEs",
            "EU": "Saved blind-test predictions and labels; one SLSQP fit per seed-offset"}
    metrics = ("panel_evaluations", "model_queries", "transmitted_bytes")
    for pop in ("qualified", "fixed_roster"):
        pr = [row for row in preparation if row["qualified"] or pop == "fixed_roster"]
        tasks = [row for row in cases if row["qualified"] or pop == "fixed_roster"]
        prep.append(dict(population=pop, shared_seed_offsets=len(pr), target_tasks=len(tasks),
                         **{k: sum(r[k] for r in pr) for k in ("blind_requests", "blind_samples", "gate_checks", "anchor_checks")}))
        for m in METHODS:
            searches = [r["rows"][m] for r in tasks]
            summary.append(dict(population=pop, method=m, tasks=len(tasks), initialization_inputs=init[m],
                                incremental_initialization_model_queries=0, incremental_initialization_numeric_bytes=0,
                                ensemble_fits=len(pr) if m == "EU" else 0,
                                new_searches=len(tasks) if m == "EU" else 0,
                                **{f"total_{k}": sum(x[k] for x in searches) for k in metrics},
                                **{f"mean_{k}": mean([x[k] for x in searches]) for k in metrics}))
    for pop, offset, target, rows in group_cases(cases, spec):
        for m in METHODS:
            searches = [x["rows"][m] for x in rows]
            groups.append(dict(population=pop, offset=offset, target=target, method=m, n=len(rows),
                               valid=sum(x["status"] == "valid" for x in searches),
                               **{f"mean_{k}": mean([x[k] for x in searches]) for k in metrics}))
    return summary, groups, prep


def figures(output, comparisons, weights):
    rows = [x for x in comparisons if x["population"] == "qualified" and x["family"] in ("F1", "F2")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.1), sharey=True, sharex=True, layout="constrained")
    color = ("#28579a", "#188575", "#9a5730")
    for i, (left, right) in enumerate(CONTRASTS):
        ax = axes[i]
        contrast = f"{left}-{right}"
        rs = [r for r in rows if r["contrast"] == contrast]
        estimate, lo, hi = [np.asarray([r[k] for r in rs]) for k in ("estimate", "adjusted_low", "adjusted_high")]
        ax.errorbar(estimate, range(len(rs)), xerr=[estimate - lo, hi - estimate], color=color[i],
                    capsize=3, fmt="o", markersize=4)
        ax.axvline(0, color="0.4", linewidth=0.9, linestyle="--")
        ax.set_yticks(range(len(rs)), [f'{r["offset"]:+.1f} / {r["target"]:+.1f} (n={r["valid_n"]})' for r in rs])
        ax.set_title(f"{left} − {right} · {'F1' if i == 0 else 'F2'}")
        ax.grid(axis="y", alpha=.2)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Offset / target")
    fig.supxlabel("Paired true-error difference (negative favors the first rule)")
    fig.suptitle("Qualified rosters · 95% Bonferroni family intervals")
    fig.savefig(output / "figure_a_forest.pdf")
    fig.savefig(output / "figure_a_forest.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.15), layout="constrained")
    shifts = (0.1, 0.2, 0.3)
    for method, move, tone in (("Q", -.16, color[0]), ("EU", .16, color[1])):
        data = [[r["owner_relative_uniform"] for r in weights if r["qualified"]
                 and r["method"] == method and r["offset"] == shift] for shift in shifts]
        ax.boxplot(data, positions=np.arange(3) + move, widths=.25, patch_artist=True,
                   boxprops={"facecolor": tone, "alpha": .32}, medianprops={"color": tone},
                   flierprops={"marker": ".", "markersize": 3}, labels=[method]*3)
        ax.plot([], [], color=tone, linewidth=7, alpha=.55, label=method)
    ax.axhline(1, color="0.4", linestyle="--", linewidth=1, label="Uniform")
    ax.axhline(.5, color="0.47", linestyle=":", linewidth=1, label="EU lower bound")
    ax.set_xticks(range(3), [f"+{b:.1f} (n={n})" for b, n in zip(shifts, (90, 90, 71))])
    ax.set(xlabel="Single-model offset", ylabel="Shifted model weight relative to uniform (K × α)",
           title="Qualified rosters · one observation per seed and offset")
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(output / "figure_b_weights.pdf")
    fig.savefig(output / "figure_b_weights.png", dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    require(not args.output_dir.exists(), "Analysis output already exists")
    prep, manifest, cases, weights, preparation = read_trials(args.source)
    spec = prep["protocol"]
    a, stats, pairs = paired_analysis(cases, prep)
    b = weight_tables(weights, spec)
    c, cost_groups, common_prep = cost_tables(cases, preparation, spec)
    summaries = descriptive_diagnostics(cases, spec)
    results = (
        ("table_a_decision_quality", a), ("table_b_weight_distributions", b), ("table_c_cost", c),
        ("all_contrasts", stats), ("paired_errors", pairs), ("weights_by_seed_offset", weights),
        ("weight_error_spearman", summaries), ("search_cost_by_condition", cost_groups),
        ("shared_qualification_and_anchor_cost", common_prep))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in results:
        write(args.output_dir / f"{name}.csv", rows)
    figures(args.output_dir, stats, weights)
    atomic_json(args.output_dir / "acceptance.json", dict(
        status="complete", source_manifest_sha256=sha(args.source / "search/manifest.json"),
        preflight_sha256=sha(args.source / "preflight.json"), protocol_sha256=sha(PROTOCOL),
        analysis_sha256=sha(Path(__file__)), cases=len(cases), qualified_cases=sum(x["qualified"] for x in cases),
        valid_by_method={m: sum(x["rows"][m]["status"] == "valid" for x in cases) for m in METHODS},
        families=dict(Counter(x["family"] for x in stats)), new_analysis_model_queries=0,
        all_eu_search_model_queries=sum(x["rows"]["EU"]["model_queries"] for x in cases),
        artifact_sha256={path.name: sha(path) for path in sorted(args.output_dir.iterdir())}))
    print("Verified 540 EU deliveries or retained failures and wrote all six statistical families.")


if __name__ == "__main__":
    main()
