"""Check saved contrast orientation, eligibility and bootstrap tail resolution."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binom

from experiments.alpha.small_shifts.eu_supplement.run import require
from experiments.baselines.paired_benchmark.run import sha
from experiments.baselines.round2_followups.common import atomic_json, read


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def check(run, analysis):
    prep = read(run / "preflight.json")
    receipt = read(analysis / "acceptance.json")
    main = rows(analysis / "all_contrasts.csv")
    raw = rows(analysis / "paired_errors.csv")
    spec = prep["protocol"]
    require(receipt["source_manifest_sha256"] == sha(run / "search/manifest.json")
            and receipt["preflight_sha256"] == sha(run / "preflight.json"), "Analysis source binding differs")
    require(all(sha(analysis / path) == digest for path, digest in receipt["artifact_sha256"].items()),
            "Generated result checksum differs")
    require(Counter(x["family"] for x in main) == spec["families"], "Family sizes differ")
    for r in main:
        sample = [x for x in raw if all(x[k] == r[k] for k in ("population", "offset", "target", "contrast"))]
        if r["population"] == "qualified":
            require(all(x["qualified"] == "True" for x in sample), "Rejected roster in primary population")
        valid = [x for x in sample if x["delta"] and (r["family"].endswith("1") or x["common_valid"] == "True")]
        require(len(sample) == int(r["planned_n"]) and len(valid) == int(r["valid_n"]), "Comparison denominator differs")
        if not valid:
            continue
        deltas = np.array([float(x["method_error"]) - float(x["baseline_error"]) for x in valid])
        require(np.array_equal(deltas, [float(x["delta"]) for x in valid])
                and float(r["estimate"]) == float(deltas.mean()), "Contrast is inconsistent")
        tol = spec["analysis"]["tie_absolute_tolerance"]
        require((sum(deltas < -tol), sum(deltas > tol), sum(abs(deltas) <= tol))
                == (int(r["wins"]), int(r["losses"]), int(r["ties"])), "Win/loss/tie count differs")
        ref = np.mean([float(x["baseline_error"]) for x in valid])
        if ref:
            require(np.isclose(-100 * deltas.mean() / ref, float(r["relative_improvement_pct"]), rtol=0, atol=1e-12),
                    "Relative mean-error scale differs")

    # Check quantile resolution on the closest qualified F3 upper endpoint.
    # The interval below measures Monte Carlo uncertainty in the bootstrap
    # quantile, using the same draws and without changing the registered inference.
    b = spec["analysis"]["replicates"]
    stats = [r for r in main if r["family"] == "F3" and r["adjusted_high"]]
    nearest = min(stats, key=lambda r: abs(float(r["adjusted_high"])))
    key = ("population", "offset", "target", "contrast")
    delta = np.array([float(x["delta"]) for x in raw if x["common_valid"] == "True"
                      and all(x[k] == nearest[k] for k in key)])
    rng = np.random.default_rng(spec["analysis"]["seed"])
    n = len(delta)
    draws = np.empty(b)
    for start in range(0, b, 2000):
        stop = min(start + 2000, b)
        draws[start:stop] = rng.multinomial(n, np.full(n, 1/n), size=stop-start) @ delta / n
    p = 1 - 0.025 / spec["families"]["F3"]
    endpoint = float(np.quantile(draws, p))
    require(endpoint == float(nearest["adjusted_high"]), "Independent closest F3 quantile differs")
    draws.sort()
    lo, hi = binom.ppf([0.025, 0.975], b, p).astype(int)
    mc = [float(draws[max(lo-1, 0)]), float(draws[min(hi, b-1)])]
    return dict(status="pass", result_rows=len(main), paired_rows=len(raw), families=spec["families"],
                source_acceptance_sha256=sha(analysis / "acceptance.json"), added_model_queries=0,
                closest_f3_upper_quantile=dict(**{k: nearest[k] for k in key}, estimated=endpoint,
                    bootstrap_draws=b, expected_draws_above_quantile=b*(1-p),
                    rank_based_monte_carlo_95_interval=mc, interpretation="Precision of the numerical quantile only"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--analysis", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    require(not args.output.exists(), "Verification output already exists")
    atomic_json(args.output, check(args.source, args.analysis))


if __name__ == "__main__":
    main()
