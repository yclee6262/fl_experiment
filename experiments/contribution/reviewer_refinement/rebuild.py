"""Rebuild the reviewer tables from frozen arm-level scores without model calls."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite
from pathlib import Path

TOLERANCE = 1e-10
MODEL_GROUPS = {
    "E1/E2": (("E1", "E2"), ("full", "peer", "truth", "unselected")),
    "E3": (("E3",), ("full", "peer", "truth", "pooled")),
}
EVALUATORS = {
    "full": "Full-panel",
    "peer": "Peer-only",
    "truth": "Synthetic truth",
    "unselected": "External-U",
    "pooled": "Pooled predictor",
}
DOMAINS = {
    "equivalent_within_tolerance": "Numerically same-domain",
    "proper_box_subset": "Strictly reduced-domain",
}


def read_rows(path, required_fields):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        absent = set(required_fields) - set(reader.fieldnames or ())
        if absent:
            raise ValueError(f"{path}: missing columns {sorted(absent)}")
        rows = list(reader)
    keyed = {(row["package"], row["key"], row["owner"]): row for row in rows}
    if not rows or len(keyed) != len(rows):
        raise ValueError(f"{path}: empty data or duplicate package/key/owner")
    return keyed


def score(row, evaluator):
    value = row.get(evaluator, "")
    if not value.strip():
        return None
    numeric = float(value)
    if not isfinite(numeric):
        return None
    return numeric


def sign(value):
    if value is None:
        return None
    return (value > TOLERANCE) - (value < -TOLERANCE)


def distribution(values):
    counts = Counter(map(sign, values))
    return {
        "valid_n": counts[1] + counts[0] + counts[-1],
        "missing_n": counts[None],
        "positive": counts[1],
        "zero": counts[0],
        "negative": counts[-1],
    }


def model_tables(rows):
    distributions, agreements = [], []
    if any(row["role"] != "model" or row["status"] != "valid" for row in rows):
        raise ValueError("Model input must be the saved valid E1–E3 model-removal arms")
    for cohort, (packages, evaluators) in MODEL_GROUPS.items():
        eligible = [
            {name: score(row, name) for name in evaluators}
            for row in rows if row["package"] in packages
        ]
        common = [row for row in eligible if all(value is not None for value in row.values())]
        for scope, sample in (("all recorded", eligible), ("common", common)):
            for name in evaluators:
                distributions.append({
                    "cohort": cohort, "scope": scope, "evaluator": EVALUATORS[name],
                    **distribution([row[name] for row in sample]),
                })
        for left, right in combinations(evaluators, 2):
            count = sum(sign(row[left]) == sign(row[right]) for row in common)
            agreements.append({
                "cohort": cohort, "left": EVALUATORS[left], "right": EVALUATORS[right],
                "agree": count, "common_n": len(common), "proportion": count / len(common),
            })
    return distributions, agreements


def anchor_tables(scores, rank_audit):
    invalid = Counter(row["package"] for row in rank_audit.values() if row["status"] != "valid")
    valid_rank_keys = {key for key, row in rank_audit.items() if row["status"] == "valid"}
    if set(scores) != valid_rank_keys:
        raise ValueError("Anchor scores and valid rank-audit arm keys differ")
    for key in scores:
        for name in ("rank_class", "geometry", "peer"):
            if scores[key][name] != rank_audit[key][name]:
                raise ValueError(f"{key}: inconsistent {name} in the two archives")
    cross = Counter((row["rank_class"], row["geometry"]) for row in scores.values())
    output = []
    for group_type, field, names in (
        ("domain", "geometry", DOMAINS),
        ("rank", "rank_class", {"rank_unchanged": "Rank unchanged", "rank_reduced": "Rank decreased"}),
    ):
        for key, label in names.items():
            for evaluator in ("peer", "truth"):
                values = [score(row, evaluator) for row in scores.values() if row[field] == key]
                counts = distribution(values)
                if counts["missing_n"]:
                    raise ValueError(f"Missing {evaluator} scores in the valid anchor group {key}")
                output.append({
                    "group_type": group_type, "group": label, "evaluator": EVALUATORS[evaluator],
                    **counts, "signed_mean": fsum(values) / counts["valid_n"],
                })
    cross_rows = [
        {"rank_class": rank, "domain": DOMAINS[domain], "valid_n": count}
        for (rank, domain), count in sorted(cross.items())
    ]
    return output, cross_rows, dict(invalid)


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_distributions(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), layout="constrained")
    for cohort, axis in zip(MODEL_GROUPS, axes):
        group = [row for row in rows if row["scope"] == "all recorded" and row["cohort"] == cohort]
        start = [0.0] * len(group)
        names = [row["evaluator"] for row in group]
        for category, color in (("positive", "#286592"), ("zero", "#c5cbd1"), ("negative", "#9f4a3b")):
            portion = [100 * row[category] / row["valid_n"] for row in group]
            axis.barh(names, portion, left=start, color=color, label=category.capitalize())
            start = [left + width for left, width in zip(start, portion)]
        axis.set(xlim=(0, 100), xlabel="Percent of valid model-removal scores", title=cohort)
        axis.invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, fontsize=8)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-arms", required=True, type=Path, help="Saved B04 joined-arms.csv")
    parser.add_argument("--anchor-scores", required=True, type=Path, help="Saved R2 anchor-scores.csv")
    parser.add_argument("--rank-audit", required=True, type=Path, help="Saved B05 B05-arms.csv")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to create for the output")
    parser.add_argument("--plot", action="store_true", help="Also reconstruct a diagnostic PNG")
    args = parser.parse_args()
    key_fields = ("package", "key", "owner")
    models = read_rows(args.model_arms, (*key_fields, "role", "status", *EVALUATORS))
    anchors = read_rows(args.anchor_scores, (*key_fields, "peer", "truth", "rank_class", "geometry"))
    ranks = read_rows(args.rank_audit, (*key_fields, "status", "rank_class", "geometry", "peer"))
    distributions, agreements = model_tables(models.values())
    geometry, rank_cross, invalid = anchor_tables(anchors, ranks)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("F01-model-distributions.csv", distributions), ("F01-pairwise-agreement.csv", agreements),
        ("F02-anchor-summaries.csv", geometry), ("F02-domain-rank-crosstab.csv", rank_cross),
    ):
        write_csv(args.output_dir / filename, rows)
    fingerprints = {
        name: {"filename": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}
        for name, path in (("model_arms", args.model_arms), ("anchor_scores", args.anchor_scores), ("rank_audit", args.rank_audit))
    }
    (args.output_dir / "manifest.json").write_text(json.dumps({
        "inputs": fingerprints, "zero_tolerance": TOLERANCE, "model_arms": len(models),
        "valid_anchor_arms": len(anchors), "invalid_anchor_arms_by_package": invalid,
        "new_model_calls": 0,
    }, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot_distributions(distributions, args.output_dir / "F01-model-distributions.png")
    print(f"{len(models)} recorded model arms and {len(anchors)} valid anchor arms; zero model calls.")


if __name__ == "__main__":
    main()
