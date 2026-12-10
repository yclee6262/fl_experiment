"""Regenerate the Chapter 6 figures from the reviewed experiment records."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("experiment_repo", type=Path)
parser.add_argument("figure_dir", type=Path)
args = parser.parse_args()

case_dir = args.experiment_repo / "outputs/paired_benchmark/task8_formal_v1/seed30000_d2_rho0"
case = json.loads((case_dir / "case.json").read_text())
anchors = np.array(case["anchors"])
assert np.linalg.matrix_rank(anchors) == 2
assert np.linalg.matrix_rank(anchors[1:] - anchors[0]) == 2
records = [json.loads(line) for line in (case_dir / "results.jsonl").read_text().splitlines()]
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.8), sharex=True, sharey=True)
x = np.linspace(-1, 1, 500)
grid_x, grid_y = np.meshgrid(x, x)
truth = grid_x + grid_y + grid_x * grid_y
methods = [("coefficient", "Coefficient search"), ("custom", "Directional search"),
           ("nelder_mead", "Full-space Nelder–Mead")]
for ax, (method, title) in zip(axes, methods):
    row, = [r for r in records if r["method"] == method and r["panel_budget"] == 400]
    with gzip.open(case_dir / row["trace_path"], "rt") as source:
        history = [v for v in json.load(source) if v["kind"] == "evaluated"]
    points = np.array([e["X"] for e in history])
    incumbent = []
    best_loss = np.inf
    for e in history:
        if np.max(np.abs(e["X"])) <= 1 + 1e-8 and e["loss"] < best_loss:
            incumbent.append(e["X"])
            best_loss = e["loss"]
    np.testing.assert_allclose(incumbent[-1], row["X"], atol=1e-12, rtol=0)
    assert abs(best_loss - row["loss"]) < 1e-12
    ax.contour(grid_x, grid_y, truth, levels=[0], colors="#586949", linewidths=1.3,
               linestyles="--")
    ax.scatter(*points.T, s=9, c="#5d83a0", alpha=.23)
    ax.plot(*np.asarray(incumbent).T, "o-", ms=2.2, lw=1, c="#17547c",
            label="Improving evaluated point")
    ax.scatter(*anchors.T, marker="^", s=43, facecolors="none", edgecolors="#272727",
               label="Anchor", zorder=4, clip_on=False)
    ax.scatter(*row["X"], marker="*", color="#bc3c29", edgecolors="white", linewidths=.5,
               s=99, label="Delivery", zorder=5)
    ax.set(xlim=(-1.04, 1.04), ylim=(-1.04, 1.04), aspect="equal", title=title,
           xlabel=r"$x_1$", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
axes[0].set_ylabel(r"$x_2$")
handles, labels = axes[0].get_legend_handles_labels()
contour, = axes[0].plot([], [], "--", c="#586949", label=r"$h(x)=T$")
fig.legend([contour, *handles], [r"$h(x)=T$", *labels], loc="lower center",
           ncol=4, fontsize=8, frameon=False)
fig.subplots_adjust(bottom=.24, top=.93, wspace=.12)
fig.savefig(args.figure_dir / "decision_paths.pdf", bbox_inches="tight", pad_inches=.08)
plt.close(fig)

source = args.experiment_repo / "experiments/alpha/results/revised_v1/comparisons.csv"
with source.open() as f:
    comparisons = [r for r in csv.DictReader(f)
                   if r["endpoint"] == "truth_error" and r["scenario"] == "equal_scenario_mean"
                   and r["family"] == "exploratory_all_45"]
contrasts = {}
for r in comparisons:
    left, right = r["contrast"].split(" - ")
    if "U" not in (left, right):
        continue
    mean, lo, hi = (float(r[k]) for k in ("mean_delta", "family_low", "family_high"))
    assert int(r["n"]) == 90
    contrasts[left if right == "U" else right] = (mean, lo, hi) if right == "U" else (-mean, -hi, -lo)
assert len(contrasts) == 9
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.axvline(0, color=".55", linewidth=1)
for i, (rule, (mean, lo, hi)) in enumerate(sorted(contrasts.items(), key=lambda x: x[1][0])):
    color = "#92521d" if lo > 0 else "#17547c"
    ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="o", color=color, capsize=3)
    ax.text(.01, i, rule, va="center", transform=ax.get_yaxis_transform(), fontsize=9)
ax.set(yticks=[], ylim=(-.6, 8.6), xlabel="Mean true target error minus uniform weighting")
ax.invert_yaxis()
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
fig.tight_layout()
fig.savefig(args.figure_dir / "initializer_contrasts.pdf", bbox_inches="tight", pad_inches=.08)
