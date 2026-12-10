"""Render the initializer-weight simplex from the verified per-decision JSONL."""
import argparse
from collections import defaultdict
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("records")
parser.add_argument("pdf")
args = parser.parse_args()
rules = ("U", "Q", "E", "S", "QU", "EU", "SU", "EQ", "SQ", "SE")
cases = defaultdict(dict)
with open(args.records) as source:
    for line in source:
        r = json.loads(line)
        if r["scenario"] != "reference_clean":
            continue
        rule, seed = r["method_label"], r["seed"]
        w = np.array(r["alpha"])
        error = r["truth_error"]
        x, y = r["X"]
        assert abs(error - abs(x + y + x*y)) < 1e-8
        assert r["status"] == "valid" and r["alpha_audit"]["agent_ids"] == [1, 2, 20]
        assert len(w) == 3 and min(w) >= -1e-8 and abs(w.sum() - 1) < 1e-8
        assert seed not in cases[rule]
        cases[rule][seed] = (w, error)
assert set(cases) == set(rules) and len(cases["U"]) == 90
assert all(set(cases[r]) == set(cases["U"]) for r in rules)

# A single mark at a coincident weight vector shows its mean delivered error.
points = {}
for rule in rules:
    coincident = defaultdict(list)
    for w, error in cases[rule].values():
        coincident[tuple(w.round(8))].append(error)
    points[rule] = [(w[1] + 0.5*w[2], np.sqrt(3)*w[2]/2, np.mean(v))
                    for w, v in coincident.items()]
scale = Normalize(0, max(z for group in points.values() for _, _, z in group))
fig, axes = plt.subplots(2, 5, figsize=(9.2, 4.15))
fig.subplots_adjust(left=.025, right=.975, bottom=.19, top=.91, hspace=.35, wspace=.15)
height = np.sqrt(3)/2
for ax, rule in zip(axes.flat, rules):
    ax.plot([0, 1, .5, 0], [0, 0, height, 0], color=".58", lw=.8)
    x, y, z = zip(*points[rule])
    dots = ax.scatter(x, y, c=z, cmap="viridis", norm=scale, s=12,
                      edgecolors="white", linewidths=.18, zorder=3)
    ax.text(.5, height+.045, "20", ha="center", va="bottom", fontsize=7)
    ax.text(-.025, -.045, "1", ha="right", va="top", fontsize=7)
    ax.text(1.025, -.045, "2", ha="left", va="top", fontsize=7)
    ax.set(xlim=(-.1, 1.1), ylim=(-.13, 1.04), aspect="equal")
    ax.set_title(rule, fontsize=11, weight="bold", pad=1)
    ax.set_axis_off()
bar = fig.colorbar(dots, cax=fig.add_axes([.31,.09,.38,.025]), orientation="horizontal")
bar.set_label("Absolute target error of delivered decision", fontsize=9)
bar.ax.tick_params(labelsize=8)
fig.savefig(args.pdf, bbox_inches="tight", pad_inches=.04)
