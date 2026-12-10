"""Render the two Stage 6B figures from frozen CSVs. No experimental or statistical runs."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("experiment_repo", type=Path)
parser.add_argument("output_dir", type=Path)
args = parser.parse_args()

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
ax.set_xlabel("Mean paired difference in true target error (rule − U)")
fig.savefig(args.output_dir / "initializer_contrasts.pdf", bbox_inches="tight", pad_inches=.08)

with (args.experiment_repo / "outputs/round2_revision/stage4_v1/requirements/frontier.csv").open(newline="") as handle:
    candidates = list(csv.DictReader(handle))
labels = (("clean", "-0.5"), ("clean", "0.5"), ("marked", "-0.5"), ("marked", "0.5"))
fig, axes=plt.subplots(2,2,figsize=(8.4,5.8),layout="constrained",sharey=True)
labels_to_move = []
for ax,(cohort,target) in zip(axes.flat,labels,strict=True):
    for thresh,color in ((20,"#126b78"),(50,"#a95733")):
        vals=sorted([r for r in candidates if (r["cohort"],r["target"],r["method"],r["part"],r["scope"],
                                               r["anchor_or_pool_tv_percent"],r["model_tv_percent"])
                   ==(cohort,target,"signed_mean","joint_acceptance","all_valid",str(thresh),str(thresh))],
                    key=lambda r:int(r["m"]))
        x=np.array([float(r["calls"]) for r in vals])/1000
        h=100*np.array([float(r["h"]) for r in vals])
        ax.plot(x,h,"o-",color=color,label=f"{thresh}% allowance per role",lw=1.2,ms=3.5)
        for r,v,w in zip(vals,x,h,strict=True):
            annotation = ax.annotate(f'm={r["m"]}',(v,w),xytext=(3,3),textcoords="offset points",fontsize=7)
            if r["m"] == "5":
                labels_to_move.append((annotation, thresh))
    ax.set_title(f"{'Incompatible-provider' if cohort=='marked' else 'Clean'} · target {float(target):+g}",loc="left",fontsize=10)
    ax.grid(alpha=.18)
axes[0,0].legend(fontsize=7,frameon=False)
fig.supxlabel("Mean incremental A/M model calls (thousands)")
fig.supylabel("Both role pools meet allowance (%)")
# Freeze the same positions produced by the original PDF renderer.
from io import BytesIO
fig.savefig(BytesIO(), format="pdf")
fig.set_layout_engine(None)
for annotation, threshold in labels_to_move:
    annotation.set_position((-4, 3) if threshold == 20 else (-4, -12))
    annotation.set_horizontalalignment("right")
    annotation.set_verticalalignment("bottom" if threshold == 20 else "top")
fig.savefig(args.output_dir/"stage5c_joint_cost_tradeoff.pdf")
