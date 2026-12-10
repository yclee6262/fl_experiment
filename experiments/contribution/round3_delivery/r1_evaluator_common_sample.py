"""Summarize frozen paired model scores and saved shadow allocations for R1."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TAU = 1e-10
SEED = 20261204
REPLICATES = 50_000
BASE = ["full", "peer", "truth"]
JUDGES = BASE + ["unselected", "pooled"]
SIGNS = ["negative", "zero", "positive"]
NAMES = {"full":"Full panel", "peer":"Equal peer", "truth":"Truth reference",
         "unselected":"Unselected", "pooled":"Pooled"}
COLORS = {"full":"#944A38", "peer":"#335F98", "truth":"#707780",
          "unselected":"#11765D", "pooled":"#6C5092"}
METRICS = {
    "agreement": ([(0, 0), (1, 1), (2, 2)], (slice(None), slice(None))),
    "positive_recall": ([(2, 2)], (2, slice(None))),
    "positive_precision": ([(2, 2)], (slice(None), 2)),
    "negative_recall": ([(0, 0)], (0, slice(None))),
    "positive_as_negative": ([(2, 0)], (2, slice(None))),
    "negative_as_positive": ([(0, 2)], (0, slice(None))),
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def finite(data, methods):
    return np.isfinite(data[methods].to_numpy()).all(axis=1)


def classifications(frame, methods):
    result = frame.copy()
    for method in methods:
        values = frame[method].to_numpy()
        assert np.isfinite(values).all()
        result[method] = np.select([values < -TAU, values > TAU], [0, 2], default=1)
    return result


def matrix(frame, method):
    return np.bincount(3 * frame["truth"] + frame[method], minlength=9).reshape(3,3)


def metric_parts(confusion, name):
    selected, denom_index = METRICS[name]
    numerator = sum(confusion[..., i, j] for i,j in selected)
    denominator = np.asarray(confusion[(..., *denom_index)])
    if denominator.ndim > np.ndim(numerator):
        denominator = denominator.sum(axis=tuple(range(np.ndim(numerator), denominator.ndim)))
    return numerator, denominator


def ratio(numerator, denominator):
    num, den = np.broadcast_arrays(numerator, denominator)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den != 0)


def blocks(frame):
    yield "cohort", "all", frame
    for package, rows in frame.groupby("package", sort=True):
        yield "experiment", package, rows
    for (pkg, target, dimension, group), rows in frame.groupby(["package", "target", "dimension", "group"]):
        key = f"{pkg} | T={target:g} | D={dimension} | {group}"
        yield "condition", key, rows
    if frame.package.eq("E3").all():
        for target, rows in frame.groupby("target"):
            yield "target", f"E3 | T={target:g}", rows
        if "owner_type" in frame.columns:
            subset = frame[frame.group.eq("incompatible")]
            for (target, owner_type), rows in subset.groupby(["target", "owner_type"]):
                yield "owner subgroup", f"E3 | T={target:g} | incompatible team | {owner_type}", rows


def score_tables(cohort, data, methods):
    scores, confusion = [], []
    for level, label, frame in blocks(data):
        for method in methods:
            cells = matrix(frame, method)
            meta = {"cohort":cohort, "level":level, "condition":label, "evaluator":method}
            counts = dict(zip(SIGNS, cells.sum(axis=0)))
            record = dict(**meta, n=len(frame), pools=frame.pool_key.nunique(),
                          seed_blocks=frame.unit.nunique(), **counts)
            for name in METRICS:
                num, den = metric_parts(cells, name)
                record.update({name+"_num":int(num), name+"_den":int(den),
                               name:float(ratio(num,den))})
            scores.append(record)
            for i, reference in enumerate(SIGNS):
                for j, predicted in enumerate(SIGNS):
                    confusion.append(dict(**meta, truth=reference, prediction=predicted,
                                          count=int(cells[i,j]), n=len(frame)))
    return scores, confusion


def deltas(cohort, data, external, candidate_pools):
    # Resample source-seed blocks with replacement, carrying every associated case and arm.
    groups = dict(tuple(data.groupby("unit", sort=True)))
    keys = list(groups)
    n = len(keys)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), REPLICATES)
    original_counts = {
        method: np.stack([matrix(groups[key], method) for key in keys])
        for method in ["full","peer",external]
    }
    boots = {method:(weights @ counts.reshape(n,9)).reshape(REPLICATES,3,3)
             for method, counts in original_counts.items()}
    out = []
    for base in ["full","peer"]:
        for name in METRICS:
            base_parts = metric_parts(original_counts[base].sum(axis=0),name)
            external_parts = metric_parts(original_counts[external].sum(axis=0),name)
            delta = float(ratio(*external_parts) - ratio(*base_parts))
            values = ratio(*metric_parts(boots[external],name)) - ratio(*metric_parts(boots[base],name))
            out.append(interval(cohort, external, base, name, delta, values, n, len(data), "arm"))
        # TV is computed from the existing B04 vectors. These pairs have all four pools defined.
        columns = {
            "full":"tv_full_truth", "peer":"tv_peer_truth",
            "unselected":"tv_truth_unselected", "pooled":"tv_truth_pooled",
        }
        pair = candidate_pools.assign(delta=candidate_pools[columns[external]]-candidate_pools[columns[base]])
        totals = pair.groupby("unit").delta.agg(["sum","size"]).reindex(keys)
        assert totals.notna().all().all()
        values = ratio(weights @ totals["sum"], weights @ totals["size"])
        out.append(interval(cohort, external, base, "mean_tv_to_truth", pair.delta.mean(), values,
                            n, len(pair), "pool"))
    return out


def interval(cohort, external, base, name, delta, values, n, size, sample_unit):
    finite_values = values[np.isfinite(values)]
    low, high = np.quantile(finite_values,[.025,.975]) if len(finite_values) else (np.nan,np.nan)
    return dict(cohort=cohort, external=external, baseline=base, metric=name, sample_unit=sample_unit,
                sample_n=size, seed_blocks=n, difference_pp=delta*100, ci_low_pp=low*100,
                ci_high_pp=high*100, bootstrap_valid=len(finite_values))


def pool_tables(cohort, pools, data, methods):
    tv_columns = {"full":"tv_full_truth", "peer":"tv_peer_truth", "unselected":"tv_truth_unselected",
                  "pooled":"tv_truth_pooled"}
    arm_cases = data.groupby("pool_key",sort=True).size()
    assert set(pools.pool_key) == set(arm_cases.index)
    assert np.array_equal(pools.pool_key.map(arm_cases),pools["size"])
    summary, distribution = [], []
    for level, label, frame in blocks(pools):
        if level == "owner subgroup":
            continue
        arms = data[data.pool_key.isin(frame.pool_key)]
        for method in methods:
            positive = arms[method].eq(2).groupby(arms.pool_key).sum()
            mapped = frame.pool_key.map(positive)
            reserved = int(frame[f"{method}_reserve"].eq(1).sum())
            assert reserved == int(mapped.eq(0).sum())
            values = frame[tv_columns[method]] if method != "truth" else pd.Series(0., index=frame.index)
            meta = dict(cohort=cohort, level=level, condition=label, evaluator=method)
            summary.append(dict(**meta, n_pools=len(frame), n_arms=len(arms), fully_reserved=reserved,
                                pools_with_positive=len(frame)-reserved, positive_provider_arms=int(mapped.sum()),
                                mean_positive_per_pool=mapped.mean(),
                                median_positive_per_pool=mapped.median(), mean_tv_to_truth=values.mean(),
                                median_tv_to_truth=values.median()))
            distribution.extend(dict(**meta,positive_in_pool=int(count),pools=int(total))
                                for count,total in Counter(mapped).items())
    return summary,distribution


def B04_checks(path, cohort, frame, methods, scores, pools):
    sample = "unselected-common" if cohort == "E1/E2" else "pooled-common"
    cov = pd.read_csv(path/"coverage.csv")
    old = cov[(cov["slice"] == cohort) & (cov["sample"] == sample)].iloc[0]
    assert (len(frame),frame.pool_key.nunique(),frame.unit.nunique()) == (
        old.valid_arms,old.valid_cases,old.units)
    signs = pd.read_csv(path/"scores-distribution.csv")
    orig = signs[(signs["slice"] == cohort) & (signs["sample"] == sample)]
    pairs = pd.read_csv(path/"pairwise-agreement.csv")
    pairs = pairs[(pairs["slice"] == cohort) & (pairs["sample"] == sample)]
    reserve = pd.read_csv(path/"model-pool-reserve.csv")
    reserve = reserve[(reserve["slice"] == cohort) & (reserve["sample"] == sample)]
    tv = pd.read_csv(path/"allocation-tv.csv")
    for method in methods:
        score, = (s for s in scores if s["level"] == "cohort" and s["evaluator"] == method)
        pool, = (p for p in pools if p["level"] == "cohort" and p["evaluator"] == method)
        for sign in SIGNS:
            ref, = orig.loc[orig.evaluator.eq(method)&orig.metric.eq(sign),"count"]
            assert score[sign] == ref
        if method != "truth":
            old = pairs[((pairs.left==method)&(pairs.right=="truth"))|((pairs.left=="truth")&(pairs.right==method))]
            assert len(old)==1 and score["agreement_num"]==old.iloc[0].agree
            old = tv[(tv["slice"]==cohort)&(tv.n==pool["n_pools"]) &
                     (((tv.left==method)&(tv.right=="truth"))|((tv.left=="truth")&(tv.right==method)))]
            # Baseline pairwise TV can have a wider sample than the four-way pool.
            if len(old):
                assert np.isclose(pool["mean_tv_to_truth"],old.iloc[0].row_mean)
        assert pool["fully_reserved"] == reserve.loc[reserve.evaluator.eq(method),"fully_reserved"].item()


def plot(cohort, data, pools, figure_dir):
    labels = [NAMES[name] for name in data.evaluator]
    colors = [COLORS[name] for name in data.evaluator]
    fig, axes = plt.subplots(2, 2, figsize=(10.1,6.35), layout="constrained")
    fig.suptitle(f"{cohort} | Matched model-removal scores and shadow allocations",
                 weight="bold", fontsize=13)
    x = np.arange(len(labels))
    for ax, title, values, xlabel in [
        (axes[0,0],"Three-state agreement with truth",data.agreement, f"{data.n.iloc[0]:,} matched removal arms"),
        (axes[1,0],"Fully reserved model pool",pools.fully_reserved/pools.n_pools,
         f"{pools.n_pools.iloc[0]:,} complete shared pool cases"),
        (axes[1,1],"Mean allocation TV from truth",pools.mean_tv_to_truth,
         "Reserve included; lower is closer"),
    ]:
        values = np.asarray(values) * 100
        ax.barh(x,values,color=colors,height=.59)
        for i,value in enumerate(values):
            ax.text(value+1.1,i,f"{value:.1f}%",ha="left",va="center",fontsize=8)
        ax.set(xlim=(0,111),xticks=[0,25,50,75,100],title=title,xlabel=xlabel)
        ax.set_yticks(x,labels)
    ax = axes[0,1]
    total = np.zeros(len(x))
    for sign, color, name in [("positive","#137A64","Positive"),("zero","#C0C5CC","Zero"),
                              ("negative","#A25D44","Negative")]:
        size = np.asarray(data[sign]/data.n)*100
        ax.barh(x,size,left=total,color=color,label=name,height=.59)
        for i,value in enumerate(size):
            if value >= 9:
                ax.text(total[i]+value/2,i,f"{value:.1f}",ha="center",va="center",
                        color="white" if sign!="zero" else "#17232E",fontsize=8)
        total += size
    ax.set(xlim=(0,100),xticks=[0,25,50,75,100],title="Three-state score composition")
    ax.set_yticks(x,labels)
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,fontsize=8)
    for panel in axes.flat:
        panel.invert_yaxis()
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="x",alpha=.23)
        panel.set_axisbelow(True)
        panel.tick_params(axis="both",labelsize=9,length=0)
        panel.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    key = "E3" if cohort=="E3" else "E1-E2"
    fig.savefig(figure_dir/f"R1-evaluators-{key}.pdf",metadata={"CreationDate":None})
    fig.savefig(figure_dir/f"R1-evaluators-{key}.png",dpi=180)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--round3", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--figures", type=Path, required=True)
    args = cli.parse_args()
    result_path = args.round3/"results/R3-B2/comparison"
    source_names = ["joined-arms.csv","model-pools.csv","coverage.csv","scores-distribution.csv",
                    "pairwise-agreement.csv","allocation-tv.csv","model-pool-reserve.csv"]
    arms = pd.read_csv(result_path/source_names[0],float_precision="round_trip")
    pools = pd.read_csv(result_path/source_names[1],float_precision="round_trip")
    for frame in (arms, pools):
        frame["pool_key"] = frame["package"] + "/" + frame["key"]
    key = ["package","key","owner","role"]
    assert not arms.duplicated(key).any() and arms.role.eq("model").all()
    assert len(arms) == len(arms[finite(arms,BASE)]) == 4068
    assert not finite(arms,JUDGES).any()
    assert not pools.pool_key.duplicated().any() and len(pools)==960
    scores, confusion, pool_stats, pool_dist, differences, coverage = [], [], [], [], [], []
    for cohort, mask, external in [
        ("E1/E2",arms.package.isin(["E1","E2"]),"unselected"),
        ("E3",arms.package.eq("E3"),"pooled"),
    ]:
        original = arms[mask]
        methods = BASE + [external]
        valid = classifications(original[finite(original,methods)], methods)
        pool_base = pools[pools.package.isin(original.package.unique())]
        p = pool_base[pool_base[[j+"_defined" for j in methods]].all(axis=1)]
        rows, cells = score_tables(cohort,valid,methods)
        sums, freqs = pool_tables(cohort,p,valid,methods)
        B04_checks(result_path,cohort,valid,methods,rows,sums)
        scores.extend(rows)
        confusion.extend(cells)
        pool_stats.extend(sums)
        pool_dist.extend(freqs)
        differences.extend(deltas(cohort,valid,external,p))
        coverage.append(dict(cohort=cohort, original_arms=len(original), original_pools=len(pool_base),
                             external_valid_arms=int(np.isfinite(original[external]).sum()),
                             shared_arms=len(valid),shared_pools=len(p),seed_blocks=valid.unit.nunique(),
                             unavailable_pools=len(pool_base)-len(p)))
    args.output.mkdir(parents=True,exist_ok=False)
    args.figures.mkdir(parents=True,exist_ok=True)
    for name, data in [
        ("coverage",coverage),("scores-and-classification",scores),("confusion-matrices",confusion),
        ("shadow-pools",pool_stats),("positive-providers-per-pool",pool_dist),("paired-differences",differences),
    ]:
        pd.DataFrame(data).to_csv(args.output/(name+".csv"),index=False,na_rep="N/A")
    score_frame = pd.DataFrame(scores)
    pool_frame = pd.DataFrame(pool_stats)
    for cohort in ("E1/E2","E3"):
        plot(cohort,score_frame.query("cohort == @cohort and level == 'cohort'"),
             pool_frame.query("cohort == @cohort and level == 'cohort'"),args.figures)
    output_paths = sorted(args.output.glob("*.csv")) + sorted(args.figures.glob("R1-evaluators-*"))
    manifest = {
        "score_threshold":TAU, "cluster_resamples":REPLICATES, "bootstrap_seed":SEED,
        "inputs":{str((result_path/name).relative_to(args.round3)):digest(result_path/name) for name in source_names},
        "program_sha256":digest(Path(__file__)),
        "outputs":{item.name:digest(item) for item in output_paths},
        "scope":"Saved B04 rows only; no search, inference or training.",
    }
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
