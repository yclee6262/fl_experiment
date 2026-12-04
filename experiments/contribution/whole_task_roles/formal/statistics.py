"""Frozen offline statistics for the formal role-removal study."""

import csv
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np

TAU = 1e-10
ROLES = ("anchor", "model", "joint")
METHODS = ("signed_mean", "allocation_mean")
PARTS = (*ROLES[:2], "bonus", "budget")


def sign(values):
    return (values > TAU).astype(int) - (values < -TAU).astype(int)


def allocate(scores):
    """Missing scores make the entire role allocation unavailable."""
    scores = np.asarray(scores, float)
    positive = np.where(scores > TAU, scores, 0)
    total = positive.sum(axis=-1, keepdims=True)
    shares = np.divide(positive, total, out=np.zeros_like(positive), where=total > 0)
    result = np.concatenate((shares, total == 0), axis=-1)
    return np.where(np.isfinite(scores).all(axis=-1, keepdims=True), result, np.nan)


def components(values):
    bonus = values.mean(axis=-2)
    k = bonus.shape[-1] - 1
    budget = (1000 * bonus + np.r_[np.repeat(100, k), 0]) / (1000 + 100 * k)
    return (*np.moveaxis(values, -2, 0), bonus, budget)


def avg(values):
    valid = np.asarray(values, float)
    valid = valid[np.isfinite(valid)]
    return float(valid.mean()) if len(valid) else None


def tv(left, right):
    return np.abs(left - right).sum(axis=-1) / 2


@lru_cache
def grid(m):
    subsets = np.asarray(list(combinations(range(15), m)))
    masks = (1 << subsets).sum(axis=1)
    lo, hi = np.triu_indices(len(subsets), k=1)
    keep = (masks[lo] & masks[hi]) == 0
    return subsets, lo[keep], hi[keep]


def paired_moments(values, left, right, marked, reference):
    valid = np.isfinite(values).all(axis=1)
    available = valid[left] & valid[right]
    lo, hi = left[available], right[available]
    held = values[:, -1] >= 1 - 1e-12
    released = valid & ~held
    both_release = released[lo] & released[hi]
    distances = tv(values[lo], values[hi])
    marked_mass = values[:, :-1] @ marked
    return dict(valid_subsets=int(valid.sum()), valid_pairs=len(lo),
                both_release_pairs=int(both_release.sum()), unavailable_subsets=int((~valid).sum()),
                tv_disjoint=avg(distances), tv_both_release=avg(distances[both_release]),
                tv_to_full15=avg(tv(values, reference)) if len(values) > 1 else None,
                reserve_all=avg(held[valid]), policy_reserve_all=float((held | ~valid).mean()),
                reserve_mean=avg(values[:, -1]), marked_share=avg(marked_mass),
                marked_share_conditional=avg(marked_mass[released] / (1 - values[released, -1])))


def stability(jobs, vectors, counts):
    """Pair all disjoint starts within a team and a target, then reduce to one team row."""
    initial_alloc = allocate(vectors)
    marked = np.isin(jobs[0]["roster"], jobs[0]["marked"])
    refs = (components(allocate(vectors.mean(axis=0))), components(initial_alloc.mean(axis=0)))
    identifiers = dict(team=jobs[0]["team"], target=jobs[0]["target"],
                       cohort="marked" if marked.any() else "clean")
    switches = np.array([job["engine"] == "coefficient" for job in jobs])
    rows, costs = [], []
    for m in (1, 3, 5, 15):
        ix, lo, hi = grid(m)
        means = vectors[ix].mean(axis=1)
        result = (components(allocate(means)), components(initial_alloc[ix].mean(axis=1)))
        for method, allocations, reference in zip(METHODS, result, refs, strict=True):
            for part, values, full in zip(PARTS, allocations, reference, strict=True):
                metrics = paired_moments(values, lo, hi, marked, full)
                part_index = PARTS.index(part)
                paired_release = np.ones(len(values), dtype=bool)
                # Hold the comparison population fixed when conditioning across methods.
                for both_methods in result:
                    other = both_methods[part_index]
                    paired_release &= np.isfinite(other).all(axis=1) & (other[:, -1] < 1 - 1e-12)
                common_pairs = paired_release[lo] & paired_release[hi]
                metrics["common_release_pairs"] = int(common_pairs.sum())
                metrics["tv_common_release"] = avg(tv(values[lo[common_pairs]], values[hi[common_pairs]]))
                if part in ROLES[:2]:
                    role = ROLES.index(part)
                    valid = np.isfinite(means[:, role]).all(axis=-1)
                    pair_valid = valid[lo] & valid[hi]
                    signs = sign(means[:, role])
                    positive = np.where(means[:, role] > TAU, means[:, role], 0).sum(axis=-1)
                    metrics.update(sign_disagreement=avg((signs[lo] != signs[hi])[pair_valid]),
                                   avg_positive_mass=avg(positive[valid]),
                                   within_team_start_score_variance=avg(np.var(vectors[:, role], axis=0, ddof=1)),
                                   subset_mean_score_variance=avg(np.var(means[:, role], axis=0, ddof=1))
                                   if len(means) > 1 else None)
                rows.append(dict(**identifiers, m=m, method=method, part=part, **metrics))
        unique = np.stack([(ix // 3 == position).any(axis=1) for position in range(5)], axis=1)
        row = dict(**identifiers, m=m, possible_subsets=len(ix), disjoint_pairs=len(lo),
                   historical_preparations=avg(unique.sum(axis=1)),
                   coefficient_share=avg(switches), both_winners=int(0 < switches.sum() < 15))
        for metric in ("original_calls", "role_am_calls", "role_am_score_calls", "joint_calls",
                       "joint_score_calls", "replay_calls", "owner_diagnostic_calls"):
            values = np.array([c[metric] for c in counts])
            row[metric] = avg(values[ix].sum(axis=1))
            row[metric + "_extra_over_m1"] = row[metric] - avg(values)
        for metric in ("local_forward", "local_backward"):
            row[metric] = avg(unique @ np.array([jobs[3*i]["preparation"][metric] for i in range(5)]))
        costs.append(row)
    return rows, costs


@lru_cache
def boot(n):
    return np.random.default_rng(20261130).multinomial(n, np.full(n, 1 / n), 200000).astype(np.float64)


def descriptive(values):
    ordered = np.asarray(values, float)
    ordered = ordered[np.isfinite(ordered)]
    n = len(ordered)
    if n < 2:
        return n, avg(ordered), None, None
    low, high = np.quantile(boot(n) @ ordered / n, [.025, .975])
    return n, avg(ordered), float(low), float(high)


def summaries(rows, keys, metrics, identity):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for labels, block in sorted(groups.items()):
        block = sorted(block, key=lambda row: row[identity])
        if len({row[identity] for row in block}) != len(block):
            raise ValueError(f"Repeated statistical unit in {labels}")
        for metric in metrics:
            n, mean, low, high = descriptive([row.get(metric) for row in block])
            yield dict(zip(keys, labels), metric=metric, n=n, mean=mean, low=low, high=high)


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
