"""Render author-review figures from the B01–B04 CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ['U', 'E', 'U-Pred', 'E-Pred', 'full']
NAMES = {'U': 'External-U', 'E': 'External-E', 'U-Pred': 'External-U-Pred',
         'E-Pred': 'External-E-Pred', 'full': 'Full-panel'}
COLORS = {'U': '#155E75', 'E': '#4C8395', 'U-Pred': '#B45309', 'E-Pred': '#A03655',
          'full': '#5B626F'}


def save(fig, output, name):
    fig.savefig(output / (name + '.png'), dpi=175)
    fig.savefig(output / (name + '.pdf'))
    plt.close(fig)


def paired_graph(source, output):
    data = pd.concat([pd.read_csv(source / 'T4-paired-scores.csv'),
                      pd.read_csv(source / 'T4-paired-pools.csv')])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), layout='constrained')
    for ax, metric, scopes, title in [
        (axes[0], 'sign_rate', ['A', 'M'], 'Sign agreement with truth'),
        (axes[1], 'tv', ['A', 'M', 'combined'], 'Allocation TV from truth'),
    ]:
        ax.axvline(0, color='0.55', linewidth=1)
        ax.grid(axis='x', alpha=.22)
        for k, contrast in enumerate(['A: U-Pred minus U', 'B: E-Pred minus E']):
            block = data[(data.metric == metric) & (data.contrast == contrast)].set_index('scope').loc[scopes]
            row = np.arange(len(scopes)) + (k - .5) * .24
            ax.errorbar(block['diff'] * 100, row, xerr=[
                (block['diff'] - block.lo) * 100, (block.hi - block['diff']) * 100],
                fmt='o', capsize=3, label=contrast[3:], color=COLORS['U-Pred' if k == 0 else 'E-Pred'])
        ax.set_yticks(np.arange(len(scopes)), [{'A': 'Anchor', 'M': 'Model', 'combined': 'Combined'}[s] for s in scopes])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel('Paired change (percentage points)')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2, fontsize=8)
    save(fig, output, 'paired-role-comparison')


def achievement_graph(source, output):
    data = pd.read_csv(source / 'achievement-joint-rows.csv')
    data = data[data.e0 == .05]
    fig, ax = plt.subplots(figsize=(7.9, 3.9), layout='constrained')
    for method in METHODS:
        one = data[data.method == method]
        vals = np.sort(one.cap_delta)
        ax.step(vals, np.arange(1, len(vals) + 1) / len(vals), where='post',
                label=NAMES[method], color=COLORS[method], linewidth=1.8)
    ax.axvline(0, color='0.45', linestyle='--', linewidth=1)
    ax.set_xlabel('Estimated cap minus truth-reference cap (units per 500-unit pool)')
    ax.set_ylabel('Cumulative share of 356 deliveries')
    ax.set_title('Conditional bonus-cap error at the original scale')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    save(fig, output, 'bonus-cap-error')


def dimension_graph(source, output):
    table = pd.read_csv(source / 'T6-scale-dimension.csv', dtype={'scope': str})
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.35), sharex=True, sharey=True, layout='constrained')
    for d, ax in zip(['2', '5', '10'], axes):
        for method in METHODS:
            data = table[(table.scope == d) & (table.method == method)]
            ax.plot(data.e0, data.psi_mae * 100, 'o-', label=NAMES[method], color=COLORS[method], markersize=4)
        ax.set_title(f'D = {d}')
        ax.set_xticks([.02, .05, .10])
        ax.set_xlabel(r'$E_0$')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Achievement MAE (percentage points)')
    axes[-1].legend(fontsize=7.5)
    save(fig, output, 'achievement-scale-and-dimension')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv_directory', type=Path)
    p.add_argument('figure_directory', type=Path)
    args = p.parse_args()
    args.figure_directory.mkdir(parents=True, exist_ok=False)
    paired_graph(args.csv_directory, args.figure_directory)
    achievement_graph(args.csv_directory, args.figure_directory)
    dimension_graph(args.csv_directory, args.figure_directory)


if __name__ == '__main__':
    main()
