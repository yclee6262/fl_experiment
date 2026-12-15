"""Thesis v5. Each call runs one stage. Only c-run performs model inference/search."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = ROOT.parent / 'fl_thesis/revision'
SAVED = ROOT / 'outputs/round2_whole_task_roles/formal_v1'


def verify(folder):
    rows = (HERE / 'reference.sha256').read_text().splitlines()
    if not rows:
        raise SystemExit("Empty reference manifest")
    for row in rows:
        expected, name = row.split('  ', 1)
        with (folder / name).open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise SystemExit(f'Fingerprint mismatch: {name}')
    print(f'{len(rows)} frozen tables matched. No experiment executed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('stage', choices=['verify', 'inventory', 'b01-04', 'b05', 'b06', 'b07',
                        'plot-b01-04', 'plot-b05-07', 'roster', 'design', 'c-run',
                        'c-analysis', 'plot-c', 'd-pairs', 'd06'])
    parser.add_argument('--round3', type=Path, default=REV / 'round-3')
    parser.add_argument('--round4', type=Path, default=REV / 'round-4')
    parser.add_argument('--output-dir', type=Path, help='New directory only')
    parser.add_argument('--raw', type=Path, help='C execution directory for c-analysis')
    parser.add_argument('--analysis', type=Path, help='C tables for plot-c, d-pairs or d06')
    parser.add_argument('--confirm-search', action='store_true')
    a = parser.parse_args()
    r3, r4 = a.round3.resolve(), a.round4.resolve()
    tables = r4 / 'results'
    raw = a.raw or tables / 'R4-C'
    analysis = a.analysis or raw / 'analysis'
    if (a.stage == 'c-run') != a.confirm_search:
        parser.error('Use --confirm-search only and explicitly with c-run')
    if a.stage == 'verify':
        return verify(tables)
    out = a.output_dir
    if not out or out.exists() or out.is_symlink():
        parser.error('Provide a fresh --output-dir, existing paths are protected')
    base = ['--round3', r3, '--round4', r4]
    shared = [*base, '--formal', SAVED, '--stage4', ROOT / 'outputs/round2_revision/stage4_v1']
    tasks = {
        'inventory': ['inventory_saved_inputs', r3 / 'results', ROOT],
        'b01-04': ['evaluate_frozen_panels', '--round3', r3, '--formal', SAVED, '--output', out],
        'plot-b01-04': ['plot_frozen_panel_comparison', tables / 'B01-B04', out],
        'plot-b05-07': ['plot_b05_b07', tables, out],
        'design': ['c_design_options_audit', *base, '--experiment', ROOT, '--output', out],
        'c-run': ['r4_c_run', *base, '--experiment', ROOT, '--protocol',
                  r4 / 'plan/R4-C-execution-protocol.md', '--output', out],
        'c-analysis': ['r4_c_analysis', *base, '--raw', raw, '--output', out],
        'plot-c': ['r4_c_figures', analysis / 'metrics.csv', out],
        'd-pairs': ['r4_d_pairs', analysis, out],
        'd06': ['d06_s', out / 'results', out / 'figures', analysis,
                r4 / 'plan/R4-D06-S-analysis-protocol.md'],
    }
    for stage, name in [('b05', 'b05_geometry'), ('b06', 'b06_thresholds'),
                        ('b07', 'b07_fallback_risk'), ('roster', 'c_prospective_roster')]:
        tasks[stage] = [name, *shared, '--output', out]
    name, *args = tasks[a.stage]
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', KMP_USE_SHM='0', MPLBACKEND='Agg')
    command = [sys.executable, '-B', HERE / (name + '.py'), *args]
    if a.stage == 'inventory':
        out.mkdir(parents=True)
        with (out / 'inventory.json').open('x') as report:
            subprocess.run(command, env=env, stdout=report, check=True)
    else:
        subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
