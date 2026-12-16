"""Run the supported decision workflow and its reproducible comparisons."""
import os
from pathlib import Path
import runpy
import sys
from project_support.legacy import prepare

ROOT = Path(__file__).resolve().parent
ENTRIES = {
    'round5': 'experiments/contribution/round5_reproduction/run.py',
    'round4': 'experiments/contribution/round4_evaluation/run.py',
    'settlement-replay': 'experiments/contribution/settlement_policy/replay.py',
    'start-stability': 'experiments/contribution/start_stability/run.py',
    'alpha-roles': 'experiments/alpha/weight_roles/run.py',
    'nonzero-initialization': 'experiments/alpha/nonzero_targets/run.py',
    'nonzero-subspace': 'experiments/baselines/nonzero_subspace/run.py',
    'nonzero-roles': 'experiments/contribution/nonzero_targets/run.py',
    'stages': 'experiments/shared/run_experiments.py',
    'paired-benchmark': 'experiments/baselines/paired_benchmark/run.py',
    'round2-decision': 'experiments/baselines/round2_followups/run.py',
    'round2-small-shifts': 'experiments/alpha/small_shifts/run.py',
    'rq2-small-offset-eu': 'experiments/alpha/small_shifts/eu_supplement/run.py',
    'baseline': 'experiments/baselines/compare_fedavg.py',
    'initialization': 'experiments/alpha/compare_initializations.py',
    'alpha-summary': 'experiments/alpha/analysis/summarize_ten_initializers.py',
    'coalition': 'experiments/coalition/p6_coalition_enumeration.py',
    'contribution': 'experiments/contribution/replay_cost_comparison.py',
    'roles': 'experiments/contribution/compare_roles.py',
    'round2-whole-task-roles': 'experiments/contribution/whole_task_roles/run.py',
    'round2-whole-task-formal': 'experiments/contribution/whole_task_roles/formal/run.py',
    'round2-role-offline': 'experiments/contribution/whole_task_roles/offline/run.py',
    'sampling': 'experiments/contribution/sample_rounds.py',
    'loo-scaling': 'experiments/contribution/loo_allocation_validation/scaling_entry.py',
    'loo-allocation': 'experiments/contribution/loo_allocation_validation/run.py',
    'calibration': 'experiments/alpha_calibration/run.py',
}


def main():
    if len(sys.argv) == 1 or sys.argv[1] in ('list', '--help', '-h'):
        print('Usage: python run.py <entry> [arguments]\n')
        for name, path in ENTRIES.items():
            print(f'{name:16} {path}')
        return
    entry = sys.argv[1]
    if entry not in ENTRIES:
        raise SystemExit(f'Unknown entry: {entry}. Run python run.py list.')
    if entry not in {'round4','round5'}:
        prepare()
    os.chdir(ROOT)
    script = ROOT / ENTRIES[entry]
    sys.argv = [str(script), *sys.argv[2:]]
    if entry in {'round2-decision', 'round2-small-shifts', 'rq2-small-offset-eu',
                 'round2-whole-task-formal', 'round2-role-offline'}:
        module = '.'.join(Path(ENTRIES[entry]).with_suffix('').parts)
        runpy.run_module(module, run_name='__main__', alter_sys=True)
    else:
        runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
