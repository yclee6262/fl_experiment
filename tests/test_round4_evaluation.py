"""No saved models, training, bootstrap or search required."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments.contribution.round4_evaluation import run, r4_saved
from experiments.contribution.round4_evaluation.archived_paths import local_path


def test_sign_and_reserve():
    t = r4_saved.TAU
    assert r4_saved.sign([-2*t, -t, 0, t, 2*t]).tolist() == [-1, 0, 0, 0, 1]
    allocation = r4_saved.allocate([[t, -1], [1, 3], [np.nan, 2]])
    np.testing.assert_allclose(allocation[:2], [[0, 0, 1], [.25, .75, 0]])
    assert np.isnan(allocation[2]).all()
    assert r4_saved.tv(*allocation[:2]) == 1


def test_archived_inputs(tmp_path):
    assert local_path('/old/fl_experiment/outputs/m.pt', tmp_path) == tmp_path/'outputs/m.pt'
    assert local_path('/old/revision/round-4/results/t', round4=tmp_path) == tmp_path/'results/t'
    with pytest.raises(ValueError):
        local_path('/old/fl_experiment/../outside', tmp_path)


def test_wrapper_protects_inputs(tmp_path):
    for args, msg in [(['c-run', '--output-dir', tmp_path/'new'], '--confirm-search'),
                      (['plot-c', '--output-dir', tmp_path], 'fresh')]:
        p = subprocess.run([sys.executable, '-B', 'run.py', 'round4', *args],
                           cwd=run.ROOT, capture_output=True, text=True)
        assert p.returncode == 2 and msg in p.stderr
    assert not list(tmp_path.iterdir())


def test_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'HERE', tmp_path)
    (tmp_path/'reference.sha256').write_text('0'*64 + '  table.csv\n')
    (tmp_path/'table.csv').write_text('changed')
    with pytest.raises(SystemExit, match='Fingerprint mismatch'):
        run.verify(tmp_path)


def test_sources_compile():
    for path in run.HERE.glob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
