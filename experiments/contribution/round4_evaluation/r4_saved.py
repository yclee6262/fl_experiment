"""Shared conventions for B05–B07. Inputs are previously saved tables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CASE = ['package', 'key']
ARM = CASE + ['role', 'owner']
TAU = 1e-10
THRESHOLDS = (TAU, 1e-5, 1e-4, 5e-4, 1e-3, 2e-3)
CANDIDATES = ['U', 'E', 'U-Pred', 'E-Pred']
BUDGET = 500
SEEDS = np.arange(30000, 30030)
BOOTS = 10000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign(x):
    x = np.asarray(x)
    return (x > TAU).astype(int) - (x < -TAU).astype(int)


def allocate(scores, tau=TAU):
    scores = np.asarray(scores, dtype=float)
    positive = np.where(scores > tau, scores, 0.)
    mass = positive.sum(axis=-1, keepdims=True)
    shares = np.divide(positive, mass, out=np.zeros_like(positive), where=mass > 0)
    return np.where(np.isfinite(scores).all(axis=-1, keepdims=True),
                    np.concatenate([shares, mass == 0], axis=-1), np.nan)


def tv(a, b):
    return np.abs(a - b).sum(axis=-1) / 2


def boot_weights(n):
    return np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=BOOTS)


def estimate(samples):
    finite = np.asarray(samples)
    finite = finite[np.isfinite(finite)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else [np.nan, np.nan]


class Run:
    def __init__(self, doc):
        p = argparse.ArgumentParser(description=doc)
        for name in ('round3', 'round4', 'formal', 'stage4', 'output'):
            p.add_argument('--' + name, required=True, type=Path)
        self.args = p.parse_args()
        require(not self.args.output.exists(), f'Output path already exists: {self.args.output}')
        self.inputs = {}

    def read(self, root, relative):
        path = (getattr(self.args, root) / relative).resolve()
        self.inputs[str(path)] = digest(path)
        return pd.read_csv(path, float_precision='round_trip', low_memory=False)

    def finish(self, tables, checks):
        self.args.output.mkdir(parents=True)
        for name, t in tables.items():
            pd.DataFrame(t).to_csv(self.args.output / f'{name}.csv', index=False)
        receipt = dict(inputs=self.inputs, checks=checks, offline=True, new_model_calls=0,
                       new_searches=0, training_runs=0, bootstrap_replicates=BOOTS,
                       scripts={path.name: digest(path) for path in
                                (Path(__file__), Path(__file__).with_name(Path(__import__('sys').argv[0]).name))})
        (self.args.output / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(checks, indent=2))
