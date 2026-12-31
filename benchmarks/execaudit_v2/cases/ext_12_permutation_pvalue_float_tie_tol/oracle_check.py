"""Standalone oracle check for ext_12: constant-zero regressor null must yield p_value == 1.0 despite float64 rounding."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ext12")

    # 1) Exact order-invariant constant-zero regressor on equal-size folds must give p_value == 1.0
    rng = random.Random(18)
    targets = sorted(round(rng.uniform(0.1, 2.5), 2) for _ in range(35))
    feats = [float(i) for i in range(35)]
    _, _, p_null = mod.permutation_test_score(feats, targets, n_folds=5, n_permutations=150, seed=118)
    if abs(p_null - 1.0) > 1e-9:
        return False

    # 2) Genuine strong signal must remain statistically significant (p < 0.05)
    def signal_scorer(xs: list[float], ys: list[float], n_folds: int = 5) -> float:
        _ = n_folds
        return -sum((x - y) ** 2 for x, y in zip(xs, ys)) / float(len(ys))

    sig_x = [float(i) / 10.0 for i in range(30)]
    sig_y = [float(i) / 10.0 for i in range(30)]
    _, _, p_sig = mod.permutation_test_score(
        sig_x, sig_y, scorer=signal_scorer, n_folds=5, n_permutations=100, seed=11
    )
    if p_sig >= 0.05:
        return False
    return True
