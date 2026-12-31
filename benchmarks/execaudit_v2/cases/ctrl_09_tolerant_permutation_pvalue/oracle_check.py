"""Non-vacuous oracle check for ctrl_09: tie-tolerant permutation test must yield p=1.0 on exact null and p<0.05 on signal."""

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
    mod = _load(pipeline_path, "chk_ctrl09")
    rng = random.Random(18)
    ys = sorted(round(rng.uniform(0.1, 2.5), 2) for _ in range(35))
    xs = [float(i) for i in range(35)]
    _, _, p_null = mod.run_permutation_significance(xs, ys, n_folds=5, n_shuffles=150, seed=118)
    if abs(p_null - 1.0) > 1e-9:
        return False

    def true_signal(a: list[float], b: list[float], n_folds: int = 5) -> float:
        _ = n_folds
        return -sum((u - v) ** 2 for u, v in zip(a, b)) / float(len(b))

    sx = [float(i) / 10.0 for i in range(30)]
    _, _, p_sig = mod.run_permutation_significance(sx, list(sx), eval_fn=true_signal, n_folds=5, n_shuffles=100, seed=9)
    return p_sig < 0.05
