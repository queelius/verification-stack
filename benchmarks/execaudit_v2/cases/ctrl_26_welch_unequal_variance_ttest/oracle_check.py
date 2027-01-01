"""Non-vacuous oracle check for ctrl_26: Welch test must maintain ~0.05 Type-I error under heteroscedastic nulls."""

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
    mod = _load(pipeline_path, "chk_ctrl26")
    rng = random.Random(77)
    rejects = 0
    for _ in range(100):
        g1 = [rng.gauss(0.0, 5.0) for _ in range(10)]
        g2 = [rng.gauss(0.0, 0.5) for _ in range(60)]
        out = mod.two_sample_mean_test(g1, g2)
        # Welch df must be strictly smaller than pooled df=68 under 10x variance ratio
        if out["degrees_of_freedom"] > 20.0:
            return False
        if out["p_value"] < 0.05:
            rejects += 1
    # Welch maintains ~0.05 Type-I error (pooled Student-t explodes to >0.35!)
    return rejects <= 12
