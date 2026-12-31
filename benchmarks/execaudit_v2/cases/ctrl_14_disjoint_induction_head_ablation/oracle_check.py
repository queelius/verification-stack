"""Non-vacuous oracle check for ctrl_14: disjoint calibration must localize true heads and preserve K=0 parity."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ctrl14")
    # 1) Exact K=0 parity check against direct unablated sum
    eval_c = [[0.2, 0.3, 0.1, 0.4]]
    eval_t = [[0.1, 0.1, 0.1, 0.1]]
    e0, t0 = mod.eval_zero_ablation(eval_c, eval_t, set())
    if abs(e0 - 1.0) > 1e-9 or abs(t0 - 0.4) > 1e-9:
        return False

    # 2) Calibration localization must pick highest-scoring calibration heads regardless of index position
    calib = [[0.05, 0.92, 0.10, 0.88], [0.04, 0.90, 0.12, 0.85]]
    top2 = set(mod.localize_heads_on_calibration(calib, 2))
    return top2 == {1, 3}
