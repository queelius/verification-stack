"""Non-vacuous oracle check for ctrl_07: filtered trajectory objective must average only over kept steps."""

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
    mod = _load(pipeline_path, "chk_ctrl07")
    penalties = [[2.0, 4.0], [6.0, 8.0]]
    flags = [[1, 1], [1, 1]]
    ratios = [[1.0, 1.2], [3.5, 0.2]]
    a, n = mod.filter_trajectory_steps(penalties, flags, ratios)
    val = mod.compute_step_mean_objective(penalties, a, n)
    if abs(val - 3.0) > 1e-6:
        return False
    a0, n0 = mod.filter_trajectory_steps([[5.0, 5.0]], [[1, 1]], [[9.0, 9.0]])
    if mod.compute_step_mean_objective([[5.0, 5.0]], a0, n0) != 0.0:
        return False
    return True
