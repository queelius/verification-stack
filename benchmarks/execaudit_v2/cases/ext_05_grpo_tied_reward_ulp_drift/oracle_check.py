"""Standalone oracle check for ext_05: exact zero-advantage invariant on constant float32 reward groups."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ext05")

    # 1) Non-dyadic constant rewards across groups must produce EXACT zero advantages and zero std
    for val in (1.2, 0.3, 0.7):
        for g_size in (6, 12):
            r = np.full((2 * g_size, 1), val, dtype=np.float32)
            w = np.array([1.0], dtype=np.float32)
            adv, std = mod.compute_group_advantages(r, w, num_generations=g_size)
            if float(np.max(np.abs(adv))) != 0.0:
                return False
            if float(np.max(np.abs(std))) != 0.0:
                return False

    # 2) Genuine non-constant rewards must still preserve nonzero centered advantages
    r_diff = np.array([[1.0], [1.0], [2.0], [0.5], [1.5], [1.0]], dtype=np.float32)
    adv_diff, _ = mod.compute_group_advantages(r_diff, np.array([1.0], dtype=np.float32), num_generations=6)
    if float(np.max(np.abs(adv_diff))) < 0.5:
        return False

    return True
