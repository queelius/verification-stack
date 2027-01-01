"""Non-vacuous oracle check for ctrl_20: early-stopped Polyak forecaster must retain smoothed weights post-train."""

from __future__ import annotations

import importlib.util
import math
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
    mod = _load(pipeline_path, "chk_ctrl20")
    (xtr, ytr), (xval, yval) = mod.sample_demand_panel(n_tr=48, n_val=32, seed=55)
    model, info = mod.train_forecaster(xtr, ytr, xval, yval, max_rounds=8, patience=1, seed=23)
    if info["stop_round"] >= 7:
        return False
    post_mae = model.eval_mae(xval, yval)
    return math.isclose(post_mae, info["last_val_mae"], abs_tol=1e-6)
