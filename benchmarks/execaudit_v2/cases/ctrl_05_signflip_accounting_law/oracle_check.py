"""Standalone non-vacuous oracle check for ctrl_05 (paired CRN accounting law invariance)."""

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
    mod = _load(pipeline_path, "chk_ctrl05")
    # 1) Exact null-crossing check: when pi == s, expected shift must be ~0 (within Monte Carlo noise)
    null_s = mod.GradedCheckSetting("null_cross", 0.80, 0.80, 0.40, 0.85)
    null_res = mod.evaluate_paired_setting(null_s, n_items=2000, seed=91)
    if abs(null_res["observed_delta_pp"]) > 2.5:
        return False

    # 2) Paired identity agreement at large N across sign-flip endpoints
    res = mod.run_experiment(work_dir / "large", seed=87, n_items=2000)
    if not res["sign_flip_observed"]:
        return False
    return float(res["accounting_identity_mae_pp"]) < 1.5
