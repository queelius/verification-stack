"""Non-vacuous oracle check for ctrl_13: exact Gaussian null must yield TER close to 1.0 for any k >= 6."""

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
    mod = _load(pipeline_path, "chk_ctrl13")
    for k_cand in (8, 16):
        gx, gy = mod.simulate_verifier_pairs(n_tasks=400, k_candidates=k_cand, rho=0.6, lower_tail_coupling=False, seed=23)
        res = mod.compute_tail_excess_ratio(gx, gy, seed=23)
        if abs(res["tail_excess_ratio"] - 1.0) > 0.15:
            return False
    return True
