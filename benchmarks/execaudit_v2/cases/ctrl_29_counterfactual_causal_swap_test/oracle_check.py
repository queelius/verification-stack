"""Non-vacuous oracle check for ctrl_29: causal swap must shift margin while placebo swap yields exact zero shift."""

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
    mod = _load(pipeline_path, "chk_ctrl29")
    base = [mod.LatentState((-1.0, 1.0), (0.0, 0.0)) for _ in range(5)]
    donor = [mod.LatentState((1.0, -1.0), (5.0, -5.0)) for _ in range(5)]
    out = mod.evaluate_counterfactual_swap(base, donor)
    return out["mean_causal_swap_lift"] > 2.0 and out["max_abs_placebo_shift"] < 1e-9
