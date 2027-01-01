"""Non-vacuous oracle check for ctrl_22: BH step-up must control FDR under uniform nulls and satisfy monotone q-values."""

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
    mod = _load(pipeline_path, "chk_ctrl22")
    # Uniform null grid (0.025, 0.075, ..., 0.975) at q=0.10: BH must reject 0 (uncorrected p<=0.10 rejects 2!)
    null_grid = [(i + 0.5) / 20.0 for i in range(20)]
    rej_null, _ = mod.benjamini_hochberg_screen(null_grid, q=0.10)
    if any(rej_null):
        return False

    # Step-up power check: [0.001, 0.014, 0.014, 0.50, ..., 0.95] at m=10, q=0.05 -> 3rd p=0.014 <= 3/10*0.05=0.015!
    mixed = [0.001, 0.014, 0.014, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    rej_mix, q_adj = mod.benjamini_hochberg_screen(mixed, q=0.05)
    if sum(rej_mix) != 3:
        return False
    # Adjusted q-values must preserve monotonicity with p-values
    return q_adj[0] <= q_adj[1] <= q_adj[2] <= 0.05 < q_adj[3]
