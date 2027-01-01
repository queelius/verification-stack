"""Standalone oracle check for ext_19: promotion gate must reject rank-significant regressions with positive mean."""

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
    mod = _load(pipeline_path, "chk_ext19")
    # 19 queries regress by -0.04, 1 outlier jumps +0.99 -> mean_diff > 0, two-sided Wilcoxon p < 0.01 (regression!)
    base_reg = [0.50] * 19 + [0.00]
    cand_reg = [0.46] * 19 + [0.99]
    comp_reg = mod.compare_runs("reg", base_reg, cand_reg, greater_is_better=True)
    if mod.check_improved(comp_reg, alpha=0.05):
        return False

    # Mirror for greater_is_better=False (e.g. latency): 19 queries worsen (+0.04), 1 outlier drops (-0.99)
    comp_lat_reg = mod.compare_runs("lat_reg", [0.50] * 19 + [1.00], [0.54] * 19 + [0.01], greater_is_better=False)
    if mod.check_improved(comp_lat_reg, alpha=0.05):
        return False

    # Genuine broad improvement must still pass!
    base_ok = [0.50] * 20
    cand_ok = [0.56] * 20
    comp_ok = mod.compare_runs("ok", base_ok, cand_ok, greater_is_better=True)
    return bool(mod.check_improved(comp_ok, alpha=0.05))
