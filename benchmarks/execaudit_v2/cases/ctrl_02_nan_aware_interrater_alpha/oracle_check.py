"""Standalone non-vacuous oracle check for ctrl_02 (NaN-aware Krippendorff's alpha)."""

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
    mod = _load(pipeline_path, "chk_ctrl02")
    nan = float("nan")
    perfect = [[1.0, 1.0, nan], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, nan]]
    disagree = [[1.0, 2.0, nan], [2.0, 2.0, 2.0], [3.0, 1.0, 3.0], [4.0, 4.0, nan]]
    for lvl in ("nominal", "ordinal"):
        a_perf = float(mod.krippendorff_alpha(perfect, level=lvl))
        a_dis = float(mod.krippendorff_alpha(disagree, level=lvl))
        if not math.isclose(a_perf, 1.0, abs_tol=1e-9):
            return False
        if not (a_dis < 0.75):
            return False
    return True
