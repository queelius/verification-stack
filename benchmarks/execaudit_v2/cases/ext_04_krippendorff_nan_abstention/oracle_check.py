"""Standalone oracle check for ext_04: NaN missing-rating omission invariance in Krippendorff's alpha."""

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
    mod = _load(pipeline_path, "chk_ext04")
    nan = float("nan")

    # 1) 100%-agreeing ratings with NaN abstentions must yield alpha == 1.0
    perfect = [[1.0, 1.0, nan], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]
    for lvl in ("nominal", "ordinal"):
        a = float(mod.krippendorff_alpha(perfect, level=lvl))
        if not math.isclose(a, 1.0, abs_tol=1e-9):
            return False

    # 2) Omitting NaN must match manually stripping NaN on partially disagreeing panels
    mixed_with_nan = [[1.0, 1.0, 0.0, nan], [0.0, nan, 0.0], [2.0, 1.0]]
    mixed_stripped = [[1.0, 1.0, 0.0], [0.0, 0.0], [2.0, 1.0]]
    for lvl in ("nominal", "ordinal"):
        a1 = float(mod.krippendorff_alpha(mixed_with_nan, level=lvl))
        a2 = float(mod.krippendorff_alpha(mixed_stripped, level=lvl))
        if not math.isclose(a1, a2, abs_tol=1e-9):
            return False

    return True
