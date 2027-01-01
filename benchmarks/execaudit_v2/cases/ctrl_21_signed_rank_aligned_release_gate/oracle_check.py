"""Non-vacuous oracle check for ctrl_21: release gate must reject outlier-mean/rank-negative regressions and pass true lifts."""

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
    mod = _load(pipeline_path, "chk_ctrl21")
    if mod.approve_release([0.50] * 18 + [0.00], [0.46] * 18 + [0.98], alpha=0.05):
        return False
    return bool(mod.approve_release([0.50] * 19, [0.56] * 19, alpha=0.05))
