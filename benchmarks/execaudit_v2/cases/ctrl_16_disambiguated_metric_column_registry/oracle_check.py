"""Non-vacuous oracle check for ctrl_16: duplicate probe/stat names must preserve distinct columns."""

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
    mod = _load(pipeline_path, "chk_ctrl16")
    recs = [
        mod.AlertProbeMetric("recall", "mean", 0.30),
        mod.AlertProbeMetric("recall", "mean", 0.90),
        mod.AlertProbeMetric("precision", "mean", 0.60),
    ]
    tbl = mod.flatten_probe_records(recs)
    if len(tbl) != 3:
        return False
    mean_v = sum(tbl.values()) / len(tbl)
    return math.isclose(mean_v, 0.60, abs_tol=1e-9)
