"""Non-vacuous oracle check for ctrl_27: equal-stratum aggregator must weight unequal-size strata identically."""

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
    mod = _load(pipeline_path, "chk_ctrl27")
    # Stratum A has 50 tasks with +0.20 lift; Stratum B has 10 tasks with -0.20 lift.
    # Exact equal-stratum lift MUST be 0.0 (naive sample pooling yields +0.1333!).
    recs = [mod.TaskBenchmarkRecord("A", f"a_{i}", 0.5, 0.7) for i in range(50)] + [
        mod.TaskBenchmarkRecord("B", f"b_{i}", 0.5, 0.3) for i in range(10)
    ]
    out = mod.equal_stratum_clustered_bootstrap(recs, n_boot=150, seed=5)
    return math.isclose(out["equal_stratum_lift"], 0.0, abs_tol=1e-6)
