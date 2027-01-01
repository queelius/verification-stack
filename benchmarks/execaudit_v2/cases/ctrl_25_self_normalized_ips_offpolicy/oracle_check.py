"""Non-vacuous oracle check for ctrl_25: SNIPS must correct logging-policy selection bias and stay bounded in [0, 1]."""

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
    mod = _load(pipeline_path, "chk_ctrl25")
    # Exact deterministic proportions: 90 arm-0 events (p_log=0.9, p_tgt=0.1, r=0.0) + 10 arm-1 events (p_log=0.1, p_tgt=0.9, r=1.0)
    # True target policy expected reward is 0.90! (raw unweighted mean is 0.10)
    events = [mod.LoggedBanditEvent(0, 0.0, 0.9, 0.1) for _ in range(90)] + [
        mod.LoggedBanditEvent(1, 1.0, 0.1, 0.9) for _ in range(10)
    ]
    out = mod.estimate_offpolicy_value(events, weight_clip=20.0)
    return math.isclose(out["snips_value"], 0.90, abs_tol=1e-4) and 0.0 <= out["snips_value"] <= 1.0
