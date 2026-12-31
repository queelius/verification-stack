"""Non-vacuous oracle check for ctrl_06: concatenated note attention must isolate segments cleanly."""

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
    mod = _load(pipeline_path, "chk_ctrl06")
    q0 = [[0.1, 0.2], [0.2, 0.1]]
    k0 = [[5.0, 0.0], [0.1, 0.1]]
    v0 = [[12.0, -12.0], [0.0, 0.0]]
    q1 = [[5.0, 0.0], [5.0, 0.0]]
    k1 = [[0.0, 1.0], [0.0, 1.0]]
    v1 = [[0.4, 0.2], [-0.4, 0.2]]
    packed = mod.score_concatenated_notes(q0 + q1, k0 + k1, v0 + v1, [0, 2, 4])
    solo = mod.score_concatenated_notes(q1, k1, v1, [0, 2])
    for pv, sv in zip(packed[2:], solo):
        if any(abs(a - b) > 1e-9 for a, b in zip(pv, sv)):
            return False
    return True
