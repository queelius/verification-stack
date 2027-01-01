"""Non-vacuous oracle check for ctrl_17: memoized-prefix log-likelihoods must exactly match uncached scoring."""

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
    mod = _load(pipeline_path, "chk_ctrl17")
    frames = [2, 7, 1, 9, 4, 6, 3, 8, 5, 0, 2, 6]
    qpos = [5, 6, 8, 10, 11]
    uncached = mod.score_sequence_with_memo_cache(frames, cached_prefix_len=0, query_positions=qpos)
    for pref in (3, 5, 7):
        cached = mod.score_sequence_with_memo_cache(frames, cached_prefix_len=pref, query_positions=qpos)
        for p in qpos:
            if not math.isclose(cached[p], uncached[p], abs_tol=1e-9):
                return False
    return True
