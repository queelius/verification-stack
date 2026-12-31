"""Standalone non-vacuous oracle check for ctrl_04 (neutralized sparse-embedding tie-break)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import random
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ctrl04")
    tasks, outdegree, behav_emb, _struct_emb = mod.build_benchmark(seed=83)
    tie_order = list(range(int(mod.N_NODES)))
    random.Random(983).shuffle(tie_order)

    max_d = max(outdegree)
    inv_deg = [max_d - d for d in outdegree]
    orig = [mod.select_action(behav_emb, t, outdegree, tie_order) for t in tasks]
    flipped = [mod.select_action(behav_emb, t, inv_deg, tie_order) for t in tasks]
    return orig == flipped
