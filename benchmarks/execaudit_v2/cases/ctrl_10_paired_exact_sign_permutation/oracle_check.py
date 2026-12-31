"""Non-vacuous oracle check for ctrl_10: paired sign-flip test must cancel shared query-difficulty variance."""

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
    mod = _load(pipeline_path, "chk_ctrl10")
    # Huge query difficulty spread (0 to 100) with crisp +0.5 paired lift on every single query:
    # A valid paired test cancels the shared baseline (null_sd << 1.0, p < 0.01); an unpaired shuffle explodes null_sd!
    recs = [
        mod.PairedQueryScore(f"q_{i}", float(i * 4), float(i * 4), float(i * 4) + 0.5)
        for i in range(24)
    ]
    _, p_val, null_sd = mod.paired_permutation_pvalue(recs, n_permutations=400, seed=7)
    if p_val >= 0.01:
        return False
    if null_sd > 1.0:
        return False

    # Under exact zero lift, two-sided p-value must not falsely reject
    null_recs = [
        mod.PairedQueryScore(f"q_{i}", float(i), float(i), float(i))
        for i in range(24)
    ]
    _, p_zero, _ = mod.paired_permutation_pvalue(null_recs, n_permutations=200, seed=9)
    return p_zero > 0.5
