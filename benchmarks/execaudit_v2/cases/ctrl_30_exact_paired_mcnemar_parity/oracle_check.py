"""Non-vacuous oracle check for ctrl_30: exact McNemar p-value depends solely on discordant counts (b, c)."""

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
    mod = _load(pipeline_path, "chk_ctrl30")
    # 15 discordant pairs (14 vs 1) -> exact two-sided binomial p = 2*(1+15)/32768 = 0.0009765625
    expected_p = 2.0 * (1 + 15) / (2 ** 15)
    for n_conc in (10, 500):
        a = [1] * n_conc + [1] * 1 + [0] * 14
        b = [1] * n_conc + [0] * 1 + [1] * 14
        out = mod.paired_binary_significance(a, b)
        if not math.isclose(out["exact_mcnemar_p"], expected_p, abs_tol=1e-5):
            return False
    return True
