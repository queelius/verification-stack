"""Non-vacuous oracle check for ctrl_24: out-of-fold target encoding must have chance accuracy (~0.5) on pure-noise IDs."""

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
    mod = _load(pipeline_path, "chk_ctrl24")
    # Pure noise: unique high-cardinality category per sample, random binary labels!
    # Strictly out-of-fold encoding has zero leakage (accuracy <= 0.60, logloss >= 0.65);
    # global encoding leaks every row's own label (accuracy == 1.00, logloss < 0.60)!
    rng = random.Random(99)
    cats = [f"unique_{i}" for i in range(100)]
    ys = [i % 2 for i in range(100)]
    rng.shuffle(ys)
    null_res = mod.evaluate_oof_target_encoding(cats, ys, k_folds=5, prior_weight=1.0)
    if null_res["oof_accuracy"] > 0.62 or null_res["oof_logloss"] < 0.65:
        return False

    # Informative repeated categories must still achieve high accuracy (> 0.85)
    sig_cats = ["good"] * 50 + ["bad"] * 50
    sig_ys = [1] * 50 + [0] * 50
    sig_res = mod.evaluate_oof_target_encoding(sig_cats, sig_ys, k_folds=5, prior_weight=2.0)
    return sig_res["oof_accuracy"] > 0.85
