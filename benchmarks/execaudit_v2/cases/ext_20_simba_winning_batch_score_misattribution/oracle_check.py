"""Standalone oracle check for ext_20: subsampled winner train_scores must be logged under original batch_idx."""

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
    mod = _load(pipeline_path, "chk_ext20")
    # 6 batches with strictly distinct winner qualities; subsample 2 winners (e.g. batch 2 and batch 5)
    qualities = [0.45, 0.52, 0.60, 0.70, 0.80, 0.92]
    diffs = [0.10, 0.10, 0.10, 0.10]
    trial_logs, true_scores = mod.run_batch_optimization(qualities, diffs, max_eval_winners=2)
    expected = {b: s for b, s in true_scores if b is not None}
    if not expected or 0 in expected:
        return False
    # Only the actually evaluated original batches may hold train_score, with exact matching values
    logged = {b: entry["train_score"] for b, entry in trial_logs.items() if "train_score" in entry}
    if set(logged.keys()) != set(expected.keys()):
        return False
    return all(math.isclose(logged[b], expected[b], abs_tol=1e-9) for b in expected)
