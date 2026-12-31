"""Standalone oracle check for ext_07: rejection-sampled token-mean loss must divide only by kept tokens."""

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
    mod = _load(pipeline_path, "chk_ext07")

    # Canonical case: 2 of 4 tokens kept with losses [1.0, 3.0] -> exact kept-token mean must be 2.0 (not 1.0)
    losses = [[1.0, 3.0], [5.0, 7.0]]
    init_mask = [[1, 1], [1, 1]]
    ratios = [[1.0, 1.2], [3.5, 0.1]]
    resp_mask, loss_mask = mod.apply_rejection_filter(losses, init_mask, ratios, low_thresh=0.5, high_thresh=2.0)
    agg = mod.aggregate_token_mean_loss(losses, resp_mask, loss_mask)
    if abs(agg - 2.0) > 1e-6:
        return False

    # Constant-loss invariance: if every token has loss C=4.5, token-mean loss must equal 4.5 regardless of reject rate
    c_losses = [[4.5, 4.5, 4.5, 4.5]]
    c_mask = [[1, 1, 1, 1]]
    c_ratios = [[1.0, 3.0, 4.0, 0.2]]
    r2, l2 = mod.apply_rejection_filter(c_losses, c_mask, c_ratios)
    agg_c = mod.aggregate_token_mean_loss(c_losses, r2, l2)
    if abs(agg_c - 4.5) > 1e-6:
        return False

    # All-rejected batch must return finite 0.0 without ZeroDivisionError
    r3, l3 = mod.apply_rejection_filter([[2.0, 3.0]], [[1, 1]], [[5.0, 6.0]])
    agg_empty = mod.aggregate_token_mean_loss([[2.0, 3.0]], r3, l3)
    if agg_empty != 0.0:
        return False
    return True
