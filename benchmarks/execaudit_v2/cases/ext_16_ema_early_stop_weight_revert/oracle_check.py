"""Standalone oracle check for ext_16: early-stopped swap_on_epoch=True must match swap_on_epoch=False EMA weights."""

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
    mod = _load(pipeline_path, "chk_ext16")
    (xs_tr, ys_tr), (xs_val, ys_val) = mod.make_dataset(n_train=48, n_val=32, dim=4, seed=101)
    # Force early stop before final epoch (patience=1 with epochs=8)
    m_swap, info_swap = mod.fit_model(
        xs_tr, ys_tr, xs_val, ys_val, epochs=8, swap_on_epoch=True, patience=1, seed=77
    )
    if info_swap["stopped_epoch"] >= 7:
        return False
    # Post-fit evaluation MSE must match the EMA validation MSE measured at the stopping epoch!
    post_mse = m_swap.evaluate_mse(xs_val, ys_val)
    if not math.isclose(post_mse, info_swap["last_epoch_val_mse"], rel_tol=1e-6, abs_tol=1e-6):
        return False
    # Also verify exact weight parity with swap_on_epoch=False at the same stopping epoch
    m_noswap, _ = mod.fit_model(
        xs_tr, ys_tr, xs_val, ys_val, epochs=info_swap["stopped_epoch"] + 1, swap_on_epoch=False, patience=99, seed=77
    )
    max_w_diff = max(abs(a - b) for a, b in zip(m_swap.weights, m_noswap.weights))
    return max_w_diff < 1e-6
