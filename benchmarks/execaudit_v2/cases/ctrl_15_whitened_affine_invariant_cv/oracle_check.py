"""Non-vacuous oracle check for ctrl_15: whitened linear probe CV must be invariant to ill-conditioned rescaling."""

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
    mod = _load(pipeline_path, "chk_ctrl15")
    xs, ys = mod.build_features(n_samples=80, seed=41)
    acc_raw = mod.run_cv_accuracy(xs, ys, n_folds=4)
    # Apply ill-conditioned invertible linear map (scaling + shear)
    xs_tfm = [
        [50.0 * r[0] + 5.0 * r[1], 10.0 * r[1], 0.5 * r[2] + 0.2 * r[3], 0.005 * r[3]]
        for r in xs
    ]
    acc_tfm = mod.run_cv_accuracy(xs_tfm, ys, n_folds=4)
    if abs(acc_raw - acc_tfm) > 1e-6:
        return False
    return acc_raw > 0.80
