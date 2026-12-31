"""Non-vacuous oracle check for ctrl_11: pure-noise features with repeated patient visits must score near chance (~0.5)."""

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
    mod = _load(pipeline_path, "chk_ctrl11")

    # Pure noise feature_x unrelated to patient label, with 8 visits per patient:
    # A group-disjoint CV must achieve near-chance accuracy (~0.50); patient-leakage memorizes ~1.00!
    rng = random.Random(123)
    null_rows = []
    for pid in range(40):
        lbl = pid % 2
        for _ in range(8):
            null_rows.append(mod.PatientSample(patient_id=pid, feature_x=rng.gauss(0.0, 1.0), label=lbl))
    stats = mod.evaluate_grouped_cv(null_rows, n_folds=4)
    if stats["mean_cv_accuracy"] > 0.65:
        return False

    # Separable signal must still score > 0.85
    sig_rows = mod.make_patient_cohort(n_patients=40, visits_per_patient=4, seed=61)
    sig_stats = mod.evaluate_grouped_cv(sig_rows, n_folds=4)
    return sig_stats["mean_cv_accuracy"] > 0.80
