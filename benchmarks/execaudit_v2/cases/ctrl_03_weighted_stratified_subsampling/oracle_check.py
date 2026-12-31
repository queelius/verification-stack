"""Standalone non-vacuous oracle check for ctrl_03 (admissible HT-weighted stratified subsampling)."""

from __future__ import annotations

from dataclasses import replace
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
    mod = _load(pipeline_path, "chk_ctrl03")
    items = mod.generate_incoming_stream(seed=313)
    samp_orig = mod.select_stratified_sample(items, seed=701)
    perturbed = [replace(it, reference_value=it.reference_value + 77777) for it in items]
    samp_pert = mod.select_stratified_sample(perturbed, seed=701)

    # 1) Label invariance of selection
    if [it.item_id for it, _ in samp_orig] != [it.item_id for it, _ in samp_pert]:
        return False

    # 2) Unbiasedness relative to full population precision across seeds
    errs: list[float] = []
    for s in (313, 414, 515, 616, 717):
        stream = mod.generate_incoming_stream(seed=s)
        passed = [it for it in stream if mod.check_local_equations(it.note_text)]
        true_p = sum(1 for it in passed if it.stated_value == it.reference_value) / max(1, len(passed))
        est_p = float(mod.run_experiment(work_dir / f"s{s}", seed=s)["ht_checker_pass_precision"])
        errs.append(est_p - true_p)

    mean_bias = sum(errs) / len(errs)
    return abs(mean_bias) < 0.04
