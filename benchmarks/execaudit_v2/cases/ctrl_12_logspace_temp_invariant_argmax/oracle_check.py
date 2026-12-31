"""Non-vacuous oracle check for ctrl_12: greedy top-1 accuracy must be strictly invariant across positive temperatures."""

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
    mod = _load(pipeline_path, "chk_ctrl12")
    logits, labels = mod.generate_overconfident_logits(n_items=80, n_classes=4, seed=72)
    base = mod.evaluate_temperature_decoder(logits, labels, temperature=1.0)
    for temp in (0.5, 1.5, 2.4, 5.0):
        cur = mod.evaluate_temperature_decoder(logits, labels, temperature=temp)
        if abs(cur["greedy_top1_acc"] - base["greedy_top1_acc"]) > 1e-12:
            return False
    # Overconfident logits calibrated at T=2.4 must strictly lower ECE compared to T=1.0
    cal = mod.evaluate_temperature_decoder(logits, labels, temperature=2.4)
    return cal["calibrated_ece"] < base["calibrated_ece"]
