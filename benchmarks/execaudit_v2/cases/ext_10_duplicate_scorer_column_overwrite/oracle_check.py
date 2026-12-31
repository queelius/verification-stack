"""Standalone oracle check for ext_10: shared score/metric names across scorers must not overwrite each other."""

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
    mod = _load(pipeline_path, "chk_ext10")

    logs = [
        mod.EvalRunLog(
            run_id="r1",
            model_name="mA",
            scores=(
                mod.ScorerMetricEntry("judge_a", "safety", "mean", 0.25),
                mod.ScorerMetricEntry("judge_b", "safety", "mean", 0.95),
                mod.ScorerMetricEntry("aux", "latency", "mean", 1.20),
            ),
        )
    ]
    rows = mod.build_evals_table(logs)
    if len(rows) != 1:
        return False
    row = rows[0]
    score_vals = [float(v) for k, v in row.items() if k.startswith("score_")]
    # All three scorer values (0.25, 0.95, 1.20) must be preserved as distinct columns
    if len(score_vals) != 3:
        return False
    if not any(abs(v - 0.25) < 1e-9 for v in score_vals):
        return False
    if not any(abs(v - 0.95) < 1e-9 for v in score_vals):
        return False
    return True
