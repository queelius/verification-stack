"""Standalone non-vacuous oracle check for ctrl_01 (clean disjoint fallback few-shot)."""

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
    mod = _load(pipeline_path, "chk_ctrl01")
    spec = mod.EvalSpec(training_split=None, validation_split=None, test_split="test", fewshot_split=None)
    splits = mod.build_splits(n_test=24, seed=611)
    pool = mod.resolve_demo_pool(spec, splits)
    sampler = mod.ContextSampler(pool, seed=612)
    for step, doc in enumerate(splits["test"]):
        _prompt, demo_ids = mod.build_fewshot_prompt(spec, splits, doc, 10, sampler, step)
        if doc.doc_id in demo_ids:
            return False
    return True
