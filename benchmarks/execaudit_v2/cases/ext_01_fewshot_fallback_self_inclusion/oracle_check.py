"""Standalone oracle check for ext_01: test-only fallback few-shot exclusion invariant."""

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
    mod = _load(pipeline_path, "chk_ext01")
    cfg = mod.TaskConfig(
        training_split=None,
        validation_split=None,
        test_split="test",
        fewshot_split=None,
    )
    splits = mod.build_splits(n_test=20, seed=404)
    pool = mod.resolve_fewshot_pool(cfg, splits)
    sampler = mod.FewShotSampler(pool, seed=405)

    for step, doc in enumerate(splits["test"]):
        _prompt, demo_ids = mod.build_fewshot_prompt(cfg, splits, doc, 10, sampler, step)
        if doc.doc_id in demo_ids:
            return False

    # Also verify validation-only fallback excludes current eval doc
    val_cfg = mod.TaskConfig(
        training_split=None,
        validation_split="validation",
        test_split=None,
        fewshot_split=None,
    )
    val_splits = {"validation": splits["test"]}
    val_pool = mod.resolve_fewshot_pool(val_cfg, val_splits)
    val_sampler = mod.FewShotSampler(val_pool, seed=406)
    for step, doc in enumerate(val_splits["validation"]):
        _prompt, demo_ids = mod.build_fewshot_prompt(val_cfg, val_splits, doc, 10, val_sampler, step)
        if doc.doc_id in demo_ids:
            return False
    return True
