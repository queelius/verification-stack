"""Standalone oracle check for ext_14: zero-scoring sentences must retain reference n-grams and monotonicity."""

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
    mod = _load(pipeline_path, "chk_ext14")

    # Monotonicity check: a garbage 0-match translation must NEVER outscore a partially matching translation!
    refs = [["the quick brown fox"], ["scientific computing uses matrices"]]
    score_garbage = mod.compute_corpus_chrf(["the quick brown fox", "zzzzzzzz"], refs)
    score_partial = mod.compute_corpus_chrf(["the quick brown fox", "sciezzzz"], refs)
    if score_garbage >= score_partial:
        return False

    # Adding a completely empty/zero-match sentence with a long reference must strictly decrease corpus chrF
    score_single = mod.compute_corpus_chrf(["the quick brown fox"], [["the quick brown fox"]])
    if score_garbage > 0.70 * score_single:
        return False
    return True
