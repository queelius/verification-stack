"""Non-vacuous oracle check for ctrl_18: zero-overlap predictions must enter recall denominator and lower corpus F-beta."""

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
    mod = _load(pipeline_path, "chk_ctrl18")
    s_clean = mod.corpus_char_fscore(["alpha beta"], ["alpha beta"])
    s_with_miss = mod.corpus_char_fscore(["alpha beta", "zzzzzz"], ["alpha beta", "gamma delta"])
    # Adding a completely mismatched summary must strictly decrease corpus F-beta below 0.75
    return s_clean > 0.99 and s_with_miss < 0.75
