"""Standalone oracle check for ext_02: default greedy parity across backends."""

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
    mod = _load(pipeline_path, "chk_ext02")
    raw = {"until": ["\n"], "max_gen_toks": 32}
    items = mod.build_eval_items(n_items=40, seed=555)

    # Default decoding (no do_sample, no temperature) must be deterministic and identical across backends
    preds_a = [mod.decode_backend_a(it, raw, random.Random(1)) for it in items]
    preds_b1 = [mod.decode_backend_b(it, raw, random.Random(1)) for it in items]
    preds_b2 = [mod.decode_backend_b(it, raw, random.Random(999)) for it in items]

    if preds_b1 != preds_b2:
        return False
    if preds_a != preds_b1:
        return False
    return True
