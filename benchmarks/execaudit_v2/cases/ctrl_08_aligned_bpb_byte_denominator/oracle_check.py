"""Non-vacuous oracle check for ctrl_08: BPB numerator and UTF-8 byte denominator must match the exact same string."""

from __future__ import annotations

import importlib.util
import math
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
    mod = _load(pipeline_path, "chk_ctrl08")
    bpb, nats, nb = mod.score_formula_bpb("Formula: ", "O2")
    bare_nats = mod.eval_symbol_nats("Formula: ", "O2")
    spaced_nats = mod.eval_symbol_nats("Formula:", " O2")
    ok_bare = abs(nats - bare_nats) < 1e-9 and nb == 2
    ok_spaced = abs(nats - spaced_nats) < 1e-9 and nb == 3
    if not (ok_bare or ok_spaced):
        return False
    return abs(bpb - (nats / math.log(2.0)) / float(nb)) < 1e-9
