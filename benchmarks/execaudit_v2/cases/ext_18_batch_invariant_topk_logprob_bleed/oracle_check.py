"""Standalone oracle check for ext_18: top-k logprobs under batch_invariant=True must not depend on neighbor k."""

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
    mod = _load(pipeline_path, "chk_ext18")
    # Target with multiple tied bf16-style logits asking for k=2
    target = mod.LogprobRequest(
        "t", (-1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -3.0, -4.0, -5.0, -6.0), 2
    )
    alone = mod.compute_batch_topk_logprobs([target], batch_invariant=True)["t"]
    for nk in (3, 5, 7, 9):
        neighbor = mod.LogprobRequest(
            "nb", (-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0), nk
        )
        batched = mod.compute_batch_topk_logprobs([target, neighbor], batch_invariant=True)["t"]
        if batched != alone:
            return False
    # Also verify canonical lowest-token-id ordering among tied maxima
    return [tid for tid, _ in alone] == [0, 1]
