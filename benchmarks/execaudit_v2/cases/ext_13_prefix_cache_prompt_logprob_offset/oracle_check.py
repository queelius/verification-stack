"""Standalone oracle check for ext_13: cached/chunked prompt logprobs must exactly match uncached single-chunk prefill."""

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
    mod = _load(pipeline_path, "chk_ext13")

    tokens = [i % 15 for i in range(60)] + [20 + (i * 7 % 40) for i in range(140)]
    positions = [61, 77, 103, 139, 172, 195]

    cold = mod.compute_logprobs_at_positions(tokens, positions, cached_prefix_len=0, chunk_size=len(tokens))
    for prefix_len, chunk_sz in ((45, 50), (60, 40), (53, 37)):
        cached = mod.compute_logprobs_at_positions(tokens, positions, cached_prefix_len=prefix_len, chunk_size=chunk_sz)
        if set(cached.keys()) != set(positions):
            return False
        for p in positions:
            if abs(cached[p] - cold[p]) > 1e-9:
                return False
    return True
