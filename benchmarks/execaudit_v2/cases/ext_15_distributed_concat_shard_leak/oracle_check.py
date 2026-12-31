"""Standalone oracle check for ext_15: rank partitions after split+concat must be pairwise disjoint and cover all rows once."""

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
    mod = _load(pipeline_path, "chk_ext15")

    s1 = mod.ShardedIterableStream(rows=tuple({"id": f"x_{i}"} for i in range(12)))
    s2 = mod.ShardedIterableStream(rows=tuple({"id": f"y_{i}"} for i in range(12)))
    all_expected = {f"x_{i}" for i in range(12)} | {f"y_{i}" for i in range(12)}

    seen_ids: list[str] = []
    for rank in range(4):
        sharded = [mod.split_stream_by_rank(s1, rank, 4), mod.split_stream_by_rank(s2, rank, 4)]
        merged = mod.concatenate_streams(sharded)
        rank_ids = [r["id"] for r in merged]
        if len(rank_ids) != 6:
            return False
        seen_ids.extend(rank_ids)

    # Exact partition invariant: every item seen once, zero cross-rank duplicates
    if len(seen_ids) != len(all_expected):
        return False
    if set(seen_ids) != all_expected:
        return False
    return True
