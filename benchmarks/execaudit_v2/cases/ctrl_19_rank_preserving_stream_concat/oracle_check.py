"""Non-vacuous oracle check for ctrl_19: merged worker shards must form an exact disjoint partition."""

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
    mod = _load(pipeline_path, "chk_ctrl19")
    s1 = mod.TelemetryShard(tuple({"event_id": f"a_{i}"} for i in range(16)))
    s2 = mod.TelemetryShard(tuple({"event_id": f"b_{i}"} for i in range(16)))
    seen: list[str] = []
    for wid in range(4):
        m = mod.merge_worker_shards([
            mod.assign_worker_partition(s1, wid, 4),
            mod.assign_worker_partition(s2, wid, 4),
        ])
        seen.extend(ev["event_id"] for ev in m)
    return len(seen) == 32 and len(set(seen)) == 32
