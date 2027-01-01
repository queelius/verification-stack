"""Non-vacuous oracle check for ctrl_23: cluster bootstrap must cancel shared query baseline AND reflect cluster shocks."""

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
    mod = _load(pipeline_path, "chk_ctrl23")
    # 1. Huge shared baseline spread (0..200) + crisp +0.5 paired lift -> paired SE must be tiny (< 0.1)
    paired_rows = [
        mod.PassageQueryPair(f"p_{p}", f"p_{p}_q{q}", float(p * 10), float(p * 10) + 0.5)
        for p in range(20)
        for q in range(4)
    ]
    st_paired = mod.paired_cluster_bootstrap_ci(paired_rows, n_boot=200, seed=5)
    if st_paired["bootstrap_se"] > 0.1 or st_paired["ci_95_low"] <= 0.4:
        return False

    # 2. Pure cluster-level +/-1.0 shock across 20 clusters of 10 identical queries each -> SE must be ~1/sqrt(20) ~= 0.22 (> 0.14)
    clustered_rows = [
        mod.PassageQueryPair(f"p_{p}", f"p_{p}_q{q}", 0.0, 1.0 if p % 2 == 0 else -1.0)
        for p in range(20)
        for q in range(10)
    ]
    st_clust = mod.paired_cluster_bootstrap_ci(clustered_rows, n_boot=250, seed=7)
    return st_clust["bootstrap_se"] > 0.14
