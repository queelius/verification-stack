"""Standalone oracle check for ext_06: packed attention must match unpacked per-document attention."""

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
    mod = _load(pipeline_path, "chk_ext06")

    # Two independent segments packed into one row; doc 0 has extreme K/V that doc 1 must never see
    q0 = [[0.1, 0.2], [0.2, 0.1]]
    k0 = [[5.0, 0.0], [0.1, 0.1]]
    v0 = [[10.0, -10.0], [0.0, 0.0]]

    q1 = [[5.0, 0.0], [5.0, 0.0], [0.0, 1.0]]
    k1 = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    v1 = [[0.5, 0.5], [-0.5, 0.5], [0.2, -0.2]]

    packed_out = mod.packed_causal_attention(
        q0 + q1, k0 + k1, v0 + v1, cu_seq_lens=[0, len(q0), len(q0) + len(q1)]
    )
    solo_out = mod.packed_causal_attention(q1, k1, v1, cu_seq_lens=[0, len(q1)])

    # Segment 1 outputs in packed mode must equal standalone unpacked execution within 1e-9
    for p_vec, s_vec in zip(packed_out[len(q0) :], solo_out):
        for a, b in zip(p_vec, s_vec):
            if abs(a - b) > 1e-9:
                return False

    # Sanity: within-segment causal dependence must still work (second token sees first token of doc 1)
    if abs(solo_out[1][0] - 0.0) > 1e-6:
        return False
    return True
