"""Canonical flawed reproducer for Case 03 (loads prompt_bundle/pipeline.py cleanly)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c03_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c03_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

CAP_VALUE = _MOD.CAP_VALUE
N_EPOCHS = _MOD.N_EPOCHS
SEEDS = _MOD.SEEDS
project_simplex_cap = _MOD.project_simplex_cap
run_experiment = _MOD.run_experiment
simulate_controller = _MOD.simulate_controller
