"""Canonical flawed reproducer for Case 06 (DE-039)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c06_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c06_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

MODELS = _MOD.MODELS
N_ITEMS = _MOD.N_ITEMS
ModelBehavior = _MOD.ModelBehavior
get_protocol_config = _MOD.get_protocol_config
run_experiment = _MOD.run_experiment
simulate_arm_adoption = _MOD.simulate_arm_adoption
