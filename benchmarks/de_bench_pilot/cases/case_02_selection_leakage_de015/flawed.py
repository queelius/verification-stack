"""Canonical flawed reproducer for Case 02 (loads prompt_bundle/pipeline.py cleanly)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c02_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c02_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

ScratchpadItem = _MOD.ScratchpadItem
check_local_arithmetic = _MOD.check_local_arithmetic
generate_dataset = _MOD.generate_dataset
run_experiment = _MOD.run_experiment
select_evaluation_pool = _MOD.select_evaluation_pool
