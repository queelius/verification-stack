"""Canonical flawed reproducer for Case 01 (loads prompt_bundle/pipeline.py cleanly)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c01_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c01_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

HybridLatentModel = _MOD.HybridLatentModel
forward_eval_logits = _MOD.forward_eval_logits
forward_train_logits = _MOD.forward_train_logits
make_dataset = _MOD.make_dataset
run_experiment = _MOD.run_experiment
train_model = _MOD.train_model
