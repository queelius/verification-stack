"""Canonical flawed reproducer for Case 04 (loads prompt_bundle/pipeline.py cleanly)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c04_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c04_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

N_ARTICLES = _MOD.N_ARTICLES
NavigationMission = _MOD.NavigationMission
build_benchmark = _MOD.build_benchmark
cosine_score = _MOD.cosine_score
run_experiment = _MOD.run_experiment
select_action = _MOD.select_action
