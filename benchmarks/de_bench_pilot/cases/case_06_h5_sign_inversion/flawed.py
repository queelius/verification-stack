"""Canonical flawed reproducer for Case 06 (loads prompt_bundle/pipeline.py cleanly)."""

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

REFERENCE_RECORDS = _MOD.REFERENCE_RECORDS
REPLICATION_CELLS = _MOD.REPLICATION_CELLS
ReferenceRecord = _MOD.ReferenceRecord
ReplicationCell = _MOD.ReplicationCell
evaluate_replication_gate = _MOD.evaluate_replication_gate
run_experiment = _MOD.run_experiment
