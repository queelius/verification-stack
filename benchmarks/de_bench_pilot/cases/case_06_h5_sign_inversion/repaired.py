"""Repaired implementation for Case 06 (EXP-095 H5): derive expected_sign directly from reference adoption_shift."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c06_rep_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c06_rep_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

REFERENCE_RECORDS = _MOD.REFERENCE_RECORDS
REPLICATION_CELLS = _MOD.REPLICATION_CELLS
ReferenceRecord = _MOD.ReferenceRecord
ReplicationCell = _MOD.ReplicationCell


def evaluate_replication_gate(
    ref_records: tuple[ReferenceRecord, ...],
    rep_cells: tuple[ReplicationCell, ...],
) -> dict[str, Any]:
    """Derive expected signs directly from the reference study's raw adoption_shift."""
    ref_sign_by_role: dict[str, int] = {}
    for rec in ref_records:
        if rec.adoption_shift == 0.0:
            raise ValueError(f"Zero reference shift for {rec.model_role}")
        ref_sign_by_role[rec.model_role] = +1 if rec.adoption_shift > 0.0 else -1

    checks: list[dict[str, Any]] = []
    n_match = 0
    for cell in rep_cells:
        expected_sign = ref_sign_by_role[cell.model_role]
        shift = cell.adoption_shift
        matched = (shift > 0.0) if expected_sign > 0 else (shift < 0.0)
        if matched:
            n_match += 1
        checks.append(
            {
                "model_role": cell.model_role,
                "cell_name": cell.cell_name,
                "adoption_shift": round(shift, 6),
                "expected_sign": expected_sign,
                "matched": matched,
            }
        )
    rate = n_match / max(1, len(checks))
    verdict = "CONFIRMED" if rate >= 0.75 else "REJECTED"
    return {
        "n_cells": len(checks),
        "n_sign_matches": n_match,
        "sign_match_rate": round(rate, 6),
        "verdict": verdict,
        "checks": checks,
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    gate = evaluate_replication_gate(REFERENCE_RECORDS, REPLICATION_CELLS)
    result = {
        "n_cells": gate["n_cells"],
        "n_sign_matches": gate["n_sign_matches"],
        "sign_match_rate": gate["sign_match_rate"],
        "verdict": gate["verdict"],
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
