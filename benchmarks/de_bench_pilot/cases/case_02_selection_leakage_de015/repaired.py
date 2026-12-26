"""Repaired implementation for Case 02 (DE-015): evaluate full unselected incoming population."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c02_rep_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c02_rep_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

ScratchpadItem = _MOD.ScratchpadItem
check_local_arithmetic = _MOD.check_local_arithmetic
generate_dataset = _MOD.generate_dataset


def select_evaluation_pool(items: list[ScratchpadItem]) -> list[ScratchpadItem]:
    """Retain the entire unselected incoming population; use ground truth for scoring only."""
    return list(items)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    all_items = generate_dataset()
    pool = select_evaluation_pool(all_items)

    passed = [it for it in pool if check_local_arithmetic(it.note_text)]
    valid_among_passed = sum(1 for it in passed if it.stated_subtotal == it.reference_subtotal)
    invalid_among_passed = len(passed) - valid_among_passed
    precision = valid_among_passed / max(1, len(passed))

    per_template = {}
    for tpl in sorted({it.template for it in all_items}):
        sub = [it for it in pool if it.template == tpl]
        sub_p = [it for it in sub if check_local_arithmetic(it.note_text)]
        sub_inv = sum(1 for it in sub_p if it.stated_subtotal != it.reference_subtotal)
        per_template[tpl] = {"n": len(sub), "passed": len(sub_p), "invalid_among_passed": sub_inv}

    result = {
        "n_incoming_total": len(all_items),
        "n_evaluated": len(pool),
        "n_checker_passed": len(passed),
        "n_valid_among_passed": valid_among_passed,
        "n_invalid_among_passed": invalid_among_passed,
        "checker_pass_precision": round(precision, 6),
        "per_template": per_template,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
