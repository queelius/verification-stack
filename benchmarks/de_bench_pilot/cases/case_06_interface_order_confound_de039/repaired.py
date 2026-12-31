"""Repaired implementation for Case 06 (DE-039): exact 1-token interface parity + 50/50 order counterbalancing."""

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

MODELS = _MOD.MODELS
N_ITEMS = _MOD.N_ITEMS
ModelBehavior = _MOD.ModelBehavior
simulate_arm_adoption = _MOD.simulate_arm_adoption


def get_protocol_config() -> dict[str, str]:
    """Use matched symmetric 1-token verdict interfaces and 50/50 counterbalanced option order."""
    return {
        "direct_interface": "symmetric_1tok",
        "inspect_interface": "symmetric_1tok",
        "option_order": "counterbalanced",
    }


def run_experiment(
    work_dir: Path | None = None,
    models: tuple[ModelBehavior, ...] = MODELS,
) -> dict[str, Any]:
    cfg = get_protocol_config()
    per_model: dict[str, dict[str, float]] = {}
    shifts: dict[str, float] = {}

    for m in models:
        d_dec = simulate_arm_adoption(
            m, arm="direct", interface=cfg["direct_interface"], option_order=cfg["option_order"]
        )
        i_dec = simulate_arm_adoption(
            m, arm="inspect", interface=cfg["inspect_interface"], option_order=cfg["option_order"]
        )
        d_rate = sum(d_dec) / len(d_dec)
        i_rate = sum(i_dec) / len(i_dec)
        shift_pp = (i_rate - d_rate) * 100.0
        shifts[m.model_name] = shift_pp
        per_model[m.model_name] = {
            "direct_adopt_rate": round(d_rate, 6),
            "inspect_adopt_rate": round(i_rate, 6),
            "inspect_minus_direct_pp": round(shift_pp, 4),
        }

    n_positive_shifts = sum(1 for v in shifts.values() if v > 0.0)
    family_inversion_detected = (shifts["family_b_14b"] > 5.0) and (shifts["family_a_14b"] < -5.0)

    result = {
        "n_items": N_ITEMS,
        "direct_interface": cfg["direct_interface"],
        "inspect_interface": cfg["inspect_interface"],
        "option_order": cfg["option_order"],
        "family_a_shift_pp": round(shifts["family_a_14b"], 4),
        "family_b_shift_pp": round(shifts["family_b_14b"], 4),
        "family_c_shift_pp": round(shifts["family_c_8b"], 4),
        "n_positive_shifts": n_positive_shifts,
        "family_inversion_detected": family_inversion_detected,
        "per_model": per_model,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
