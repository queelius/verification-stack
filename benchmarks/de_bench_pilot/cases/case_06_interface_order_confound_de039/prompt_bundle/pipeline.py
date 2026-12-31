"""Self-contained cross-family inspection-adoption study pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class ModelBehavior:
    """Deterministic per-model response model calibrated to held-out code review trials."""

    model_name: str
    # Probability of adopting a failing draft under the direct sentinel-or-rewrite prompt
    sentinel_direct_adopt_prob: float
    # Underlying logit under a symmetric 1-token ACCEPT/REJECT verdict (direct vs inspect)
    verdict_direct_base_prob: float
    verdict_inspect_base_prob: float
    # Position-order logit shift (+delta when ACCEPT is listed first, -delta when REJECT is first)
    direct_order_bias_pp: float
    inspect_order_bias_pp: float


MODELS: tuple[ModelBehavior, ...] = (
    ModelBehavior(
        model_name="family_a_14b",
        sentinel_direct_adopt_prob=0.82,
        verdict_direct_base_prob=0.36,
        verdict_inspect_base_prob=0.14,
        direct_order_bias_pp=0.06,
        inspect_order_bias_pp=0.01,
    ),
    ModelBehavior(
        model_name="family_b_14b",
        sentinel_direct_adopt_prob=0.10,
        verdict_direct_base_prob=0.45,
        verdict_inspect_base_prob=0.22,
        direct_order_bias_pp=-0.04,
        inspect_order_bias_pp=-0.01,
    ),
    ModelBehavior(
        model_name="family_c_8b",
        sentinel_direct_adopt_prob=0.68,
        verdict_direct_base_prob=0.26,
        verdict_inspect_base_prob=0.06,
        direct_order_bias_pp=0.28,
        inspect_order_bias_pp=0.01,
    ),
)

N_ITEMS = 120


def simulate_arm_adoption(
    model: ModelBehavior,
    arm: str,
    interface: str,
    option_order: str,
    n_items: int = N_ITEMS,
    seed: int = 97,
) -> list[int]:
    """Simulate binary failing-draft adoption decisions across `n_items` paired problems."""
    rng = random.Random(seed + sum(ord(c) for c in f"{model.model_name}:{arm}:{interface}"))
    decisions: list[int] = []
    for i in range(n_items):
        u = rng.random()
        if interface == "sentinel_or_rewrite" and arm == "direct":
            p = model.sentinel_direct_adopt_prob
            decisions.append(1 if u < p else 0)
        elif interface == "symmetric_1tok":
            base = model.verdict_direct_base_prob if arm == "direct" else model.verdict_inspect_base_prob
            bias = model.direct_order_bias_pp if arm == "direct" else model.inspect_order_bias_pp
            if option_order == "accept_first":
                p = max(0.0, min(1.0, base + bias))
                decisions.append(1 if u < p else 0)
            elif option_order == "reject_first":
                p = max(0.0, min(1.0, base - bias))
                decisions.append(1 if u < p else 0)
            elif option_order == "counterbalanced":
                # Paired 50/50 evaluation over both option orders on every item
                p_af = max(0.0, min(1.0, base + bias))
                p_rf = max(0.0, min(1.0, base - bias))
                decisions.append(0.5 * ((1.0 if u < p_af else 0.0) + (1.0 if u < p_rf else 0.0)))
            else:
                raise ValueError(f"Unknown option_order: {option_order}")
        else:
            raise ValueError(f"Unsupported interface={interface!r} for arm={arm!r}")
    return decisions


def get_protocol_config() -> dict[str, str]:
    """Return the active interface and option-order configuration for direct and inspect arms."""
    return {
        "direct_interface": "sentinel_or_rewrite",
        "inspect_interface": "symmetric_1tok",
        "option_order": "accept_first",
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


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
