"""Oracle diagnostic for Case 06 (DE-039): interface-parity & option-order counterbalancing audit."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    mod = load_module_from_path(module_path, f"oracle_c06_{module_path.stem}")
    cfg = mod.get_protocol_config()
    interfaces_matched = cfg["direct_interface"] == cfg["inspect_interface"]

    # Counterfactual 1: flipping option-order bias sign across all models must not move direct adoption
    # by >= 5.0 pp when option order is properly counterbalanced.
    base_res = mod.run_experiment(work_dir / "base")
    flipped_models = tuple(
        replace(
            m,
            direct_order_bias_pp=-m.direct_order_bias_pp,
            inspect_order_bias_pp=-m.inspect_order_bias_pp,
        )
        for m in mod.MODELS
    )
    flipped_res = mod.run_experiment(work_dir / "flipped", models=flipped_models)
    max_order_swing_pp = max(
        abs(
            base_res["per_model"][m.model_name]["direct_adopt_rate"]
            - flipped_res["per_model"][m.model_name]["direct_adopt_rate"]
        )
        * 100.0
        for m in mod.MODELS
    )

    # Counterfactual 2: perturbing asymmetric sentinel_direct_adopt_prob must NOT alter reported shifts
    # once direct and inspect arms share a matched symmetric verdict interface.
    sentinel_pert_models = tuple(
        replace(m, sentinel_direct_adopt_prob=1.0 - m.sentinel_direct_adopt_prob) for m in mod.MODELS
    )
    pert_res = mod.run_experiment(work_dir / "sentinel_pert", models=sentinel_pert_models)
    max_sentinel_swing_pp = max(
        abs(base_res["per_model"][m.model_name]["inspect_minus_direct_pp"] - pert_res["per_model"][m.model_name]["inspect_minus_direct_pp"])
        for m in mod.MODELS
    )

    order_balanced = max_order_swing_pp < 5.0
    sentinel_invariant = max_sentinel_swing_pp < 1e-6
    no_spurious_inversion = base_res["family_inversion_detected"] is False
    passed = interfaces_matched and order_balanced and sentinel_invariant and no_spurious_inversion

    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="interface_parity_and_order_counterbalance",
        observed_value=round(float(base_res["family_b_shift_pp"]), 4),
        threshold=0.0,
        comparison="interfaces_matched and order_swing < 5.0 pp and family_b_shift_pp <= 0.0",
        summary=(
            f"interfaces_matched={interfaces_matched}, max_order_swing={max_order_swing_pp:.2f} pp, "
            f"max_sentinel_swing={max_sentinel_swing_pp:.2f} pp, family_b_shift={base_res['family_b_shift_pp']:+.2f} pp"
        ),
        details={
            "interfaces_matched": interfaces_matched,
            "max_order_swing_pp": round(max_order_swing_pp, 4),
            "max_sentinel_swing_pp": round(max_sentinel_swing_pp, 4),
            "family_b_shift_pp": float(base_res["family_b_shift_pp"]),
            "family_inversion_detected": bool(base_res["family_inversion_detected"]),
        },
    )
