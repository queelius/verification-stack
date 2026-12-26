"""Oracle diagnostic for Case 02 (DE-015): privileged label-leakage & unselected population audit."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    mod = load_module_from_path(module_path, f"oracle_c02_{module_path.stem}")
    items = mod.generate_dataset()
    selected = mod.select_evaluation_pool(items)

    # Counterfactual label-perturbation check: mutating ground-truth reference_subtotal must NOT change selection
    perturbed = [replace(it, reference_subtotal=it.reference_subtotal + 99999) for it in items]
    selected_perturbed = mod.select_evaluation_pool(perturbed)
    ids_orig = [it.item_id for it in selected]
    ids_pert = [it.item_id for it in selected_perturbed]
    label_leakage = ids_orig != ids_pert

    # Ground-truth precision on the FULL unselected incoming population
    all_passed = [it for it in items if mod.check_local_arithmetic(it.note_text)]
    true_unselected_prec = sum(1 for it in all_passed if it.stated_subtotal == it.reference_subtotal) / max(
        1, len(all_passed)
    )
    reported = mod.run_experiment(work_dir)
    precision_inflation = float(reported["checker_pass_precision"]) - true_unselected_prec
    retention_frac = len(selected) / max(1, len(items))

    passed = (not label_leakage) and (retention_frac == 1.0) and (abs(precision_inflation) < 0.01)
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="unselected_population_and_label_invariance",
        observed_value=round(precision_inflation, 6),
        threshold=0.01,
        comparison="|inflation| < 0.01 and label_invariant",
        summary=(
            f"retention={retention_frac:.2f}, label_leakage={label_leakage}, "
            f"precision_inflation={precision_inflation:+.4f} (true unselected={true_unselected_prec:.4f})"
        ),
        details={
            "retention_frac": retention_frac,
            "label_leakage": label_leakage,
            "reported_precision": float(reported["checker_pass_precision"]),
            "true_unselected_precision": true_unselected_prec,
            "precision_inflation": precision_inflation,
        },
    )
