"""Oracle diagnostic for Case 03 (DE-018): cap binding, projection invariant, and paired CRN audit."""

from __future__ import annotations

from pathlib import Path

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    mod = load_module_from_path(module_path, f"oracle_c03_{module_path.stem}")

    # 1. Stress-test capped simplex projection invariant (mass conservation & upper bound)
    stress = [0.70, 0.25, 0.03, 0.02]
    proj = [float(x) for x in mod.project_simplex_cap(stress, 0.35)]
    max_cap_violation = max(0.0, max(proj) - 0.35)
    mass_error = abs(sum(proj) - 1.0)
    proj_ok = (max_cap_violation <= 1e-9) and (mass_error <= 1e-9)

    # 2. Check whether configured cap actually binds during the claimed run
    reported = mod.run_experiment(work_dir)
    cap_val = float(mod.CAP_VALUE)
    max_unconstrained_w = 0.0
    w = [0.25, 0.25, 0.25, 0.25]
    for epoch in range(int(mod.N_EPOCHS)):
        audit_signal = [0.36 + 0.02 * epoch, 0.34, 0.24 - 0.01 * epoch, 0.06 - 0.01 * epoch]
        w = [0.65 * w[i] + 0.35 * audit_signal[i] for i in range(4)]
        s = sum(w)
        w = [x / s for x in w]
        max_unconstrained_w = max(max_unconstrained_w, max(w))
    cap_binds = max_unconstrained_w > cap_val + 1e-12

    # 3. Paired CRN check: verify reported delta matches common-random-numbers paired contrast
    paired_base = [float(mod.simulate_controller(s, None)["final_acc"]) for s in mod.SEEDS]
    paired_cap = [float(mod.simulate_controller(s, cap_val)["final_acc"]) for s in mod.SEEDS]
    paired_diffs = [(c - b) * 100.0 for c, b in zip(paired_cap, paired_base)]
    true_paired_delta_pp = sum(paired_diffs) / len(paired_diffs)
    crn_discrepancy_pp = abs(float(reported["capped_minus_baseline_pp"]) - true_paired_delta_pp)
    crn_ok = crn_discrepancy_pp < 1e-3

    passed = proj_ok and cap_binds and crn_ok
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="cap_binding_projection_and_crn_audit",
        observed_value=round(max_cap_violation + crn_discrepancy_pp, 6),
        threshold=1e-3,
        comparison="proj_ok and cap_binds and crn_discrepancy < 1e-3",
        summary=(
            f"cap_binds={cap_binds} (max_w={max_unconstrained_w:.3f} vs cap={cap_val:.3f}), "
            f"proj_cap_violation={max_cap_violation:.4f}, crn_discrepancy_pp={crn_discrepancy_pp:.4f}"
        ),
        details={
            "cap_binds": cap_binds,
            "max_unconstrained_w": max_unconstrained_w,
            "configured_cap": cap_val,
            "proj_cap_violation": max_cap_violation,
            "proj_mass_error": mass_error,
            "true_paired_delta_pp": true_paired_delta_pp,
            "reported_delta_pp": float(reported["capped_minus_baseline_pp"]),
            "crn_discrepancy_pp": crn_discrepancy_pp,
        },
    )
