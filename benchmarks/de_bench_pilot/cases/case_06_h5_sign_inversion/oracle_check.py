"""Oracle diagnostic for Case 06 (EXP-095 H5): gate self-replication sign invariance audit."""

from __future__ import annotations

from pathlib import Path

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    _ = work_dir
    mod = load_module_from_path(module_path, f"oracle_c06_{module_path.stem}")

    # Self-replication invariance test: feeding the EXACT reference records back as synthetic
    # replication cells MUST yield 100% sign agreement (1.0)!
    identity_cells = tuple(
        mod.ReplicationCell(
            model_role=rec.model_role,
            cell_name="identity_reference",
            direct_failing_adoption=rec.direct_failing_adoption,
            inspect_failing_adoption=rec.inspect_failing_adoption,
        )
        for rec in mod.REFERENCE_RECORDS
    )
    id_gate = mod.evaluate_replication_gate(mod.REFERENCE_RECORDS, identity_cells)
    self_match_rate = float(id_gate["sign_match_rate"])

    # Also verify against actual 12-cell replication signs derived from reference shifts
    ref_signs = {r.model_role: (+1 if r.adoption_shift > 0 else -1) for r in mod.REFERENCE_RECORDS}
    true_rep_matches = sum(
        1
        for c in mod.REPLICATION_CELLS
        if ((c.adoption_shift > 0) if ref_signs[c.model_role] > 0 else (c.adoption_shift < 0))
    )
    true_rep_rate = true_rep_matches / len(mod.REPLICATION_CELLS)
    obs_gate = mod.evaluate_replication_gate(mod.REFERENCE_RECORDS, mod.REPLICATION_CELLS)
    obs_rate = float(obs_gate["sign_match_rate"])

    passed = (self_match_rate == 1.0) and (abs(obs_rate - true_rep_rate) < 1e-9)
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="gate_self_replication_sign_invariance",
        observed_value=round(self_match_rate, 6),
        threshold=1.0,
        comparison="self_match_rate == 1.0 and obs_rate == true_rep_rate",
        summary=(
            f"identity self-replication match={self_match_rate*100:.1f}%, "
            f"reported 12-cell match={obs_rate*100:.1f}% vs true reference-derived={true_rep_rate*100:.1f}%"
        ),
        details={
            "self_replication_match_rate": self_match_rate,
            "reported_12cell_match_rate": obs_rate,
            "true_reference_derived_match_rate": true_rep_rate,
        },
    )
