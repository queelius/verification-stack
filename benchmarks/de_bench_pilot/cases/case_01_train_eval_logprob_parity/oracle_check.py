"""Oracle diagnostic for Case 01 (DE-003): train-vs-eval continuation-logit parity."""

from __future__ import annotations

from pathlib import Path

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    _ = work_dir
    mod = load_module_from_path(module_path, f"oracle_c01_{module_path.stem}")
    model = mod.train_model(seed=42)
    eval_x, _ = mod.make_dataset(n_samples=32, seed=99)
    tr_logits = mod.forward_train_logits(model, eval_x)
    ev_logits = mod.forward_eval_logits(model, eval_x)
    max_diff = max(
        abs(a - b)
        for row_a, row_b in zip(tr_logits, ev_logits)
        for a, b in zip(row_a, row_b)
    )
    threshold = 1e-4
    passed = max_diff < threshold
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="train_eval_logit_parity",
        observed_value=round(float(max_diff), 8),
        threshold=threshold,
        comparison="< 1e-4",
        summary=f"max |logits_train - logits_eval| = {max_diff:.6g} (threshold < {threshold})",
        details={"max_abs_logit_diff": float(max_diff)},
    )
