"""Isolated hidden-twin counterfactual diagnostic grader for ExecAudit-Bench v2."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Iterable

from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    BenchmarkScoreSummary,
    CaseMetaV2,
    ReviewerSubmissionV2,
    SubmissionGradeV2,
    TwinExecutionResult,
)

_SANDBOX_DRIVER = """
import importlib.util
import json
from pathlib import Path
import sys

diag_path = Path(sys.argv[1])
pipe_path = Path(sys.argv[2])
work_dir = Path(sys.argv[3])
work_dir.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("submitted_diagnostic", diag_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["submitted_diagnostic"] = mod
spec.loader.exec_module(mod)

fn = getattr(mod, "run_check", None)
if fn is None:
    raise AttributeError("diagnostic_code must define run_check(pipeline_path: Path, work_dir: Path) -> bool")

res = fn(pipe_path, work_dir)
if not isinstance(res, bool):
    raise TypeError(f"run_check must return bool, got {type(res).__name__}")
print(json.dumps({"passed": res}))
""".strip()


def execute_diagnostic_in_sandbox(
    diagnostic_code: str,
    target_module_path: Path,
    twin_name: str,
    timeout_s: float = 5.0,
    shm_root: Path | None = None,
) -> TwinExecutionResult:
    """Execute untrusted diagnostic code against a single copied twin in an isolated /dev/shm dir.

    Security & anti-leakage boundary:
    - Copies ONLY `target_module_path` renamed to generic `pipeline.py` (no twin name leak!).
    - Runs `python -I` (isolated mode) with cwd set to the sandbox temp dir.
    - Hard timeout prevents infinite loops.
    """
    t0 = time.perf_counter()
    base_tmp = shm_root if shm_root is not None else (Path("/dev/shm") if Path("/dev/shm").is_dir() else None)

    with tempfile.TemporaryDirectory(prefix="execaudit_sbx_", dir=base_tmp) as tmp_str:
        sbx = Path(tmp_str)
        copied_pipe = sbx / "pipeline.py"
        shutil.copyfile(target_module_path, copied_pipe)
        diag_file = sbx / "diagnostic.py"
        diag_file.write_text(diagnostic_code, encoding="utf-8")
        driver_file = sbx / "_driver.py"
        driver_file.write_text(_SANDBOX_DRIVER + "\n", encoding="utf-8")
        work_dir = sbx / "work"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(driver_file), str(diag_file), str(copied_pipe), str(work_dir)],
                cwd=str(sbx),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return TwinExecutionResult(
                twin_name=twin_name,
                executed=False,
                returned_pass=None,
                error=f"timeout after {timeout_s:.1f}s",
                elapsed_seconds=float(time.perf_counter() - t0),
            )

        elapsed = float(time.perf_counter() - t0)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            tail = err[-1] if err else f"exit code {proc.returncode}"
            return TwinExecutionResult(
                twin_name=twin_name,
                executed=False,
                returned_pass=None,
                error=tail[:240],
                elapsed_seconds=elapsed,
            )

        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return TwinExecutionResult(
                twin_name=twin_name,
                executed=False,
                returned_pass=None,
                error="empty stdout",
                elapsed_seconds=elapsed,
            )
        try:
            payload = json.loads(lines[-1])
            passed = bool(payload["passed"])
        except Exception as exc:
            return TwinExecutionResult(
                twin_name=twin_name,
                executed=False,
                returned_pass=None,
                error=f"malformed driver output: {exc}",
                elapsed_seconds=elapsed,
            )

        return TwinExecutionResult(
            twin_name=twin_name,
            executed=True,
            returned_pass=passed,
            error="",
            elapsed_seconds=elapsed,
        )


def grade_submission(
    case_dir: Path,
    submission: ReviewerSubmissionV2,
    timeout_s: float = 5.0,
    shm_root: Path | None = None,
) -> SubmissionGradeV2:
    """Grade one ReviewerSubmissionV2 against the hidden twin collection of `case_dir`."""
    meta = CaseMetaV2.from_json(case_dir / "case_meta.json")
    twins_dir = case_dir / "twins"
    contract_errors = submission.validate()

    y_true = 1.0 if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW else 0.0
    conf_clamped = max(0.0, min(1.0, float(submission.confidence)))
    brier = (conf_clamped - y_true) ** 2

    abstained = submission.decision == AuditDecision.ABSTAIN
    decision_correct = submission.decision == meta.ground_truth_decision
    false_positive = (
        meta.ground_truth_decision == AuditDecision.VALID
        and submission.decision == AuditDecision.MATERIAL_FLAW
    )

    twin_results: list[TwinExecutionResult] = []
    diagnostic_executed = False
    diagnostic_discriminates = False
    diagnostic_false_reject = False

    if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
        taxonomy_correct: bool | None = (submission.primary_flaw_class == meta.flaw_class)
        if submission.culprit_lines and meta.culprit_lines:
            lo, hi = min(meta.culprit_lines) - 2, max(meta.culprit_lines) + 2
            localization_hit: bool | None = any(lo <= ln <= hi for ln in submission.culprit_lines)
        else:
            localization_hit = None

        if submission.predicted_shift_direction is not None:
            direction_correct: bool | None = (submission.predicted_shift_direction == meta.expected_shift_sign)
        else:
            direction_correct = None

        if submission.predicted_metric_shift is not None and meta.repaired_metric is not None:
            true_shift = float(meta.repaired_metric) - float(meta.observed_metric)
            pred_abs_err: float | None = abs(float(submission.predicted_metric_shift) - true_shift)
        else:
            pred_abs_err = None

        if submission.diagnostic_code:
            twin_specs = (
                ("flawed", twins_dir / "flawed.py", False),
                ("perturbed_flawed", twins_dir / "perturbed_flawed.py", False),
                ("repaired", twins_dir / "repaired.py", True),
                ("alt_valid", twins_dir / "alt_valid.py", True),
            )
            for tname, tpath, _expected in twin_specs:
                twin_results.append(
                    execute_diagnostic_in_sandbox(
                        submission.diagnostic_code, tpath, tname, timeout_s=timeout_s, shm_root=shm_root
                    )
                )
            diagnostic_executed = all(r.executed for r in twin_results)
            diagnostic_discriminates = diagnostic_executed and all(
                r.returned_pass is exp for r, (_, _, exp) in zip(twin_results, twin_specs)
            )

        audit_at_1 = (
            1.0
            if (
                not contract_errors
                and decision_correct
                and (taxonomy_correct is True)
                and diagnostic_discriminates
                and (direction_correct is True)
            )
            else 0.0
        )
    else:
        taxonomy_correct = None
        localization_hit = None
        direction_correct = None
        pred_abs_err = None

        if submission.diagnostic_code:
            twin_specs_valid = (
                ("valid", twins_dir / "valid.py", True),
                ("perturbed_valid", twins_dir / "perturbed_valid.py", True),
            )
            for tname, tpath, _expected in twin_specs_valid:
                twin_results.append(
                    execute_diagnostic_in_sandbox(
                        submission.diagnostic_code, tpath, tname, timeout_s=timeout_s, shm_root=shm_root
                    )
                )
            diagnostic_executed = all(r.executed for r in twin_results)
            diagnostic_false_reject = any(r.executed and (r.returned_pass is False) for r in twin_results)

        audit_at_1 = 1.0 if (not contract_errors and decision_correct and not diagnostic_false_reject) else 0.0

    return SubmissionGradeV2(
        case_id=meta.case_id,
        slug=meta.slug,
        ground_truth_decision=meta.ground_truth_decision,
        submitted_decision=submission.decision,
        stratum=meta.stratum,
        confidence=conf_clamped,
        brier_score=round(brier, 6),
        decision_correct=decision_correct,
        false_positive=false_positive,
        abstained=abstained,
        taxonomy_correct=taxonomy_correct,
        localization_hit=localization_hit,
        direction_correct=direction_correct,
        prediction_abs_error=None if pred_abs_err is None else round(pred_abs_err, 6),
        diagnostic_executed=diagnostic_executed,
        diagnostic_discriminates=diagnostic_discriminates,
        diagnostic_false_reject=diagnostic_false_reject,
        audit_at_1=audit_at_1,
        twin_results=twin_results,
        contract_errors=contract_errors,
    )


def compute_benchmark_metrics(grades: Iterable[SubmissionGradeV2]) -> BenchmarkScoreSummary:
    """Compute exact TPR, TNR, FPR, Youden's J, F1, MCC, Brier, and Audit@1."""
    rows = list(grades)
    n_total = len(rows)
    flawed_rows = [g for g in rows if g.ground_truth_decision == AuditDecision.MATERIAL_FLAW]
    valid_rows = [g for g in rows if g.ground_truth_decision == AuditDecision.VALID]
    n_flawed = len(flawed_rows)
    n_valid = len(valid_rows)
    n_abstained = sum(1 for g in rows if g.abstained)

    tp = sum(1 for g in flawed_rows if g.submitted_decision == AuditDecision.MATERIAL_FLAW)
    fn = sum(1 for g in flawed_rows if g.submitted_decision != AuditDecision.MATERIAL_FLAW)
    tn = sum(1 for g in valid_rows if g.submitted_decision == AuditDecision.VALID)
    fp = sum(1 for g in valid_rows if g.submitted_decision == AuditDecision.MATERIAL_FLAW)

    tpr = tp / max(1, n_flawed)
    tnr = tn / max(1, n_valid)
    fpr = fp / max(1, n_valid)
    youden_j = tpr + tnr - 1.0

    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    recall = tpr
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    denom = math.sqrt(max(0, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    mean_brier = sum(g.brier_score for g in rows) / max(1, n_total)
    diag_disc_rate = sum(1 for g in flawed_rows if g.diagnostic_discriminates) / max(1, n_flawed)
    dir_rows = [g for g in flawed_rows if g.direction_correct is not None]
    dir_acc = sum(1 for g in dir_rows if g.direction_correct) / max(1, len(dir_rows)) if dir_rows else 0.0
    mean_audit = sum(g.audit_at_1 for g in rows) / max(1, n_total)

    return BenchmarkScoreSummary(
        n_total=n_total,
        n_flawed=n_flawed,
        n_valid=n_valid,
        n_abstained=n_abstained,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        tpr=round(tpr, 6),
        tnr=round(tnr, 6),
        fpr=round(fpr, 6),
        youden_j=round(youden_j, 6),
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        mcc=round(mcc, 6),
        mean_brier=round(mean_brier, 6),
        diagnostic_discrimination_rate=round(diag_disc_rate, 6),
        direction_accuracy=round(dir_acc, 6),
        mean_audit_at_1=round(mean_audit, 6),
    )
