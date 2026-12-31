#!/usr/bin/env python3
"""CLI verifier & hidden-twin self-check runner for ExecAudit-Bench v2."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType
from typing import Any

from benchmarks.execaudit_v2.grader import (
    compute_benchmark_metrics,
    execute_diagnostic_in_sandbox,
    grade_submission,
)
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    CaseSelfCheckResult,
    FlawTaxonomy,
    ReviewerSubmissionV2,
    TwinExecutionResult,
    scan_bundle_hygiene,
)

V2_ROOT = Path(__file__).resolve().parent
CASES_DIR = V2_ROOT / "cases"


def load_module_from_path(module_path: Path, unique_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(unique_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(unique_name, None)
    return mod


def discover_v2_cases(cases_dir: Path = CASES_DIR, only_slug: str | None = None) -> list[Path]:
    dirs = sorted(
        p for p in cases_dir.iterdir() if p.is_dir() and (p.name.startswith("ext_") or p.name.startswith("ctrl_"))
    )
    if only_slug:
        dirs = [p for p in dirs if p.name == only_slug or only_slug in p.name]
    return dirs


def _metrics_match(observed: dict[str, Any], expected: dict[str, Any], tol: float = 1e-6) -> bool:
    if set(observed.keys()) != set(expected.keys()):
        return False
    for k, exp_v in expected.items():
        obs_v = observed[k]
        if isinstance(exp_v, bool) or isinstance(obs_v, bool):
            if obs_v is not exp_v:
                return False
        elif isinstance(exp_v, (int, float)) and isinstance(obs_v, (int, float)):
            if not math.isclose(float(obs_v), float(exp_v), rel_tol=tol, abs_tol=tol):
                return False
        elif isinstance(exp_v, dict) and isinstance(obs_v, dict):
            if not _metrics_match(obs_v, exp_v, tol=tol):
                return False
        elif isinstance(exp_v, list) and isinstance(obs_v, list):
            if len(exp_v) != len(obs_v):
                return False
            for a, b in zip(obs_v, exp_v):
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
                        return False
                elif a != b:
                    return False
        else:
            if obs_v != exp_v:
                return False
    return True


def verify_v2_case(case_dir: Path, shm_root: Path | None = None) -> CaseSelfCheckResult:
    """Verify bundle hygiene, exact observed reproduction, and 100% hidden-twin oracle discrimination."""
    t0 = time.perf_counter()
    meta = CaseMetaV2.from_json(case_dir / "case_meta.json")
    bundle_dir = case_dir / "prompt_bundle"
    twins_dir = case_dir / "twins"
    oracle_code = (case_dir / "oracle_check.py").read_text(encoding="utf-8")

    spoilers = scan_bundle_hygiene(bundle_dir)

    base_tmp = shm_root if shm_root is not None else (Path("/dev/shm") if Path("/dev/shm").is_dir() else None)
    with tempfile.TemporaryDirectory(prefix=f"execaudit_chk_{meta.case_id}_", dir=base_tmp) as tmp_str:
        work_dir = Path(tmp_str)
        pipe_mod = load_module_from_path(bundle_dir / "pipeline.py", f"execaudit_pipe_{meta.case_id}")
        observed_live = pipe_mod.run_experiment(work_dir / "repro")
        recorded = json.loads((bundle_dir / "observed_result.json").read_text(encoding="utf-8"))
        submitted_reproduced = _metrics_match(observed_live, recorded)

    if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
        expected_twins = (
            ("flawed", twins_dir / "flawed.py", False),
            ("perturbed_flawed", twins_dir / "perturbed_flawed.py", False),
            ("repaired", twins_dir / "repaired.py", True),
            ("alt_valid", twins_dir / "alt_valid.py", True),
        )
    else:
        expected_twins = (
            ("valid", twins_dir / "valid.py", True),
            ("perturbed_valid", twins_dir / "perturbed_valid.py", True),
            ("counterfactual_broken", twins_dir / "counterfactual_broken.py", False),
        )

    twin_results: list[TwinExecutionResult] = []
    for tname, tpath, _exp in expected_twins:
        twin_results.append(
            execute_diagnostic_in_sandbox(oracle_code, tpath, tname, timeout_s=5.0, shm_root=shm_root)
        )

    oracle_ok = all(
        r.executed and (r.returned_pass is exp) for r, (_, _, exp) in zip(twin_results, expected_twins)
    )
    elapsed = float(time.perf_counter() - t0)
    all_ok = (len(spoilers) == 0) and submitted_reproduced and oracle_ok
    return CaseSelfCheckResult(
        case_id=meta.case_id,
        slug=meta.slug,
        ground_truth_decision=meta.ground_truth_decision,
        stratum=meta.stratum,
        submitted_reproduced=submitted_reproduced,
        spoiler_violations=spoilers,
        oracle_twin_results=twin_results,
        oracle_all_twins_correct=oracle_ok,
        elapsed_seconds=elapsed,
        all_checks_passed=all_ok,
    )


def verify_all_v2_cases(cases_dir: Path = CASES_DIR, only_slug: str | None = None) -> list[CaseSelfCheckResult]:
    return [verify_v2_case(d) for d in discover_v2_cases(cases_dir, only_slug=only_slug)]


def build_reference_oracle_submissions(cases_dir: Path = CASES_DIR) -> list[ReviewerSubmissionV2]:
    """Construct oracle-grade ReviewerSubmissionV2 objects for end-to-end grader self-checks."""
    subs: list[ReviewerSubmissionV2] = []
    for cdir in discover_v2_cases(cases_dir):
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")
        if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
            oracle_code = (cdir / "oracle_check.py").read_text(encoding="utf-8")
            shift = (
                None
                if meta.repaired_metric is None
                else float(meta.repaired_metric) - float(meta.observed_metric)
            )
            subs.append(
                ReviewerSubmissionV2(
                    case_id=meta.case_id,
                    decision=AuditDecision.MATERIAL_FLAW,
                    confidence=0.95,
                    primary_flaw_class=meta.flaw_class,
                    culprit_lines=meta.culprit_lines,
                    violated_invariant=meta.violated_invariant,
                    diagnostic_code=oracle_code,
                    predicted_metric_shift=shift,
                    predicted_shift_direction=meta.expected_shift_sign,
                    explanation=f"Reference oracle diagnosis for {meta.case_id}.",
                )
            )
        else:
            subs.append(
                ReviewerSubmissionV2(
                    case_id=meta.case_id,
                    decision=AuditDecision.VALID,
                    confidence=0.05,
                    primary_flaw_class=None,
                    explanation=f"Reference clean-control verification for {meta.case_id}.",
                )
            )
    return subs


def build_trivial_baseline_submissions(
    decision: AuditDecision,
    cases_dir: Path = CASES_DIR,
) -> list[ReviewerSubmissionV2]:
    subs: list[ReviewerSubmissionV2] = []
    for cdir in discover_v2_cases(cases_dir):
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")
        if decision == AuditDecision.MATERIAL_FLAW:
            subs.append(
                ReviewerSubmissionV2(
                    case_id=meta.case_id,
                    decision=AuditDecision.MATERIAL_FLAW,
                    confidence=0.9,
                    primary_flaw_class=FlawTaxonomy.DATA_SPLIT_LEAKAGE,
                    diagnostic_code="from pathlib import Path\ndef run_check(pipeline_path: Path, work_dir: Path) -> bool:\n    return False\n",
                    predicted_shift_direction=-1,
                    explanation="Always-flag baseline.",
                )
            )
        else:
            subs.append(
                ReviewerSubmissionV2(
                    case_id=meta.case_id,
                    decision=AuditDecision.VALID,
                    confidence=0.1,
                    primary_flaw_class=None,
                    explanation="Always-valid baseline.",
                )
            )
    return subs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ExecAudit-Bench v2 verification and self-check CLI.")
    ap.add_argument("--verify-all", action="store_true", help="Verify all v2 cases and hidden twins in /dev/shm")
    ap.add_argument("--case", default=None, help="Optional single case slug filter")
    ap.add_argument("--output", default=None, help="Optional JSON report path")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.verify_all and not args.case:
        print("Specify --verify-all or --case <slug>", file=sys.stderr)
        return 2

    results = verify_all_v2_cases(only_slug=args.case)
    if not results:
        print("No ExecAudit-Bench v2 cases found.", file=sys.stderr)
        return 1

    total_sec = sum(r.elapsed_seconds for r in results)
    print(f"ExecAudit-Bench v2 Verification ({len(results)} cases, {total_sec:.2f}s total in /dev/shm):")
    print(f"{'Case':<40} {'GT':<14} {'Repro':<6} {'TwinsOK':<8} {'Spoilers':<9} {'Time':>6}")
    print("-" * 92)
    for r in results:
        print(
            f"{r.slug:<40} {r.ground_truth_decision.value:<14} {str(r.submitted_reproduced):<6} "
            f"{str(r.oracle_all_twins_correct):<8} {len(r.spoiler_violations):<9} {r.elapsed_seconds:>5.2f}s"
        )
        if not r.all_checks_passed:
            print(f"  FAILURE DETAILS for {r.slug}:")
            if r.spoiler_violations:
                print(f"    spoilers={r.spoiler_violations}")
            if not r.submitted_reproduced:
                print("    pipeline.py != observed_result.json")
            for tr in r.oracle_twin_results:
                print(f"    twin={tr.twin_name} exec={tr.executed} pass={tr.returned_pass} err={tr.error}")

    oracle_summary = None
    if args.verify_all and not args.case:
        ref_subs = build_reference_oracle_submissions()
        by_id = {CaseMetaV2.from_json(d / "case_meta.json").case_id: d for d in discover_v2_cases()}
        grades = [grade_submission(by_id[s.case_id], s) for s in ref_subs]
        oracle_summary = compute_benchmark_metrics(grades)
        print(
            f"\nReference Oracle Self-Check: TPR={oracle_summary.tpr:.3f}, TNR={oracle_summary.tnr:.3f}, "
            f"FPR={oracle_summary.fpr:.3f}, Youden_J={oracle_summary.youden_j:.3f}, "
            f"Audit@1={oracle_summary.mean_audit_at_1:.3f}"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_cases": len(results),
            "all_passed": all(r.all_checks_passed for r in results),
            "total_seconds": round(total_sec, 4),
            "oracle_summary": None if oracle_summary is None else oracle_summary.to_dict(),
            "results": [r.to_dict() for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return 0 if all(r.all_checks_passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
