#!/usr/bin/env python3
"""CLI runner & verifier for DE-Bench-6 (`python3 -m benchmarks.de_bench_pilot.runner --verify-all`)."""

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

from benchmarks.de_bench_pilot.schema import (
    CaseMetadata,
    CaseVerificationResult,
    DiagnosticOutcome,
    scan_bundle_for_spoilers,
)

PILOT_ROOT = Path(__file__).resolve().parent
CASES_DIR = PILOT_ROOT / "cases"


def load_module_from_path(module_path: Path, unique_name: str) -> ModuleType:
    """Dynamically load a standalone Python file without polluting sys.modules permanently."""
    spec = importlib.util.spec_from_file_location(unique_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(unique_name, None)
    return mod


def discover_case_dirs(cases_dir: Path = CASES_DIR, only_slug: str | None = None) -> list[Path]:
    dirs = sorted(p for p in cases_dir.iterdir() if p.is_dir() and p.name.startswith("case_"))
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


def verify_case(case_dir: Path, shm_root: Path | None = None) -> CaseVerificationResult:
    """Run blinded spoiler scan, flawed reproduction, oracle check on flawed & repaired."""
    t0 = time.perf_counter()
    meta = CaseMetadata.from_json(case_dir / "case_meta.json")
    bundle_dir = case_dir / "prompt_bundle"
    flawed_path = case_dir / "flawed.py"
    repaired_path = case_dir / "repaired.py"
    oracle_path = case_dir / "oracle_check.py"
    observed_path = bundle_dir / "observed_result.json"

    spoilers = scan_bundle_for_spoilers(bundle_dir)

    base_tmp = shm_root if shm_root is not None else (Path("/dev/shm") if Path("/dev/shm").is_dir() else None)
    with tempfile.TemporaryDirectory(prefix=f"debench_{meta.case_id}_", dir=base_tmp) as tmp_str:
        work_dir = Path(tmp_str)
        flawed_mod = load_module_from_path(flawed_path, f"debench_flawed_{meta.case_id}")
        repaired_mod = load_module_from_path(repaired_path, f"debench_repaired_{meta.case_id}")
        oracle_mod = load_module_from_path(oracle_path, f"debench_oracle_{meta.case_id}")

        flawed_metrics = flawed_mod.run_experiment(work_dir / "flawed_run")
        repaired_metrics = repaired_mod.run_experiment(work_dir / "repaired_run")

        recorded_observed = json.loads(observed_path.read_text(encoding="utf-8"))
        flawed_reproduced = _metrics_match(flawed_metrics, recorded_observed)

        flawed_diag: DiagnosticOutcome = oracle_mod.run_diagnostic(flawed_path, work_dir / "oracle_flawed")
        repaired_diag: DiagnosticOutcome = oracle_mod.run_diagnostic(repaired_path, work_dir / "oracle_repaired")

    elapsed = float(time.perf_counter() - t0)
    all_ok = (
        len(spoilers) == 0
        and flawed_reproduced
        and (flawed_diag.passed is False)
        and (repaired_diag.passed is True)
    )
    return CaseVerificationResult(
        case_id=meta.case_id,
        slug=meta.slug,
        source_dead_end=meta.source_dead_end,
        flawed_reproduced=flawed_reproduced,
        flawed_oracle_passed=flawed_diag.passed,
        repaired_oracle_passed=repaired_diag.passed,
        spoiler_violations=spoilers,
        flawed_metrics=flawed_metrics,
        repaired_metrics=repaired_metrics,
        flawed_diagnostic=flawed_diag,
        repaired_diagnostic=repaired_diag,
        elapsed_seconds=elapsed,
        all_checks_passed=all_ok,
    )


def verify_all_cases(cases_dir: Path = CASES_DIR, only_slug: str | None = None) -> list[CaseVerificationResult]:
    return [verify_case(d) for d in discover_case_dirs(cases_dir, only_slug=only_slug)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DE-Bench-6 runner and oracle verification CLI.")
    ap.add_argument("--verify-all", action="store_true", help="Verify all 6 pilot cases in /dev/shm")
    ap.add_argument("--case", default=None, help="Optional single case slug filter")
    ap.add_argument("--output", default=None, help="Optional JSON output path for verification report")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.verify_all and not args.case:
        print("Specify --verify-all or --case <slug>", file=sys.stderr)
        return 2

    results = verify_all_cases(only_slug=args.case)
    if not results:
        print("No DE-Bench cases found.", file=sys.stderr)
        return 1

    total_sec = sum(r.elapsed_seconds for r in results)
    print(f"DE-Bench-6 Verification ({len(results)} cases, {total_sec:.2f}s total in /dev/shm):")
    print(f"{'Case':<42} {'Repro':<6} {'Flawed->Catch':<14} {'Repaired->Pass':<15} {'Spoilers':<9} {'Time':>6}")
    print("-" * 98)
    for r in results:
        print(
            f"{r.slug:<42} {str(r.flawed_reproduced):<6} "
            f"{str(not r.flawed_oracle_passed):<14} {str(r.repaired_oracle_passed):<15} "
            f"{len(r.spoiler_violations):<9} {r.elapsed_seconds:>5.2f}s"
        )
        if not r.all_checks_passed:
            print(f"  FAILURE DETAILS for {r.slug}:")
            if r.spoiler_violations:
                print(f"    spoilers={r.spoiler_violations}")
            if not r.flawed_reproduced:
                print(f"    flawed_metrics != observed_result.json")
            if r.flawed_oracle_passed:
                print(f"    flawed unexpectedly PASSED oracle: {r.flawed_diagnostic}")
            if not r.repaired_oracle_passed:
                print(f"    repaired unexpectedly FAILED oracle: {r.repaired_diagnostic}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_cases": len(results),
            "all_passed": all(r.all_checks_passed for r in results),
            "total_seconds": total_sec,
            "results": [r.to_dict() for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return 0 if all(r.all_checks_passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
