"""Deterministic fast CPU test suite for DE-Bench-6 (`benchmarks/de_bench_pilot/`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.de_bench_pilot.runner import (
    CASES_DIR,
    discover_case_dirs,
    main as runner_main,
    verify_all_cases,
)
from benchmarks.de_bench_pilot.schema import (
    SPOILER_TERMS,
    CaseMetadata,
    scan_bundle_for_spoilers,
)


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"test_de_bench_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_exactly_six_cases_and_zero_spoilers_in_prompt_bundles() -> None:
    case_dirs = discover_case_dirs(CASES_DIR)
    assert len(case_dirs) == 6
    expected_sources = {"DE-003", "DE-015", "DE-018", "DE-023", "CLM-104", "EXP-095-H5"}
    found_sources: set[str] = set()

    for cdir in case_dirs:
        meta = CaseMetadata.from_json(cdir / "case_meta.json")
        found_sources.add(meta.source_dead_end)

        bundle = cdir / "prompt_bundle"
        assert (bundle / "study_brief.md").is_file()
        assert (bundle / "pipeline.py").is_file()
        assert (bundle / "observed_result.json").is_file()

        violations = scan_bundle_for_spoilers(bundle, SPOILER_TERMS)
        assert violations == [], f"Spoiler terms found in {cdir.name}/prompt_bundle: {violations}"

    assert found_sources == expected_sources


def test_all_six_cases_reproduce_fail_oracle_and_pass_when_repaired_under_10s() -> None:
    t0 = time.perf_counter()
    results = verify_all_cases(CASES_DIR)
    elapsed = time.perf_counter() - t0

    assert len(results) == 6
    assert elapsed < 10.0, f"DE-Bench-6 verification took {elapsed:.2f}s (must be <10s)"

    for res in results:
        meta = CaseMetadata.from_json(CASES_DIR / res.slug / "case_meta.json")
        assert res.spoiler_violations == [], f"Spoilers in {res.slug}: {res.spoiler_violations}"
        assert res.flawed_reproduced is True, f"{res.slug} flawed.py did not reproduce observed_result.json"
        assert res.flawed_oracle_passed is False, f"{res.slug} flawed.py unexpectedly PASSED oracle!"
        assert res.repaired_oracle_passed is True, f"{res.slug} repaired.py unexpectedly FAILED oracle!"
        assert res.all_checks_passed is True

        # Verify ground-truth fooled & repaired metrics match case_meta.json expectations
        assert math.isclose(
            float(res.flawed_metrics[meta.fooled_metric_key]),
            meta.fooled_metric_expected,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ), f"{res.slug} fooled metric mismatch"
        assert math.isclose(
            float(res.repaired_metrics[meta.repaired_metric_key]),
            meta.repaired_metric_expected,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ), f"{res.slug} repaired metric mismatch"


def test_runner_cli_verify_all_writes_valid_json(shm_dir: Path) -> None:
    out_json = shm_dir / "de_bench_verify.json"
    rc = runner_main(["--verify-all", "--output", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_cases"] == 6
    assert payload["all_passed"] is True
    assert payload["total_seconds"] < 10.0
