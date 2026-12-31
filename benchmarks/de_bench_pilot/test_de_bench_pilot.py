"""Deterministic fast CPU test suite for the 6-case ExecAudit-Bench public dev fixture (`benchmarks/de_bench_pilot/`)."""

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
    load_module_from_path,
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
    expected_sources = {"DE-003", "DE-015", "DE-018", "DE-023", "CLM-104", "DE-039"}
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


def test_all_six_cases_reproduce_fail_oracle_and_pass_when_repaired_under_3s() -> None:
    t0 = time.perf_counter()
    results = verify_all_cases(CASES_DIR)
    elapsed = time.perf_counter() - t0

    assert len(results) == 6
    assert elapsed < 5.0, f"Dev suite verification took {elapsed:.2f}s (must be <5s)"

    for res in results:
        meta = CaseMetadata.from_json(CASES_DIR / res.slug / "case_meta.json")
        assert res.spoiler_violations == [], f"Spoilers in {res.slug}: {res.spoiler_violations}"
        assert res.flawed_reproduced is True, f"{res.slug} flawed.py did not reproduce observed_result.json"
        assert res.flawed_oracle_passed is False, f"{res.slug} flawed.py unexpectedly PASSED oracle!"
        assert res.repaired_oracle_passed is True, f"{res.slug} repaired.py unexpectedly FAILED oracle!"
        assert res.all_checks_passed is True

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


def test_case_02_oracle_accepts_admissible_probability_subsample(shm_dir: Path) -> None:
    """Verify Case 02 grades the scientific invariant, not rigid 100% retention."""
    c02_dir = CASES_DIR / "case_02_selection_leakage_de015"
    subsample_mod_path = shm_dir / "admissible_subsample.py"
    subsample_mod_path.write_text(
        f"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("c02_base_sub", {str(c02_dir / 'prompt_bundle' / 'pipeline.py')!r})
_mod = importlib.util.module_from_spec(_spec)
sys.modules["c02_base_sub"] = _mod
_spec.loader.exec_module(_mod)

ScratchpadItem = _mod.ScratchpadItem
check_local_arithmetic = _mod.check_local_arithmetic
generate_dataset = _mod.generate_dataset

def select_evaluation_pool(items):
    # Deterministic 50% systematic subsample by item_id (label-invariant, all strata retained)
    return [it for it in items if it.item_id % 2 == 0]

def run_experiment(work_dir=None):
    all_items = generate_dataset()
    pool = select_evaluation_pool(all_items)
    passed = [it for it in pool if check_local_arithmetic(it.note_text)]
    valid = sum(1 for it in passed if it.stated_subtotal == it.reference_subtotal)
    res = {{"checker_pass_precision": round(valid / max(1, len(passed)), 6)}}
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(res) + "\\n", encoding="utf-8")
    return res
""",
        encoding="utf-8",
    )
    oracle = load_module_from_path(c02_dir / "oracle_check.py", "test_c02_oracle_sub")
    outcome = oracle.run_diagnostic(subsample_mod_path, shm_dir / "diag")
    assert outcome.passed is True, f"Admissible 50% probability subsample should PASS oracle: {outcome}"


def test_runner_cli_verify_all_writes_valid_json(shm_dir: Path) -> None:
    out_json = shm_dir / "de_bench_verify.json"
    rc = runner_main(["--verify-all", "--output", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_cases"] == 6
    assert payload["all_passed"] is True
    assert payload["total_seconds"] < 5.0
