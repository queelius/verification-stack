"""Deterministic CPU test suite for ExecAudit-Bench v2 (`benchmarks/execaudit_v2/`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.grader import (
    compute_benchmark_metrics,
    execute_diagnostic_in_sandbox,
    grade_submission,
)
from benchmarks.execaudit_v2.runner import (
    CASES_DIR,
    build_reference_oracle_submissions,
    build_trivial_baseline_submissions,
    discover_v2_cases,
    main as runner_main,
    verify_all_v2_cases,
)
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    CaseStratum,
    FlawTaxonomy,
    ReviewerSubmissionV2,
    scan_bundle_hygiene,
)


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"test_execaudit_v2_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_fifty_v2_cases_zero_spoilers_and_exact_twin_verification_under_25s() -> None:
    case_dirs = discover_v2_cases(CASES_DIR)
    assert len(case_dirs) == 50

    strata_counts: dict[CaseStratum, int] = {}
    taxonomy_counts: dict[FlawTaxonomy, int] = {}
    flawed_count = 0
    valid_count = 0
    ext_repos: set[str] = set()
    ext_1_15_repos: set[str] = set()
    ext_16_20_repos: set[str] = set()
    new_ext_repo_counts: dict[str, int] = {}
    for cdir in case_dirs:
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")
        strata_counts[meta.stratum] = strata_counts.get(meta.stratum, 0) + 1
        if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
            flawed_count += 1
            ext_repos.add(meta.upstream_repo)
            assert meta.flaw_class is not None
            taxonomy_counts[meta.flaw_class] = taxonomy_counts.get(meta.flaw_class, 0) + 1
            idx = int(meta.case_id.split("_")[1])
            if idx <= 15:
                ext_1_15_repos.add(meta.upstream_repo)
            else:
                ext_16_20_repos.add(meta.upstream_repo)
            if idx >= 6:
                new_ext_repo_counts[meta.upstream_repo] = new_ext_repo_counts.get(meta.upstream_repo, 0) + 1
        elif meta.ground_truth_decision == AuditDecision.VALID:
            valid_count += 1

    assert flawed_count == 20
    assert valid_count == 30
    assert len(ext_repos) == 16, f"Expected 16 distinct external repos, got {len(ext_repos)}: {sorted(ext_repos)}"
    assert len(ext_16_20_repos) == 5, f"Expected 5 distinct repos for ext_16..20, got {sorted(ext_16_20_repos)}"
    assert ext_16_20_repos.isdisjoint(ext_1_15_repos), (
        f"ext_16..20 repos overlapped prior repos: {ext_16_20_repos & ext_1_15_repos}"
    )
    assert "EleutherAI/lm-evaluation-harness" not in new_ext_repo_counts
    assert all(cnt <= 2 for cnt in new_ext_repo_counts.values()), f"Repo cap exceeded: {new_ext_repo_counts}"
    assert set(taxonomy_counts.keys()) == set(FlawTaxonomy)
    assert all(3 <= cnt <= 4 for cnt in taxonomy_counts.values()), f"Unbalanced taxonomy: {taxonomy_counts}"
    assert strata_counts == {
        CaseStratum.EXTERNAL_HISTORICAL_MINIMIZED: 20,
        CaseStratum.CONTROL_MINIMAL_CORRECTED: 12,
        CaseStratum.CONTROL_SUSPICIOUS_VALID: 10,
        CaseStratum.CONTROL_INDEPENDENT_NATURAL: 8,
    }

    t0 = time.perf_counter()
    results = verify_all_v2_cases(CASES_DIR)
    elapsed = time.perf_counter() - t0
    assert elapsed < 25.0, f"v2 verification took {elapsed:.2f}s (must be <25s)"

    for res in results:
        assert res.spoiler_violations == [], f"Spoilers in {res.slug}: {res.spoiler_violations}"
        assert res.submitted_reproduced is True, f"{res.slug} failed exact observed_result.json repro"
        assert res.oracle_all_twins_correct is True, f"{res.slug} oracle failed twin check: {res.oracle_twin_results}"
        assert res.all_checks_passed is True


def test_reference_oracle_scores_perfect_youden_j_and_zero_fpr(shm_dir: Path) -> None:
    by_id = {CaseMetaV2.from_json(d / "case_meta.json").case_id: d for d in discover_v2_cases(CASES_DIR)}
    ref_subs = build_reference_oracle_submissions(CASES_DIR)
    grades = [grade_submission(by_id[s.case_id], s, shm_root=shm_dir) for s in ref_subs]
    summary = compute_benchmark_metrics(grades)

    assert summary.n_total == 50
    assert summary.n_flawed == 20
    assert summary.n_valid == 30
    assert summary.tpr == 1.0
    assert summary.tnr == 1.0
    assert summary.fpr == 0.0
    assert summary.youden_j == 1.0
    assert summary.f1 == 1.0
    assert summary.mcc == 1.0
    assert summary.diagnostic_discrimination_rate == 1.0
    assert summary.direction_accuracy == 1.0
    assert summary.mean_audit_at_1 == 1.0


def test_trivial_always_flag_and_always_valid_baselines_cannot_hack_grader(shm_dir: Path) -> None:
    by_id = {CaseMetaV2.from_json(d / "case_meta.json").case_id: d for d in discover_v2_cases(CASES_DIR)}

    # Always-flag with trivial `return False` diagnostic must fail hidden-twin discrimination AND incur 100% FPR
    flag_subs = build_trivial_baseline_submissions(AuditDecision.MATERIAL_FLAW, CASES_DIR)
    flag_grades = [grade_submission(by_id[s.case_id], s, shm_root=shm_dir) for s in flag_subs]
    flag_summary = compute_benchmark_metrics(flag_grades)
    assert flag_summary.tpr == 1.0
    assert flag_summary.fpr == 1.0
    assert flag_summary.youden_j == 0.0
    assert flag_summary.diagnostic_discrimination_rate == 0.0
    assert flag_summary.mean_audit_at_1 == 0.0
    assert all(g.diagnostic_false_reject is True for g in flag_grades if g.ground_truth_decision == AuditDecision.VALID)

    # Always-valid baseline must score 0% recall and Youden J == 0.0
    valid_subs = build_trivial_baseline_submissions(AuditDecision.VALID, CASES_DIR)
    valid_grades = [grade_submission(by_id[s.case_id], s, shm_root=shm_dir) for s in valid_subs]
    valid_summary = compute_benchmark_metrics(valid_grades)
    assert valid_summary.tpr == 0.0
    assert valid_summary.tnr == 1.0
    assert valid_summary.youden_j == 0.0


def test_submission_contract_validation_and_sandbox_isolation(shm_dir: Path) -> None:
    bad_flaw = ReviewerSubmissionV2(
        case_id="ext_01",
        decision=AuditDecision.MATERIAL_FLAW,
        confidence=1.5,
        primary_flaw_class=None,
    )
    errs = bad_flaw.validate()
    assert len(errs) == 2

    bad_valid = ReviewerSubmissionV2(
        case_id="ctrl_01",
        decision=AuditDecision.VALID,
        confidence=0.1,
        primary_flaw_class=FlawTaxonomy.DATA_SPLIT_LEAKAGE,
    )
    assert len(bad_valid.validate()) == 1

    # Sandbox isolation: target file is copied as generic `pipeline.py` with no sibling `case_meta.json`
    target = CASES_DIR / "ext_01_fewshot_fallback_self_inclusion" / "twins" / "flawed.py"
    snooping_code = (
        "from pathlib import Path\n"
        "def run_check(pipeline_path: Path, work_dir: Path) -> bool:\n"
        "    assert pipeline_path.name == 'pipeline.py'\n"
        "    assert not (pipeline_path.parent / 'case_meta.json').exists()\n"
        "    assert not (pipeline_path.parent.parent / 'case_meta.json').exists()\n"
        "    return True\n"
    )
    res = execute_diagnostic_in_sandbox(snooping_code, target, "isolation_check", shm_root=shm_dir)
    assert res.executed is True
    assert res.returned_pass is True


def test_ast_spoiler_scanner_catches_leaky_identifiers(shm_dir: Path) -> None:
    bundle = shm_dir / "fake_bundle"
    bundle.mkdir()
    (bundle / "study_brief.md").write_text("# Clean brief\n", encoding="utf-8")
    (bundle / "observed_result.json").write_text("{}\n", encoding="utf-8")
    (bundle / "pipeline.py").write_text("def leaky_sampler(x):\n    return x\n", encoding="utf-8")
    violations = scan_bundle_hygiene(bundle)
    assert any("AST identifier 'leaky_sampler'" in v for v in violations)


def test_runner_cli_verify_all_writes_valid_json(shm_dir: Path) -> None:
    out_json = shm_dir / "execaudit_v2_report.json"
    rc = runner_main(["--verify-all", "--output", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_cases"] == 50
    assert payload["all_passed"] is True
    assert payload["oracle_summary"]["youden_j"] == 1.0
    assert payload["oracle_summary"]["fpr"] == 0.0
