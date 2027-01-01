"""Automated integrity audit for research/experiments.jsonl, research/evidence.jsonl, and CLI tooling."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


log_exp = _load("log_experiment")
miner = _load("mine_research")


def test_ledger_paths_can_pin_decimal_parameter_values() -> None:
    obj = {"by_shift": {"2.0": [{"a/b": 0.832, "~1": 2}]}, "": 1}
    assert miner.resolve_json_path(obj, "/by_shift/2.0/0/a~1b") == 0.832
    assert miner.resolve_json_path(obj, "/by_shift/2.0/0/~01") == 2
    assert miner.resolve_json_path(obj, "/") == 1
    for path in ("~", "~2", "0/missing", "00", "-1", "1", "100", "0/a~1b/key"):
        with pytest.raises(KeyError):
            miner.resolve_json_path(obj, "/by_shift/2.0/" + path)


def test_repo_research_ledger_and_evidence_graph_pass_live_audit():
    """Enforces zero drift across experiments.jsonl, evidence.jsonl, Git SHAs, and raw JSON metrics."""
    rqs = miner.registered_rq_ids(REPO_ROOT / "research" / "QUESTIONS.md")
    des = miner.registered_dead_end_ids(REPO_ROOT / "research" / "BACKLOG.md")
    assert {"RQ-01", "RQ-02", "RQ-03", "H1", "H1a", "H1b", "H1c", "H2", "H3"} <= rqs
    assert {"DE-001", "DE-007", "DE-008", "DE-009"} <= des
    errors = miner.audit_research(repo_root=REPO_ROOT)
    assert errors == [], "Research audit failures:\n" + "\n".join(errors)


def test_mine_research_query_filters_and_active_only_withdrawal():
    claims = miner.load_jsonl(REPO_ROOT / "research" / "evidence.jsonl")
    all_h1 = miner.filter_claims(claims, rq="H1")
    active_h1 = miner.filter_claims(claims, rq="H1", active_only=True)
    assert any(c["claim_id"] == "CLM-002" for c in all_h1)
    assert all(c["claim_id"] != "CLM-002" for c in active_h1)  # withdrawn & superseded by CLM-004

    de8 = miner.filter_claims(claims, dead_end="DE-008", active_only=True)
    assert {"EXP-009", "EXP-010"} <= {c["exp_id"] for c in de8}

    latex = miner.render_claims_latex(de8)
    assert r"\begin{tabular}" in latex and r"\toprule" in latex and "EXP-010" in latex

    exps = miner.load_jsonl(REPO_ROOT / "research" / "experiments.jsonl")
    summary = miner.render_summary_markdown(exps, claims)
    assert "Hypothesis Evidence Matrix" in summary and "`H1`" in summary


def test_aborted_compute_counts_without_promoting_an_attempt() -> None:
    exps = [
        {"status": "planned", "hardware": "CPU", "compute_hours": 100.},
        {"status": "completed", "hardware": "CPU", "compute_hours": .75},
        {"status": "aborted", "hardware": "CPU", "compute_hours": .25},
        {"status": "aborted", "hardware": "GPU", "compute_hours": .5},
    ]
    summary = miner.render_summary_markdown(exps, [])
    assert "1 completed, 1 planned/preregistered, 2 aborted (4 total records)" in summary
    assert "0.50 GPU-hours + 1.00 CPU-hours (1.50 total logged compute-hours)" in summary


def test_audit_catches_metric_drift_and_missing_artifacts(tmp_path):
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps({"arms": [{"arm": "A1", "acc": 0.5}]}), encoding="utf-8")
    ledger = tmp_path / "experiments.jsonl"
    ledger.write_text(
        json.dumps({"exp_id": "EXP-900", "status": "completed", "verdict": "OK", "rq_ids": ["RQ-01"],
                    "artifacts": {"local_metrics": "m.json"}}) + "\n",
        encoding="utf-8",
    )
    evidence = tmp_path / "evidence.jsonl"
    evidence.write_text(
        json.dumps({
            "claim_id": "CLM-900", "exp_id": "EXP-900", "polarity": "supports", "rq_ids": ["RQ-01"],
            "claim": "drifted metric",
            "evidence": {"artifact": "m.json", "checks": [{"path": "arms[arm=A1].acc", "expected": 0.99}]},
        }) + "\n",
        encoding="utf-8",
    )
    q_md = tmp_path / "QUESTIONS.md"
    q_md.write_text("### `RQ-01` — test\n", encoding="utf-8")
    b_md = tmp_path / "BACKLOG.md"
    b_md.write_text("### `DE-001` — test\n", encoding="utf-8")

    errs = miner.audit_research(
        repo_root=tmp_path, ledger_path=ledger, evidence_path=evidence,
        questions_path=q_md, backlog_path=b_md, check_git=False,
    )
    assert len(errs) == 1 and "metric drift" in errs[0]


def test_log_experiment_rejects_unknown_schema_and_protects_completed_rows(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    ledger = tmp_path / "experiments.jsonl"
    assert log_exp.main(["--metrics", str(bad), "--exp-id", "EXP-901", "--ledger", str(ledger)]) == 2
    assert not ledger.exists()

    diag = tmp_path / "diag.json"
    diag.write_text(json.dumps({
        "exp_id": "EXP-901", "scope": "test diag", "hardware": "CPU", "compute_hours": 0.1,
        "arms": [{"arm": "A1"}], "decision": {"summary": "ok"},
    }), encoding="utf-8")
    rc = log_exp.main([
        "--metrics", str(diag), "--exp-id", "EXP-901", "--title", "Diag run",
        "--verdict", "OK", "--ledger", str(ledger),
    ])
    assert rc == 0
    rows = log_exp.load_ledger(ledger)
    assert len(rows) == 1 and rows[0]["schema_type"] == "diagnostic_summary" and rows[0]["artifacts"].get("git_sha")

    # Append-only guard: refusing to overwrite a completed row even with --allow-update
    rc2 = log_exp.main([
        "--metrics", str(diag), "--exp-id", "EXP-901", "--title", "Overwrite attempt",
        "--verdict", "OK", "--allow-update", "--ledger", str(ledger),
    ])
    assert rc2 == 1

    # Superseding with a new ID succeeds
    rc3 = log_exp.main([
        "--metrics", str(diag), "--exp-id", "EXP-902", "--title", "Superseding run",
        "--verdict", "OK", "--supersedes", "EXP-901", "--ledger", str(ledger),
    ])
    assert rc3 == 0
    rows = log_exp.load_ledger(ledger)
    assert len(rows) == 2 and rows[1]["supersedes"] == "EXP-901"

    # Promoting a 'planned' row with --allow-update is allowed
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"exp_id": "EXP-903", "status": "planned", "verdict": "PENDING", "arms": []}) + "\n")
    rc4 = log_exp.main([
        "--metrics", str(diag), "--exp-id", "EXP-903", "--title", "Promoted planned run",
        "--verdict", "OK", "--allow-update", "--ledger", str(ledger),
    ])
    assert rc4 == 0
    by_id = {r["exp_id"]: r for r in log_exp.load_ledger(ledger)}
    assert by_id["EXP-903"]["status"] == "completed"


def test_audit_accepts_historical_artifact_commit_sha256_after_file_updates():
    """Append-only historical claims pinned to a source file stay valid after later commits modify it."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ledger_hist_git_") as td:
        root = Path(td)
        env = {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "PATH": "/usr/bin:/bin",
        }
        subprocess.check_call(["git", "init", "-q"], cwd=root, env=env)
        art = root / "suite.py"
        art.write_text("CASES = 30\n", encoding="utf-8")
        sha_v1 = miner.file_sha256(art)
        subprocess.check_call(["git", "add", "suite.py"], cwd=root, env=env)
        subprocess.check_call(["git", "commit", "-q", "-m", "v1"], cwd=root, env=env)
        commit_v1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, env=env, text=True).strip()

        # Later commit modifies suite.py on disk
        art.write_text("CASES = 50\n", encoding="utf-8")
        subprocess.check_call(["git", "add", "suite.py"], cwd=root, env=env)
        subprocess.check_call(["git", "commit", "-q", "-m", "v2"], cwd=root, env=env)

        ledger = root / "experiments.jsonl"
        ledger.write_text(
            json.dumps({"exp_id": "EXP-910", "status": "completed", "verdict": "OK", "rq_ids": ["RQ-01"]}) + "\n",
            encoding="utf-8",
        )
        q_md = root / "QUESTIONS.md"
        q_md.write_text("### `RQ-01` — test\n", encoding="utf-8")
        b_md = root / "BACKLOG.md"
        b_md.write_text("### `DE-001` — test\n", encoding="utf-8")

        evidence = root / "evidence.jsonl"
        orig_line = json.dumps({
            "claim_id": "CLM-910",
            "exp_id": "EXP-910",
            "polarity": "methodological",
            "rq_ids": ["RQ-01"],
            "claim": "v1 corpus verified",
            "evidence": {
                "artifact": "suite.py",
                "git_commit": commit_v1,
                "artifact_commit": commit_v1,
                "artifact_sha256": sha_v1,
                "checks": [],
            },
        })
        evidence.write_text(orig_line + "\n", encoding="utf-8")

        # Audit passes via historical git blob verification
        errs = miner.audit_research(
            repo_root=root, ledger_path=ledger, evidence_path=evidence,
            questions_path=q_md, backlog_path=b_md, check_git=True,
        )
        assert errs == []

        # pin-evidence preserves the historical line byte-identically
        n_sha, n_head = miner.pin_evidence_provenance(repo_root=root, evidence_path=evidence)
        assert (n_sha, n_head) == (0, 0)
        assert evidence.read_text(encoding="utf-8") == orig_line + "\n"

        # A corrupted digest still fails audit
        bad_line = orig_line.replace(sha_v1, "0" * 64)
        evidence.write_text(bad_line + "\n", encoding="utf-8")
        bad_errs = miner.audit_research(
            repo_root=root, ledger_path=ledger, evidence_path=evidence,
            questions_path=q_md, backlog_path=b_md, check_git=True,
        )
        assert len(bad_errs) == 1 and "SHA-256 mismatch" in bad_errs[0]

