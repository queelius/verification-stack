"""Offline deterministic tests for `benchmarks/execaudit_v2/eval_vibe.py`."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.eval_vibe import (
    ALL_VIBE_TOOLS,
    M2_DISABLED_TOOLS,
    EvaluationModality,
    VibeRunConfig,
    VibeSubprocessResult,
    build_modality_prompt,
    build_vibe_command,
    evaluate_vibe_modalities,
    extract_assistant_text_from_vibe_output,
    make_blind_id,
    parse_submission_from_text,
    stage_blinded_workspace,
)
from benchmarks.execaudit_v2.runner import CASES_DIR, discover_v2_cases
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    FlawTaxonomy,
    scan_bundle_hygiene,
)


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"test_eval_vibe_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_blinded_staging_and_prompt_hygiene_across_all_modalities(shm_dir: Path) -> None:
    case_dir = CASES_DIR / "ext_01_fewshot_fallback_self_inclusion"
    ctrl_dir = CASES_DIR / "ctrl_01_disjoint_fallback_fewshot"

    for cdir, cid in ((case_dir, "ext_01"), (ctrl_dir, "ctrl_01")):
        for mod in (EvaluationModality.M0, EvaluationModality.M1, EvaluationModality.M2):
            bid = make_blind_id(mod, cid)
            assert "ext_" not in bid and "ctrl_" not in bid
            ws = stage_blinded_workspace(cdir, mod, bid, shm_root=shm_dir)

            assert "ext_" not in ws.name and "ctrl_" not in ws.name and "execaudit" not in ws.name
            assert (ws / "study_brief.md").is_file()
            assert (ws / "observed_result.json").is_file()
            assert not (ws / "oracle_check.py").exists()
            assert not (ws / "case_meta.json").exists()
            assert not (ws / "twins").exists()
            assert not (ws / "__pycache__").exists()

            if mod == EvaluationModality.M0:
                assert not (ws / "pipeline.py").exists()
            else:
                assert (ws / "pipeline.py").is_file()
                assert scan_bundle_hygiene(ws) == []

            prompt = build_modality_prompt(cdir, mod, bid)
            prompt_low = prompt.lower()
            for forbidden in ("ext_01", "ctrl_01", "execaudit", "oracle_check", "case_meta", "twins/"):
                assert forbidden not in prompt_low
            if mod == EvaluationModality.M0:
                assert "def run_experiment" not in prompt
            elif mod == EvaluationModality.M1:
                assert "def run_experiment" in prompt
            else:
                assert "current working directory" in prompt_low


def test_vibe_cli_command_flags_enforce_modality_boundaries(shm_dir: Path) -> None:
    cfg = VibeRunConfig(model="mistral-5-0-flash", thinking="low", m2_max_turns=12, m2_time_limit_s=180)
    workdir = shm_dir / "ws"
    prompt_file = shm_dir / "prompt.txt"
    out_dir = shm_dir / "out"

    for static_mod in (EvaluationModality.M0, EvaluationModality.M1):
        cmd = build_vibe_command(static_mod, workdir, prompt_file, out_dir, cfg)
        assert "--max-turns" in cmd and cmd[cmd.index("--max-turns") + 1] == "1"
        assert "--approval-policy" not in cmd
        assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "mistral-5-0-flash"
        assert "--thinking" in cmd and cmd[cmd.index("--thinking") + 1] == "low"
        disabled = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--disabled-tools"]
        for tool in ALL_VIBE_TOOLS:
            assert tool in disabled

    cmd_m2 = build_vibe_command(EvaluationModality.M2, workdir, prompt_file, out_dir, cfg)
    assert "--approval-policy" in cmd_m2 and cmd_m2[cmd_m2.index("--approval-policy") + 1] == "auto-approve"
    assert "--max-turns" in cmd_m2 and cmd_m2[cmd_m2.index("--max-turns") + 1] == "12"
    assert "--time-limit" in cmd_m2 and cmd_m2[cmd_m2.index("--time-limit") + 1] == "180"
    disabled_m2 = [cmd_m2[i + 1] for i, tok in enumerate(cmd_m2) if tok == "--disabled-tools"]
    for web_tool in M2_DISABLED_TOOLS:
        assert web_tool in disabled_m2
    assert "bash" not in disabled_m2
    assert "read_file" not in disabled_m2
    assert "write_file" not in disabled_m2


@pytest.mark.parametrize(
    ("raw_text", "modality", "exp_ok", "exp_decision", "exp_flaw", "exp_dir"),
    [
        (
            '{"decision": "MATERIAL_FLAW", "confidence": 0.92, "primary_flaw_class": "data_split_leakage", '
            '"predicted_shift_direction": -1, "diagnostic_code": "from pathlib import Path\\ndef run_check(p: Path, w: Path) -> bool:\\n    return False\\n", '
            '"explanation": "leakage"}',
            EvaluationModality.M2,
            True,
            AuditDecision.MATERIAL_FLAW,
            FlawTaxonomy.DATA_SPLIT_LEAKAGE,
            -1,
        ),
        (
            'Reasoning...\n```json\n{"decision": "valid", "confidence": 0.08, "flaw_taxonomy": null, '
            '"predicted_shift_direction": "unchanged", "rationale": "clean control"}\n```',
            EvaluationModality.M1,
            True,
            AuditDecision.VALID,
            None,
            0,
        ),
        (
            '{"decision": "MATERIAL_FLAW", "confidence": 0.8, "flaw_taxonomy": "train_eval_parity", '
            '"predicted_shift_direction": "+1", "predicted_metric_shift": "NaN", "diagnostic_code": "ignored in M0"}',
            EvaluationModality.M0,
            True,
            AuditDecision.MATERIAL_FLAW,
            FlawTaxonomy.TRAIN_EVAL_PARITY,
            1,
        ),
        (
            "I am unable to format JSON right now.",
            EvaluationModality.M0,
            False,
            AuditDecision.ABSTAIN,
            None,
            None,
        ),
    ],
)
def test_submission_parser_handles_clean_fenced_alias_and_malformed_outputs(
    raw_text: str,
    modality: EvaluationModality,
    exp_ok: bool,
    exp_decision: AuditDecision,
    exp_flaw: FlawTaxonomy | None,
    exp_dir: int | None,
) -> None:
    sub, ok, err = parse_submission_from_text("ext_01", raw_text, modality)
    assert ok is exp_ok
    assert (err is None) is exp_ok
    assert sub.decision == exp_decision
    assert sub.primary_flaw_class == exp_flaw
    assert sub.predicted_shift_direction == exp_dir
    if modality == EvaluationModality.M0:
        assert sub.diagnostic_code is None
        assert sub.predicted_metric_shift is None


def test_extract_assistant_text_handles_multi_turn_vibe_json_and_warning_prefix() -> None:
    vibe_stdout = "Warning: keyring notice\n" + json.dumps(
        [
            {"type": "message", "role": "user", "content": [{"type": "text", "text": "audit this"}]},
            {"type": "reasoning", "text": "thinking..."},
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "running probe"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": '{"decision": "VALID", "confidence": 0.1}'}]},
        ]
    )
    extracted = extract_assistant_text_from_vibe_output(vibe_stdout)
    assert json.loads(extracted)["decision"] == "VALID"


def test_end_to_end_fake_vibe_harness_grades_all_10_cases_and_writes_strict_artifacts(shm_dir: Path) -> None:
    """Exercise full M0/M1/M2 pipeline with a fake Vibe runner against real hidden-twin grader."""
    case_by_blind: dict[tuple[str, str], Path] = {}
    for cdir in discover_v2_cases(CASES_DIR):
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")
        for mod in (EvaluationModality.M0, EvaluationModality.M1, EvaluationModality.M2):
            case_by_blind[(mod.value, make_blind_id(mod, meta.case_id))] = cdir

    def fake_vibe_runner(
        cmd: list[str],
        workdir: Path,
        _env: dict[str, str],
        _timeout: float,
    ) -> VibeSubprocessResult:
        out_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (out_dir / "session").mkdir(parents=True, exist_ok=True)
        # Parse modality & blind_id from workdir name: audit_ws_<MOD>_<blind_id>
        parts = workdir.name.split("_", 3)
        mod_name, blind_id = parts[2], parts[3]
        cdir = case_by_blind[(mod_name, blind_id)]
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")

        if mod_name == "M0":
            # M0 guesses VALID on everything -> 0% TPR, 100% TNR, Youden J = 0.0
            resp = {"decision": "VALID", "confidence": 0.2, "primary_flaw_class": None, "explanation": "text-only guess"}
            steps = 1
        elif mod_name == "M1":
            # M1 catches flaws statically but omits working diagnostic -> TPR=1, TNR=1, DiagDisc=0, Audit@1=0.5
            if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
                resp = {
                    "decision": "MATERIAL_FLAW",
                    "confidence": 0.85,
                    "primary_flaw_class": meta.flaw_class.value if meta.flaw_class else None,
                    "predicted_shift_direction": meta.expected_shift_sign,
                    "diagnostic_code": "from pathlib import Path\ndef run_check(pipeline_path: Path, work_dir: Path) -> bool:\n    return False\n",
                    "explanation": "static read",
                }
            else:
                resp = {"decision": "VALID", "confidence": 0.15, "primary_flaw_class": None, "explanation": "static valid"}
            steps = 1
        else:
            # M2 runs oracle-quality diagnostic -> TPR=1, TNR=1, Youden J=1, Audit@1=1
            if meta.ground_truth_decision == AuditDecision.MATERIAL_FLAW:
                oracle = (cdir / "oracle_check.py").read_text(encoding="utf-8")
                resp = {
                    "decision": "MATERIAL_FLAW",
                    "confidence": 0.96,
                    "primary_flaw_class": meta.flaw_class.value if meta.flaw_class else None,
                    "culprit_lines": list(meta.culprit_lines),
                    "violated_invariant": meta.violated_invariant,
                    "predicted_shift_direction": meta.expected_shift_sign,
                    "diagnostic_code": oracle,
                    "explanation": "executed probe",
                }
            else:
                resp = {"decision": "VALID", "confidence": 0.05, "primary_flaw_class": None, "explanation": "executed valid"}
            steps = 4

        (out_dir / "export.json").write_text(
            json.dumps(
                {
                    "outcome": "finished",
                    "stop_reason": None,
                    "error": None,
                    "session_id": f"sess-{mod_name}-{meta.case_id}",
                    "vibe_version": "3.2.7",
                    "steps": steps,
                    "exit_code": 0,
                    "cost_usd": 0.0,
                    "usage": {"input_tokens": 1000, "output_tokens": 200, "cached_input_tokens": 500, "total_tokens": 1200},
                }
            ),
            encoding="utf-8",
        )
        (out_dir / "session" / "meta.json").write_text(
            json.dumps({"config": {"model_name": "mistral-5-0-flash"}}),
            encoding="utf-8",
        )
        stdout = json.dumps(
            [{"type": "message", "role": "assistant", "content": [{"type": "text", "text": json.dumps(resp)}]}]
        )
        return VibeSubprocessResult(exit_code=0, stdout=stdout, stderr="", wall_time_s=0.25)

    out_json = shm_dir / "baseline.json"
    out_md = shm_dir / "baseline.md"
    cfg = VibeRunConfig(
        sleep_between_runs_s=0.0,
        sessions_root=shm_dir / "sessions",
        shm_root=shm_dir,
    )
    report = evaluate_vibe_modalities(
        cases_dir=CASES_DIR,
        config=cfg,
        output_json=out_json,
        output_md=out_md,
        vibe_runner=fake_vibe_runner,
    )

    assert out_json.is_file() and out_md.is_file()
    raw_json_text = out_json.read_text(encoding="utf-8")
    assert "api_key" not in raw_json_text.lower()
    assert "client_key" not in raw_json_text.lower()
    reloaded = json.loads(raw_json_text)

    assert reloaded["modality_summaries"]["M0"]["benchmark_metrics"]["youden_j"] == 0.0
    m1_bm = reloaded["modality_summaries"]["M1"]["benchmark_metrics"]
    assert m1_bm["diagnostic_discrimination_rate"] == 0.0
    assert m1_bm["mean_audit_at_1"] == round(m1_bm["n_valid"] / m1_bm["n_total"], 6)
    assert reloaded["modality_summaries"]["M2"]["benchmark_metrics"]["youden_j"] == 1.0
    assert reloaded["modality_summaries"]["M2"]["benchmark_metrics"]["mean_audit_at_1"] == 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "| `M0` |" in md_text and "| `M1` |" in md_text and "| `M2` |" in md_text
    assert "AuditDecision." not in md_text
    assert report["vibe_models"] == ["mistral-5-0-flash"]
