"""Fast deterministic offline tests for EXP-103 (Local 24B/32B LiveCodeBench n=72
Exact-Logprobs + Dual-Format Parity Bridge, $0.00 Free Rackmutt GPU).

Zero live API calls, zero GPU required; all temporary files placed in `/dev/shm`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp101_hard_coding_frontier as exp101
from scripts import exp103_lcb_local_parity as exp103


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def test_exp103_prompts_dual_format_and_batch_caps() -> None:
    """Verify S/M_inconclusive prompt hygiene, Format A vs Format B parity, and safe A100 batch caps."""
    items, _ = exp103._make_synthetic_lcb_pool(n_tasks=2)
    it = items[0]

    pr_b = exp101.build_hard_bare_repair_prompt(it.task, it.d_plus)
    pr_s = exp103.build_hard_status_only_prompt(it.task, it.d_plus)
    pr_m = exp103.build_hard_mitigation_inconclusive_prompt(it.task, it.d_plus)

    # S holds B system & Candidate draft heading fixed, adds factual status, zero bug presupposition
    assert pr_s.system == pr_b.system
    assert "Verifier status:" in pr_s.user
    assert "Candidate draft:\n```python" in pr_s.user
    s_low = (pr_s.system + "\n" + pr_s.user).lower()
    for forbidden in ("flawed", "diagnose", "rewrite from scratch", "bug", "broken"):
        assert forbidden not in s_low

    # M_inconclusive includes INCONCLUSIVE + Keep / Localized Edit / Rewrite
    assert "INCONCLUSIVE" in pr_m.user
    for action in ("KEEP", "LOCALIZED EDIT", "REWRITE"):
        assert action in pr_m.system
        assert action in pr_m.user

    # Dual-format parity prompts preserve counterbalanced ACCEPT_FIRST / REJECT_FIRST ordering
    pr_1tok_af = exp101.build_hard_2a_direct_prompt(
        it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST, structured_json=False
    )
    pr_json_af = exp103.build_hard_json_verdict_prompt_direct(
        it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST
    )
    pr_json_rf = exp103.build_hard_json_verdict_prompt_direct(
        it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.REJECT_FIRST
    )
    assert pr_1tok_af.arm_id == "neutral_direct_1tok"
    assert pr_json_af.arm_id == "neutral_direct_json"
    assert pr_json_af.user.index('{"verdict": "ACCEPT"}') < pr_json_af.user.index('{"verdict": "REJECT"}')
    assert pr_json_rf.user.index('{"verdict": "REJECT"}') < pr_json_rf.user.index('{"verdict": "ACCEPT"}')

    # Safe A100 80GB bf16 batch caps for 3072-token LCB context
    assert exp103.safe_lcb_batch_size("Qwen/Qwen2.5-32B-Instruct", 16) == 4
    assert exp103.safe_lcb_batch_size("mistralai/Mistral-Small-24B-Instruct-2501", 16) == 8


def test_mistral_tekken_v7_double_bos_guard_and_checkpoint_logprobs_roundtrip() -> None:
    """Verify Mistral Tekken V7 fallback, double-BOS guard, and exact step-0 logprobs JSONL resume."""

    class _DummyMistralTokenizer:
        chat_template = None
        bos_token = "<s>"

    items, _ = exp103._make_synthetic_lcb_pool(n_tasks=1)
    pr = exp101.build_hard_2a_direct_prompt(
        items[0].task,
        items[0].d_plus,
        baseline=exp097.BaselineCondition.NEUTRAL,
        verdict_order=exp097.VerdictOrder.ACCEPT_FIRST,
        structured_json=False,
    )
    rendered = exp101.render_exp101_chat_template(
        _DummyMistralTokenizer(), pr, "mistralai/Mistral-Small-24B-Instruct-2501"
    )
    assert rendered.startswith("<s>[SYSTEM_PROMPT]")
    assert "[/SYSTEM_PROMPT][INST]" in rendered
    assert rendered.endswith("[/INST]")
    # Double-BOS guard MUST return False when rendered text already starts with <s>!
    assert exp101._should_add_special_tokens(_DummyMistralTokenizer(), [rendered]) is False
    assert exp101._should_add_special_tokens(_DummyMistralTokenizer(), ["hello without bos"]) is True

    # Checkpoint store roundtrip preserving VerdictDiagnostics (exact step-0 logprobs)
    tmp = _shm_tmpdir("exp103_ckpt_")
    try:
        ckpt_file = tmp / "calls.jsonl"
        store1 = exp103.Exp103CheckpointStore(ckpt_file)
        diag = exp097.VerdictDiagnostics(
            log_p_accept=-0.25,
            log_p_reject=-1.50,
            margin=1.25,
            strict_1v1_margin=1.25,
            p_accept=0.775,
            p_reject=0.222,
            verdict_prob_mass=0.997,
            top1_in_verdict_set=True,
            top1_token_id=42,
            top1_log_p=-0.25,
        )
        gen = exp097.Exp097GenerationOutput(
            text="ACCEPT", prompt_tokens=310, gen_tokens=1, truncated=False, elapsed_seconds=0.05, verdict_diag=diag
        )
        ck = exp103.make_exp103_call_key(
            model_id="mistralai/Mistral-Small-24B-Instruct-2501",
            prompt=pr,
            max_new_tokens=8,
            collect_verdict_diag=True,
        )
        store1.put_many([(ck, gen)])

        store2 = exp103.Exp103CheckpointStore(ckpt_file)
        assert store2.loaded_hits == 1
        got = store2.get(ck)
        assert got is not None
        assert got.text == "ACCEPT"
        assert got.verdict_diag is not None
        assert math.isclose(got.verdict_diag.margin, 1.25, abs_tol=1e-9)
        assert math.isclose(got.verdict_diag.verdict_prob_mass, 0.997, abs_tol=1e-9)
        assert got.verdict_diag.top1_in_verdict_set is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_format_parity_gate_discriminates_artifact_vs_conservatism() -> None:
    """Verify H_103_FORMAT_PARITY cleanly separates complexity-driven, capability-conservative, and format-artifact regimes."""

    def _mock_model(
        mid: str,
        dj_1tok: tuple[float, float, float],
        dj_json: tuple[float, float, float],
        dj_diff: tuple[float, float, float],
        dp_1tok: float,
        dp_json: float,
    ) -> dict[str, object]:
        return {
            "model_id": mid,
            "max_unparseable_rate_1tok": 0.0,
            "max_unparseable_rate_json": 0.0,
            "min_verdict_prob_mass_1tok": 0.99,
            "module1_lcb_repair": {
                "e2e_contrasts_at_pi_nat": {
                    "M_inconclusive_minus_F": {"mean": 0.04, "ci95": [0.01, 0.07]},
                    "M_inconclusive_minus_best_of_3_baselines": {"mean": 0.01, "ci95": [-0.01, 0.03]},
                }
            },
            "module2_dual_format_parity": {
                "parity_pooled_3baselines": {
                    "mean_delta_youden_j_1tok": {"mean": dj_1tok[0], "ci95": [dj_1tok[1], dj_1tok[2]]},
                    "mean_delta_youden_j_json": {"mean": dj_json[0], "ci95": [dj_json[1], dj_json[2]]},
                    "mean_delta_youden_j_json_minus_1tok": {"mean": dj_diff[0], "ci95": [dj_diff[1], dj_diff[2]]},
                    "mean_d_plus_shift_1tok": dp_1tok,
                    "mean_d_plus_shift_json": dp_json,
                }
            },
        }

    # 1. Both conservative with tight format parity -> CAPABILITY_SPLIT_BOTH_CONSERVATIVE
    g_cons = exp103.evaluate_exp103_gates({
        "qwen": _mock_model("qwen", (-0.08, -0.12, -0.04), (-0.07, -0.11, -0.03), (0.01, -0.02, 0.04), -0.10, -0.09),
        "mistral": _mock_model("mistral", (-0.06, -0.10, -0.02), (-0.05, -0.09, -0.01), (0.01, -0.02, 0.04), -0.08, -0.07),
    })
    assert g_cons["H_103_FORMAT_PARITY"]["verdict"] == (
        exp103.H103FormatParityVerdict.CAPABILITY_SPLIT_BOTH_CONSERVATIVE.value
    )

    # 2. Both cleanly positive -> COMPLEXITY_DRIVEN_BOTH_POSITIVE
    g_pos = exp103.evaluate_exp103_gates({
        "qwen": _mock_model("qwen", (0.07, 0.02, 0.12), (0.08, 0.03, 0.13), (0.01, -0.02, 0.04), 0.02, 0.03),
        "mistral": _mock_model("mistral", (0.06, 0.01, 0.11), (0.07, 0.02, 0.12), (0.01, -0.02, 0.04), 0.01, 0.02),
    })
    assert g_pos["H_103_FORMAT_PARITY"]["verdict"] == (
        exp103.H103FormatParityVerdict.COMPLEXITY_DRIVEN_BOTH_POSITIVE.value
    )

    # 3. Large significant JSON-vs-1tok divergence -> FORMAT_ARTIFACT_JSON_DIVERGENCE
    g_art = exp103.evaluate_exp103_gates({
        "qwen": _mock_model("qwen", (-0.06, -0.10, -0.02), (0.06, 0.02, 0.10), (0.12, 0.07, 0.17), -0.08, 0.02),
        "mistral": _mock_model("mistral", (-0.05, -0.09, -0.01), (-0.04, -0.08, 0.00), (0.01, -0.02, 0.04), -0.07, -0.06),
    })
    assert g_art["H_103_FORMAT_PARITY"]["verdict"] == (
        exp103.H103FormatParityVerdict.FORMAT_ARTIFACT_JSON_DIVERGENCE.value
    )
    assert g_art["H_103_LCB_MITIGATION"]["verdict"] == exp103.H103MitigationVerdict.PASS_LOCAL_LCB_MITIGATION.value
    assert g_art["H_103_HYGIENE"]["passed"] is True


def test_exp103_synthetic_smoke_end_to_end_and_strict_json() -> None:
    """Full offline synthetic smoke verifying $0.00 spend, Module 1 + Module 2 dual-format parity, & strict JSON."""
    tmp = _shm_tmpdir("exp103_smoke_")
    try:
        out_json = tmp / "exp103_smoke.json"
        out_md = tmp / "exp103_smoke.md"
        payload = exp103.run_exp103(
            mode=exp103.RunMode.SYNTHETIC_SMOKE,
            max_tasks=4,
            sandbox_workers=4,
            bootstrap_iters=60,
            checkpoint_path=tmp / "smoke_ckpt.jsonl",
            output_path=out_json,
            report_path=out_md,
        )
        assert out_json.exists() and out_md.exists()
        reloaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert reloaded["paid_usd"] == 0.0
        assert reloaded["zero_anthropic_spend"] is True
        assert reloaded["zero_kaggle_spend"] is True
        assert reloaded["zero_api_spend"] is True
        assert reloaded["dry_run_estimate"]["calls_per_task_per_model"] == 39

        first_m = next(iter(reloaded["models"].values()))
        assert first_m["logprobs_available"] is True
        assert first_m["min_verdict_prob_mass_1tok"] >= 0.99

        m1 = first_m["module1_lcb_repair"]
        assert set(m1["arms"].keys()) == {"W", "B", "S", "F", "M_inconclusive"}
        assert "d_plus_status_minus_bare" in m1["contrasts_all_tasks"]
        assert "d_plus_M_inconclusive_minus_flagged" in m1["contrasts_step1_rejected_subset"]
        assert "M_inconclusive_minus_best_of_3_baselines" in m1["e2e_contrasts_at_pi_nat"]
        assert m1["confidence_gated_withhold_oof"] is not None
        assert "flagged_vs_withhold_at_pi_nat" in m1["rejected_subset_oracle_headroom"]

        m2 = first_m["module2_dual_format_parity"]
        assert set(m2["format_a_exact_1tok"].keys()) == {"skeptical", "neutral", "deferential"}
        assert set(m2["format_b_structured_json"].keys()) == {"skeptical", "neutral", "deferential"}
        assert "roc_operating_point" in m2["format_a_exact_1tok"]["neutral"]
        assert "mean_delta_youden_j_json_minus_1tok" in m2["parity_pooled_3baselines"]
        assert reloaded["gates"]["H_103_HYGIENE"]["passed"] is True
        assert "EXP-103 Report" in out_md.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
