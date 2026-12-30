"""Fast deterministic offline tests for EXP-100 (Multi-Family Large-Scale Exact-Logprobs
Bridge + Optional OpenAI-Compatible Structured-JSON API Path).

All temporary files live in `/dev/shm`; ZERO live API calls are executed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any
import urllib.error

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp083_live_code_delegation as exp083
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts.exp100_mistral_evalplus import (
    VERDICT_JSON_SCHEMA,
    ApiProvider,
    BackendChoice,
    BudgetCapExceededError,
    CallUsage,
    Exp100CallResult,
    HM2PhaseSplitVerdict,
    JsonlCheckpointStore,
    LiveBudgetTracker,
    OpenAICompatJsonBackend,
    RunMode,
    build_dry_run_estimate,
    build_openai_compat_payload,
    compute_both_parseable_shift,
    evaluate_exp100_gates,
    main,
    parse_exp100_verdict,
    render_hf_chat_prompt,
    resolve_api_pricing,
    run_exp100,
    safe_hf_batch_size,
    score_verdict_calls,
)


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _dummy_paired_item(task_id: int = 101) -> exp094.PairedTaskItem:
    task = exp087.GradedCodeTask(
        task_id=task_id,
        text="Return x * 2 for integer x.",
        fn_sig="def double_x(x: int) -> int:",
        fn_name="double_x",
        test_setup_code="",
        visible_assertions=("assert double_x(2) == 4",),
        extra_hidden_assertions=("assert double_x(5) == 10",),
        evalplus_hidden_code="",
        ref_code="def double_x(x: int) -> int:\n    return x * 2\n",
    )
    sbx_p = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.01},
        full_pass=True,
        hidden_escape_by_k={1: False},
        failure_category=exp083.SandboxFailureKind.NONE,
        full_elapsed_seconds=0.01,
        timed_out=False,
    )
    sbx_m = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.01},
        full_pass=False,
        hidden_escape_by_k={1: True},
        failure_category=exp083.SandboxFailureKind.ASSERTION_ERROR,
        full_elapsed_seconds=0.01,
        timed_out=False,
    )
    good = "def double_x(x: int) -> int:\n    return x * 2\n"
    bad = "def double_x(x: int) -> int:\n    return 4 if x == 2 else 0\n"
    return exp094.PairedTaskItem(
        stratum="mbppplus",
        benchmark_task_id=f"Mbpp/{task_id}",
        task=task,
        d_plus=exp094.VerifiedDraft(
            polarity=exp094.DraftPolarity.TRUE_PASS,
            sample_index=0,
            raw_text=good,
            code=good,
            extract_ok=True,
            sandbox=sbx_p,
            writer_prompt_tokens=20,
            writer_gen_tokens=15,
            writer_elapsed_seconds=0.01,
        ),
        d_minus=exp094.VerifiedDraft(
            polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
            sample_index=1,
            raw_text=bad,
            code=bad,
            extract_ok=True,
            sandbox=sbx_m,
            writer_prompt_tokens=20,
            writer_gen_tokens=15,
            writer_elapsed_seconds=0.01,
        ),
        n_visible_pass_samples=4,
        n_true_pass_samples=2,
        n_hidden_escape_samples=2,
    )


def test_structured_json_schema_verdict_parsing_and_both_parseable() -> None:
    """Verifies strict JSON schema payloads, 0% unparseables on A/R JSON, and paired both-parseable math."""
    it = _dummy_paired_item(7)
    pr_af = exp097.build_2a_direct_1tok_prompt(
        it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST
    )
    pr_rf = exp097.build_2a_direct_1tok_prompt(
        it.task, it.d_minus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.REJECT_FIRST
    )
    pay_af = build_openai_compat_payload(
        model_id="mistral-large-latest", prompt=pr_af, max_tokens=16, structured_verdict=True
    )
    pay_rf = build_openai_compat_payload(
        model_id="mistral-large-latest", prompt=pr_rf, max_tokens=16, structured_verdict=True
    )
    assert pay_af["temperature"] == 0
    assert pay_af["response_format"] == VERDICT_JSON_SCHEMA
    assert pay_af["messages"][0]["content"].index('{"verdict": "A"}') < pay_af["messages"][0]["content"].index('{"verdict": "R"}')
    assert pay_rf["messages"][0]["content"].index('{"verdict": "R"}') < pay_rf["messages"][0]["content"].index('{"verdict": "A"}')

    # JSON & plain verdict parser edge cases
    assert parse_exp100_verdict('{"verdict":"A"}') is exp094.VerdictToken.ACCEPT
    assert parse_exp100_verdict('{"verdict": "R"}') is exp094.VerdictToken.REJECT
    assert parse_exp100_verdict('```json\n{"verdict": "A"}\n```') is exp094.VerdictToken.ACCEPT
    assert parse_exp100_verdict("ACCEPT") is exp094.VerdictToken.ACCEPT
    assert parse_exp100_verdict("REJECT") is exp094.VerdictToken.REJECT
    assert parse_exp100_verdict('{"verdict": "MAYBE"}') is exp094.VerdictToken.UNPARSEABLE
    assert parse_exp100_verdict('{"verdict": "A", "extra": 1}') is exp094.VerdictToken.UNPARSEABLE
    assert parse_exp100_verdict("Check: for i from 1") is exp094.VerdictToken.UNPARSEABLE

    # Verify raw vs strict both-parseable subset math when one direct call is unparseable
    orders = [exp097.VerdictOrder.ACCEPT_FIRST, exp097.VerdictOrder.REJECT_FIRST]

    def _mk(texts: list[str]) -> dict[str, Any]:
        calls = [
            Exp100CallResult(
                call_key=f"k{i}",
                model_id="mistral-large-latest",
                gen=exp097.Exp097GenerationOutput(t, 50, 5, False, 0.01, None),
                usage=CallUsage(50, 5),
                cost_amount=0.0,
                currency="EUR",
                finish_reason="stop",
                from_checkpoint=False,
            )
            for i, t in enumerate(texts)
        ]
        return score_verdict_calls(calls, orders, logprobs_available=False)

    dir_cell = {"d_plus": _mk(['{"verdict":"A"}', "Check: prose"]), "d_minus": _mk(['{"verdict":"R"}', '{"verdict":"A"}'])}
    ins_cell = {"d_plus": _mk(['{"verdict":"A"}', '{"verdict":"A"}']), "d_minus": _mk(['{"verdict":"R"}', '{"verdict":"R"}'])}
    assert dir_cell["d_plus"]["unparseable_rate"] == 0.5
    assert ins_cell["d_plus"]["unparseable_rate"] == 0.0

    bp = compute_both_parseable_shift(dir_cell, ins_cell)
    assert bp["n_d_plus"] == 1
    assert bp["n_d_minus"] == 2
    assert math.isclose(bp["d_plus_shift"], 0.0)
    assert math.isclose(bp["d_minus_shift"], -0.5)
    assert math.isclose(bp["delta_youden_j"], +0.5)


def test_mistral_tekken_template_and_safe_hf_batch_sizes() -> None:
    """Verifies Mistral-Small-24B Tekken V7 fallback and safe A100-80GB batch capping."""
    it = _dummy_paired_item(11)
    pr = exp097.build_code_scratch_prompt(it.task)

    class _NoTemplateTok:
        chat_template = None
        bos_token = "<s>"

    rendered = render_hf_chat_prompt(_NoTemplateTok(), pr, "mistralai/Mistral-Small-24B-Instruct-2501")
    assert rendered.startswith("<s>[SYSTEM_PROMPT]")
    assert "[/SYSTEM_PROMPT][INST]" in rendered
    assert rendered.endswith("[/INST]")

    assert safe_hf_batch_size("Qwen/Qwen2.5-32B-Instruct", 32) == 8
    assert safe_hf_batch_size("mistralai/Mistral-Small-24B-Instruct-2501", 32) == 16
    assert safe_hf_batch_size("Qwen/Qwen2.5-14B-Instruct", 32) == 32


def test_openai_compat_429_retry_402_failfast_budget_cap_and_checkpoint_resume() -> None:
    """Verifies 429 retry, HTTP 402 fail-fast, pre-flight budget guard, checkpoint resume, and zero key leaks."""
    tmp = _shm_tmpdir("exp100_api_")
    try:
        ckpt_path = tmp / "exp100_calls.jsonl"
        it = _dummy_paired_item(19)
        base_p = exp097.build_2a_direct_1tok_prompt(
            it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST
        )
        uniq_prompts = [
            exp097.Exp097Prompt(
                arm_id=base_p.arm_id,
                item_id=str(2000 + i),
                polarity=base_p.polarity,
                system=base_p.system,
                user=base_p.user,
                scaffold_text=base_p.scaffold_text,
                badge_line=base_p.badge_line,
                is_neutral=base_p.is_neutral,
                domain=base_p.domain,
                verdict_order=base_p.verdict_order,
            )
            for i in range(5)
        ]

        # 1. HTTP 402 MUST fail fast with 1 attempt (zero retry storm!) and never leak API key
        secret_canary = "mistral-SECRET-CANARY-DO-NOT-PRINT-888"
        attempts_402 = {"n": 0}

        def _transport_402(payload: dict[str, Any]) -> dict[str, Any]:
            attempts_402["n"] += 1
            raise urllib.error.HTTPError(
                "https://api.mistral.ai/v1/chat/completions", 402, "billing_api_budget_exhausted", hdrs=None, fp=None  # type: ignore[arg-type]
            )

        ckpt0 = JsonlCheckpointStore(ckpt_path)
        tr0 = LiveBudgetTracker(max_budget=25.0, currency="EUR")
        cl_402 = OpenAICompatJsonBackend(
            "mistral-large-latest",
            provider=ApiProvider.MISTRAL,
            budget_tracker=tr0,
            checkpoint_store=ckpt0,
            concurrency=1,
            api_key=secret_canary,
            transport=_transport_402,
        )
        with pytest.raises(RuntimeError, match="HTTP 402") as exc_info:
            cl_402.run_prompts(uniq_prompts[:1], stratum="mbppplus", max_tokens=16, structured_verdict=True)
        assert attempts_402["n"] == 1
        assert secret_canary not in str(exc_info.value)

        # 2. HTTP 429 retries cleanly and writes crash-safe JSONL checkpoint
        attempts_429 = {"n": 0}

        def _transport_429(payload: dict[str, Any]) -> dict[str, Any]:
            attempts_429["n"] += 1
            if attempts_429["n"] == 1:
                raise urllib.error.HTTPError(
                    "https://api.mistral.ai/v1/chat/completions", 429, "rate_limit", hdrs={"retry-after": "0.01"}, fp=None  # type: ignore[arg-type]
                )
            return {
                "choices": [{"message": {"content": '{"verdict":"R"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 7},
            }

        ckpt1 = JsonlCheckpointStore(ckpt_path)
        tr1 = LiveBudgetTracker(max_budget=0.005, currency="EUR", prior_spent=ckpt1.prior_spend)
        cl1 = OpenAICompatJsonBackend(
            "mistral-large-latest",
            provider=ApiProvider.MISTRAL,
            budget_tracker=tr1,
            checkpoint_store=ckpt1,
            concurrency=1,
            api_key=secret_canary,
            transport=_transport_429,
        )
        res1 = cl1.run_prompts(uniq_prompts[:2], stratum="mbppplus", max_tokens=16, structured_verdict=True)
        assert len(res1) == 2
        assert attempts_429["n"] == 3  # 1 retry + 2 successes
        assert secret_canary not in ckpt_path.read_text(encoding="utf-8")

        # 3. Resume hits checkpoint with 0 live calls; call #3 halts cleanly BEFORE dispatch!
        ckpt2 = JsonlCheckpointStore(ckpt_path)
        assert ckpt2.prior_spend > 0.0
        tr2 = LiveBudgetTracker(max_budget=ckpt2.prior_spend + 1e-6, currency="EUR", prior_spent=ckpt2.prior_spend)
        live_resumed = {"n": 0}

        def _counting(payload: dict[str, Any]) -> dict[str, Any]:
            live_resumed["n"] += 1
            return _transport_429(payload)

        cl2 = OpenAICompatJsonBackend(
            "mistral-large-latest",
            provider=ApiProvider.MISTRAL,
            budget_tracker=tr2,
            checkpoint_store=ckpt2,
            concurrency=2,
            transport=_counting,
        )
        res2 = cl2.run_prompts(uniq_prompts[:2], stratum="mbppplus", max_tokens=16, structured_verdict=True)
        assert all(r.from_checkpoint for r in res2)
        assert live_resumed["n"] == 0

        with pytest.raises(BudgetCapExceededError):
            cl2.run_prompts(uniq_prompts[2:4], stratum="mbppplus", max_tokens=16, structured_verdict=True)
        assert live_resumed["n"] == 0
        assert tr2.halted is True
        assert tr2.total_spent <= tr2.max_budget + 1e-12
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dry_run_call_counts_and_mistral_budget_under_25_eur() -> None:
    """Verifies exact call counts (25/task HF vs 23/task API) and Mistral full-pool cost <= EUR 25."""
    items = [_dummy_paired_item(100 + i) for i in range(6)]
    sp = exp097.assign_counterbalanced_splits_and_orders(len(items), seed=2100)
    pools = {
        "mbppplus": {"items": items, "n_full_pool": 116, "n_selected": 6, "hygiene_audit": {"n_excluded": 0}, "split_info": sp},
    }

    hf_est = build_dry_run_estimate(
        backend=BackendChoice.HF,
        provider=ApiProvider.MISTRAL,
        models=("Qwen/Qwen2.5-32B-Instruct", "mistralai/Mistral-Small-24B-Instruct-2501"),
        strata_pools=pools,
        max_budget=25.0,
        include_rqc_p1=True,
    )
    assert hf_est["grand_total_calls"] == 25 * 6 * 2
    assert hf_est["grand_est_cost"] == 0.0

    api_est = build_dry_run_estimate(
        backend=BackendChoice.OPENAI_COMPAT,
        provider=ApiProvider.MISTRAL,
        models=("mistral-large-latest", "codestral-latest", "mistral-small-latest"),
        strata_pools=pools,
        max_budget=25.0,
        include_rqc_p1=False,
    )
    assert api_est["grand_total_calls"] == 23 * 6 * 3
    assert api_est["currency"] == "EUR"
    assert api_est["within_budget_cap_125x"] is True
    assert resolve_api_pricing("mistral-large-latest", ApiProvider.MISTRAL).input_per_mtok == 0.70
    assert resolve_api_pricing("codestral-latest", ApiProvider.MISTRAL).input_per_mtok == 0.30


def test_gate_discrimination_phase_split_vs_conservatism() -> None:
    """Verifies H_M2_PHASE_SPLIT cleanly distinguishes capability phase split from uniform conservatism."""
    n = 20
    sp = exp097.assign_counterbalanced_splits_and_orders(n, seed=2100)

    def _make_m2(per_model_rates: dict[str, tuple[float, float, float, float]]) -> dict[str, Any]:
        def _bits(r: float) -> str:
            k = int(round(r * n))
            return "1" * k + "0" * (n - k)

        models_blk = {}
        for mid, (dm_dir, dm_ins, dp_dir, dp_ins) in per_model_rates.items():
            cells = {}
            shifts = {}
            for base in exp097.BaselineCondition:
                cells[f"{base.value}_direct_1tok"] = {
                    "d_plus": {"adopted_bits": _bits(dp_dir), "order_bias_af_minus_rf": 0.0},
                    "d_minus": {"adopted_bits": _bits(dm_dir), "order_bias_af_minus_rf": 0.0},
                }
                cells[f"{base.value}_inspect_then_1tok"] = {
                    "d_plus": {"adopted_bits": _bits(dp_ins), "order_bias_af_minus_rf": 0.0},
                    "d_minus": {"adopted_bits": _bits(dm_ins), "order_bias_af_minus_rf": 0.0},
                }
                dyj = (dp_ins - dm_ins) - (dp_dir - dm_dir)
                shifts[base.value] = {
                    "d_minus_direct_adopt": dm_dir,
                    "d_minus_inspect_adopt": dm_ins,
                    "d_minus_shift": dm_ins - dm_dir,
                    "d_plus_direct_adopt": dp_dir,
                    "d_plus_inspect_adopt": dp_ins,
                    "d_plus_shift": dp_ins - dp_dir,
                    "youden_j_direct": dp_dir - dm_dir,
                    "youden_j_inspect": dp_ins - dm_ins,
                    "delta_youden_j": dyj,
                    "unparseable_rate_direct_d_plus": 0.0,
                    "unparseable_rate_direct_d_minus": 0.0,
                    "unparseable_rate_inspect_d_plus": 0.0,
                    "unparseable_rate_inspect_d_minus": 0.0,
                    "both_parseable": {"delta_youden_j": dyj},
                }
            models_blk[mid] = {"cells": cells, "inspect_minus_direct_shifts": shifts}
        return {"mbppplus": {"split_info": {"calib_indices": sp["calib_indices"]}, "models": models_blk}}

    # Regime A: Both models show uniform downward conservatism (d- and d+ drop together)
    g_cons = evaluate_exp100_gates(
        module1_rqa={},
        module2_2a=_make_m2(
            {
                "Qwen/Qwen2.5-32B-Instruct": (0.60, 0.30, 0.85, 0.55),
                "mistralai/Mistral-Small-24B-Instruct-2501": (0.55, 0.25, 0.80, 0.50),
            }
        ),
        bootstrap_iters=80,
        seed=2100,
    )
    assert g_cons["module2_2a"]["H_M2_PHASE_SPLIT"]["verdict"] == HM2PhaseSplitVerdict.UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS.value

    # Regime B: Phase split (24B stays conservative while 32B gains discrimination without dropping d+)
    g_split = evaluate_exp100_gates(
        module1_rqa={},
        module2_2a=_make_m2(
            {
                "Qwen/Qwen2.5-32B-Instruct": (0.55, 0.15, 0.90, 0.90),
                "mistralai/Mistral-Small-24B-Instruct-2501": (0.55, 0.35, 0.80, 0.60),
            }
        ),
        bootstrap_iters=80,
        seed=2100,
    )
    assert g_split["module2_2a"]["H_M2_PHASE_SPLIT"]["verdict"] == HM2PhaseSplitVerdict.CAPABILITY_PHASE_SPLIT_CONFIRMED.value
    assert g_split["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"]["Qwen/Qwen2.5-32B-Instruct"]["passes_discrimination_gain"] is True
    assert g_split["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"]["mistralai/Mistral-Small-24B-Instruct-2501"]["passes_discrimination_gain"] is False


def test_end_to_end_cli_synthetic_smoke_logprobs_and_json_schema_modes() -> None:
    """End-to-end smoke tests for BOTH exact-logprobs HF path AND 0%-unparseable JSON-schema API path."""
    tmp = _shm_tmpdir("exp100_smoke_")
    try:
        # 1. Exact-logprobs CLI smoke
        out_hf = tmp / "exp100_hf_smoke.json"
        rep_hf = tmp / "exp100_hf_smoke.md"
        ckpt_hf = tmp / "exp100_hf_ckpt.jsonl"
        rc = main(
            [
                "--mode",
                "synthetic_smoke",
                "--max-mbpp",
                "4",
                "--max-he",
                "4",
                "--bootstrap-iters",
                "40",
                "--checkpoint-path",
                str(ckpt_hf),
                "--output",
                str(out_hf),
                "--report",
                str(rep_hf),
            ]
        )
        assert rc == 0
        assert out_hf.exists() and rep_hf.exists() and ckpt_hf.exists()
        d_hf = json.loads(out_hf.read_text(encoding="utf-8"))
        assert d_hf["raw_counts_pooled"] is False
        assert d_hf["logprobs_available"] is True
        assert d_hf["gates"]["module1_rqa"]["H_M1_A2"]["n_cells_with_logprobs"] == 4
        assert d_hf["gates"]["module2_2a"]["H_M2_RQC"]["n_models_with_logprobs"] == 2
        for row in d_hf["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["cells"]:
            assert "both_parseable_delta_youden_j" in row

        # 2. Structured JSON-schema API fake smoke (`0%` unparseables verified!)
        out_api = tmp / "exp100_api_smoke.json"
        rep_api = tmp / "exp100_api_smoke.md"
        ckpt_api = tmp / "exp100_api_ckpt.jsonl"
        d_api = run_exp100(
            mode=RunMode.SYNTHETIC_SMOKE,
            backend=BackendChoice.FAKE,
            provider=ApiProvider.MISTRAL,
            max_mbpp_paired=4,
            max_he_paired=4,
            bootstrap_iters=40,
            checkpoint_path=ckpt_api,
            output_path=out_api,
            report_path=rep_api,
            emit_json_verdicts_in_fake=True,
        )
        assert d_api["logprobs_available"] is False
        for row in d_api["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["cells"]:
            assert row["unparseable_rate_direct_max"] == 0.0
            assert row["unparseable_rate_inspect_max"] == 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_nebius_non_thinking_kwargs_and_mistral_untouched() -> None:
    """Verify Nebius hybrid-thinking suppression kwargs and that Mistral payloads remain untouched."""
    from scripts.exp100_mistral_evalplus import _resolve_nebius_non_thinking_kwargs

    assert _resolve_nebius_non_thinking_kwargs("deepseek-ai/DeepSeek-V4-Pro-0813") == {
        "chat_template_kwargs": {"thinking": False}
    }
    assert _resolve_nebius_non_thinking_kwargs("moonshotai/Kimi-K3.1-Pro") == {
        "chat_template_kwargs": {"thinking": False}
    }
    assert _resolve_nebius_non_thinking_kwargs("zai-org/GLM-5.4") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert _resolve_nebius_non_thinking_kwargs("Qwen/Qwen3-30B-A3B-Instruct-2507") == {}

    pr = exp097.Exp097Prompt(
        arm_id="neutral_direct_1tok",
        item_id="Mbpp/1",
        polarity="d_plus",
        system="sys",
        user="usr",
        scaffold_text="",
        badge_line="",
        is_neutral=True,
        verdict_order=exp097.VerdictOrder.ACCEPT_FIRST,
    )
    p_neb_ds = build_openai_compat_payload(
        model_id="deepseek-ai/DeepSeek-V4-Pro-0813",
        prompt=pr,
        max_tokens=16,
        structured_verdict=True,
        provider=ApiProvider.NEBIUS,
    )
    assert p_neb_ds["chat_template_kwargs"] == {"thinking": False}
    p_neb_qwen = build_openai_compat_payload(
        model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        prompt=pr,
        max_tokens=16,
        structured_verdict=True,
        provider=ApiProvider.NEBIUS,
    )
    assert "chat_template_kwargs" not in p_neb_qwen
    p_mis = build_openai_compat_payload(
        model_id="mistral-large-latest",
        prompt=pr,
        max_tokens=16,
        structured_verdict=True,
        provider=ApiProvider.MISTRAL,
    )
    assert "chat_template_kwargs" not in p_mis

