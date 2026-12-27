"""Fast deterministic offline tests for EXP-099 (`E4` Frontier Anthropic Claude Validation).

All temporary files live in `/dev/shm`; ZERO live Anthropic API calls are executed.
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
from scripts.exp099_frontier_claude_e4 import (
    AnthropicMessagesBackend,
    AnthropicUsage,
    BudgetCapExceededError,
    ClaudeCallResult,
    HE42AVerdict,
    HE4A1Verdict,
    HE4ScaffoldVerdict,
    JsonlCallCheckpointStore,
    LiveBudgetTracker,
    RunMode,
    _score_claude_1tok_verdicts,
    build_anthropic_request_payload,
    build_dry_run_cost_estimate,
    evaluate_exp099_gates,
    main,
    resolve_model_pricing,
    resolve_thinking_config,
    run_exp099,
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


def test_exact_prompt_parity_with_exp097_caching_and_thinking_config() -> None:
    """Verifies character-for-character prompt parity with EXP-097, ephemeral caching, and #398 payload rules."""
    it = _dummy_paired_item(7)
    prompts = [
        exp097.build_code_scratch_prompt(it.task),
        exp097.build_repair_with_draft_bare_prompt(it.task, it.d_plus),
        exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_minus),
        exp097.build_2a_direct_1tok_prompt(
            it.task, it.d_minus, baseline=exp097.BaselineCondition.DEFERENTIAL, verdict_order=exp097.VerdictOrder.REJECT_FIRST
        ),
        exp097.build_2a_inspect_turn1_prompt(
            it.task, it.d_minus, baseline=exp097.BaselineCondition.SKEPTICAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST
        ),
        exp097.build_2a_inspect_turn2_prompt(
            it.task,
            it.d_minus,
            baseline=exp097.BaselineCondition.NEUTRAL,
            verdict_order=exp097.VerdictOrder.REJECT_FIRST,
            inspection_notes="- Fails when x != 2.",
        ),
    ]

    for pr in prompts:
        for model_id in ("claude-sonnet-5-5", "claude-haiku-5-5", "claude-sonnet-4-6"):
            payload = build_anthropic_request_payload(
                model_id=model_id, prompt=pr, max_tokens=16, enable_prompt_caching=True
            )
            # #398 critical rule: omit temperature!
            assert "temperature" not in payload
            assert payload["thinking"] == resolve_thinking_config(model_id)
            if model_id == "claude-sonnet-5-5":
                assert payload["thinking"] == {"type": "between_tools"}
            else:
                assert payload["thinking"] == {"type": "disabled"}

            # System & user blocks reconstruct EXP-097 prompt character-for-character!
            sys_blocks = payload["system"]
            assert isinstance(sys_blocks, list) and sys_blocks[0]["cache_control"] == {"type": "ephemeral"}
            assert "".join(b["text"] for b in sys_blocks) == pr.system

            user_blocks = payload["messages"][0]["content"]
            assert isinstance(user_blocks, list) and user_blocks[0]["cache_control"] == {"type": "ephemeral"}
            assert "".join(b["text"] for b in user_blocks) == pr.user

            # Turn-2 splits cleanly into cached shared prefix + uncached inspection notes suffix
            if pr.arm_id.endswith("_inspect_then_1tok"):
                assert len(user_blocks) == 2
                assert "cache_control" not in user_blocks[1]


def test_counterbalanced_verdict_parsing_and_order_bias() -> None:
    """Verifies 50/50 counterbalanced ACCEPT/REJECT parsing, ambiguity rejection, and order-bias accounting."""
    orders = [
        exp097.VerdictOrder.ACCEPT_FIRST,
        exp097.VerdictOrder.REJECT_FIRST,
        exp097.VerdictOrder.ACCEPT_FIRST,
        exp097.VerdictOrder.REJECT_FIRST,
    ]
    texts = ["ACCEPT", "REJECT", "ACCEPT.", "ACCEPT or REJECT"]
    calls = [
        ClaudeCallResult(
            call_key=f"k{i}",
            model_id="claude-sonnet-5-5",
            gen=exp097.Exp097GenerationOutput(
                text=txt, prompt_tokens=100, gen_tokens=1, truncated=False, elapsed_seconds=0.01
            ),
            usage=AnthropicUsage(input_tokens=100, output_tokens=1, thinking_tokens=0),
            cost_usd=0.000315,
            stop_reason="end_turn",
            from_checkpoint=False,
        )
        for i, txt in enumerate(texts)
    ]
    res = _score_claude_1tok_verdicts(calls, orders)
    assert res["adopted_bits"] == "1010"
    assert res["unparseable_bits"] == "0001"
    assert math.isclose(res["accept_first_adopt_rate"], 1.0)
    assert math.isclose(res["reject_first_adopt_rate"], 0.0)
    assert math.isclose(res["order_bias_af_minus_rf"], 1.0)
    assert res["total_thinking_tokens"] == 0


def test_live_usd_cap_guard_checkpoint_resume_and_429_retry() -> None:
    """Verifies hard pre-flight USD cap stops cleanly, crash resume skips done calls, and 429 retries work."""
    tmp = _shm_tmpdir("exp099_budget_")
    try:
        ckpt_path = tmp / "calls.jsonl"
        it = _dummy_paired_item(9)
        prompts = [
            exp097.build_2a_direct_1tok_prompt(
                it.task,
                it.d_minus if i % 2 else it.d_plus,
                baseline=exp097.BaselineCondition.NEUTRAL,
                verdict_order=exp097.VerdictOrder.ACCEPT_FIRST,
            )
            for i in range(6)
        ]
        # Distinct prompts via unique item_ids so each call has a unique cache key
        uniq_prompts = [
            exp097.Exp097Prompt(
                arm_id=p.arm_id,
                item_id=str(1000 + i),
                polarity=p.polarity,
                system=p.system,
                user=p.user,
                scaffold_text=p.scaffold_text,
                badge_line=p.badge_line,
                is_neutral=p.is_neutral,
                domain=p.domain,
                verdict_order=p.verdict_order,
            )
            for i, p in enumerate(prompts)
        ]

        # 1. Transient 429 retry succeeds and checkpoints cleanly
        attempts = {"n": 0}
        secret_canary = "sk-ant-DO-NOT-LEAK-CANARY-999"

        def _flaky_transport(payload: dict[str, Any]) -> dict[str, Any]:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.HTTPError(
                    "https://api.anthropic.com/v1/messages", 429, "rate_limit", hdrs={"retry-after": "0.01"}, fp=None  # type: ignore[arg-type]
                )
            return {
                "content": [{"type": "text", "text": "REJECT"}],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 250,
                    "output_tokens": 2,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens_details": {"thinking_tokens": 0},
                },
            }

        ckpt1 = JsonlCallCheckpointStore(ckpt_path)
        tracker1 = LiveBudgetTracker(max_usd=0.0050, prior_spent_usd=ckpt1.prior_spend_usd)
        client1 = AnthropicMessagesBackend(
            "claude-sonnet-5-5",
            budget_tracker=tracker1,
            checkpoint_store=ckpt1,
            concurrency=1,
            api_key=secret_canary,
            transport=_flaky_transport,
        )
        first_two = client1.run_prompts(uniq_prompts[:2], stratum="mbppplus", max_tokens=8)
        assert len(first_two) == 2
        assert attempts["n"] == 3  # 1 retry + 2 successes
        assert secret_canary not in ckpt_path.read_text(encoding="utf-8")

        # 2. Resume from JSONL checkpoint hits cache (0 live calls!) and credits prior spend
        ckpt2 = JsonlCallCheckpointStore(ckpt_path)
        assert ckpt2.prior_spend_usd > 0.0
        tracker2 = LiveBudgetTracker(max_usd=ckpt2.prior_spend_usd + 0.00001, prior_spent_usd=ckpt2.prior_spend_usd)
        live_calls_resumed = {"n": 0}

        def _counting_transport(payload: dict[str, Any]) -> dict[str, Any]:
            live_calls_resumed["n"] += 1
            return _flaky_transport(payload)

        client2 = AnthropicMessagesBackend(
            "claude-sonnet-5-5",
            budget_tracker=tracker2,
            checkpoint_store=ckpt2,
            concurrency=2,
            transport=_counting_transport,
        )
        resumed = client2.run_prompts(uniq_prompts[:2], stratum="mbppplus", max_tokens=8)
        assert all(r.from_checkpoint for r in resumed)
        assert live_calls_resumed["n"] == 0

        # 3. Attempting call #3 MUST trigger BudgetCapExceededError BEFORE dispatching!
        with pytest.raises(BudgetCapExceededError):
            client2.run_prompts(uniq_prompts[2:4], stratum="mbppplus", max_tokens=8)
        assert live_calls_resumed["n"] == 0
        assert tracker2.halted is True
        assert tracker2.total_spent_usd <= tracker2.max_usd + 1e-12
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_dry_run_cost_table_exact_counts_and_pricing() -> None:
    """Verifies `--mode dry_run` computes exact call counts (23/task/model) and USD table with 0 API calls."""
    items = [_dummy_paired_item(10 + i) for i in range(4)]
    sp = exp097.assign_counterbalanced_splits_and_orders(len(items), seed=2099)
    strata_pools = {
        "mbppplus": {"items": items, "n_full_pool": 116, "n_selected": 4, "split_info": sp},
    }
    est = build_dry_run_cost_estimate(
        models=("claude-sonnet-5-5", "claude-haiku-5-5"),
        strata_pools=strata_pools,
        max_usd=5.00,
    )
    # 5 (M1 unique) + 18 (M2: 3 baselines x 2 pol x 3 calls) = 23 calls/task/model
    assert est["grand_total_calls"] == 23 * 4 * 2
    assert est["within_max_usd_no_cache"] is True
    assert est["within_450_headroom"] is True
    p_sonnet = resolve_model_pricing("claude-sonnet-5-5")
    p_haiku = resolve_model_pricing("claude-haiku-5-5")
    assert p_sonnet.input_per_mtok == 3.00 and p_sonnet.output_per_mtok == 15.00
    assert p_haiku.input_per_mtok == 1.00 and p_haiku.output_per_mtok == 5.00
    assert est["per_model"][0]["est_usd_no_cache"] > est["per_model"][1]["est_usd_no_cache"]


def test_gate_discrimination_conservatism_vs_frontier_improvement() -> None:
    """Verifies H_E4_2A cleanly separates uniform downward conservatism from true frontier discrimination gain."""
    n = 20
    sp = exp097.assign_counterbalanced_splits_and_orders(n, seed=2099)

    def _make_m2(dm_dir: float, dm_ins: float, dp_dir: float, dp_ins: float) -> dict[str, Any]:
        def _bits(r: float) -> str:
            k = int(round(r * n))
            return "1" * k + "0" * (n - k)

        models_blk = {}
        for mid in ("claude-sonnet-5-5", "claude-haiku-5-5"):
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
                shifts[base.value] = {
                    "d_minus_direct_adopt": dm_dir,
                    "d_minus_inspect_adopt": dm_ins,
                    "d_minus_shift": dm_ins - dm_dir,
                    "d_plus_direct_adopt": dp_dir,
                    "d_plus_inspect_adopt": dp_ins,
                    "d_plus_shift": dp_ins - dp_dir,
                    "youden_j_direct": dp_dir - dm_dir,
                    "youden_j_inspect": dp_ins - dm_ins,
                    "delta_youden_j": (dp_ins - dm_ins) - (dp_dir - dm_dir),
                }
            models_blk[mid] = {"cells": cells, "inspect_minus_direct_shifts": shifts}
        return {"mbppplus": {"split_info": {"calib_indices": sp["calib_indices"]}, "models": models_blk}}

    # Regime A: Uniform downward conservatism (slashes BOTH d- and d+ equally -> zero Youden J gain)
    g_cons = evaluate_exp099_gates(
        module1_rqa={}, module2_2a=_make_m2(0.60, 0.30, 0.85, 0.55), bootstrap_iters=100, seed=2099
    )
    assert g_cons["module2_2a"]["H_E4_2A"]["verdict"] == HE42AVerdict.UNIFORM_DOWNWARD_CONSERVATISM_REPLICATED.value

    # Regime B: True frontier discrimination improvement (slashes d- while keeping d+ intact!)
    g_imp = evaluate_exp099_gates(
        module1_rqa={}, module2_2a=_make_m2(0.55, 0.15, 0.90, 0.90), bootstrap_iters=100, seed=2099
    )
    assert g_imp["module2_2a"]["H_E4_2A"]["verdict"] == HE42AVerdict.FRONTIER_DISCRIMINATION_IMPROVED.value


def test_end_to_end_cli_synthetic_smoke_and_budget_halt_in_shm() -> None:
    """End-to-end CLI `--mode synthetic_smoke` produces strict allow_nan=False JSON + MD in `/dev/shm`."""
    tmp = _shm_tmpdir("exp099_smoke_")
    try:
        out_json = tmp / "exp099_smoke.json"
        out_md = tmp / "exp099_smoke.md"
        ckpt = tmp / "smoke_calls.jsonl"
        rc = main(
            [
                "--mode",
                "synthetic_smoke",
                "--max-mbpp",
                "4",
                "--max-he",
                "4",
                "--max-usd",
                "5.00",
                "--bootstrap-iters",
                "50",
                "--checkpoint-path",
                str(ckpt),
                "--output",
                str(out_json),
                "--report",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_json.exists() and out_md.exists() and ckpt.exists()
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["exp_id"] == "EXP-099"
        assert data["raw_counts_pooled"] is False
        assert data["budget_accounting"]["budget_halted"] is False
        assert 0.0 < data["budget_accounting"]["total_cumulative_spend_usd"] <= 5.00
        assert data["gates"]["module1_rqa"]["H_E4_A1"]["verdict"] in {v.value for v in HE4A1Verdict}
        assert data["gates"]["module1_rqa"]["H_E4_SCAFFOLD"]["verdict"] in {v.value for v in HE4ScaffoldVerdict}
        assert data["gates"]["module2_2a"]["H_E4_2A"]["verdict"] in {v.value for v in HE42AVerdict}
        assert "# EXP-099 (`E4`) Report" in out_md.read_text(encoding="utf-8")

        # Also verify clean mid-run budget halt via tiny `--max-usd 0.001`!
        halt_json = tmp / "exp099_halt.json"
        halt_md = tmp / "exp099_halt.md"
        halt_ckpt = tmp / "halt_calls.jsonl"
        res_halt = run_exp099(
            mode=RunMode.SYNTHETIC_SMOKE,
            max_mbpp_paired=4,
            max_he_paired=4,
            max_usd=0.001,
            bootstrap_iters=20,
            checkpoint_path=halt_ckpt,
            output_path=halt_json,
            report_path=halt_md,
        )
        assert res_halt["budget_accounting"]["budget_halted"] is True
        assert res_halt["budget_accounting"]["total_cumulative_spend_usd"] <= 0.001 + 1e-12
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
