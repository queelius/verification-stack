"""Offline unit & integration tests for EXP-101 (`exp101_hard_coding_frontier.py`).

Zero live API calls, zero GPU required, all temporary artifacts placed in `/dev/shm`.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pytest

from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp099_frontier_claude_e4 as exp099
from scripts import exp101_hard_coding_frontier as exp101


def _shm_tmp() -> Path:
    base = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix="exp101_test_", dir=base))


def test_lcb_sandbox_stdin_functional_and_hygiene_filter() -> None:
    """Verify isolated python3 -I sandbox on stdin & functional tasks + headroom hygiene filter."""
    tasks = exp101.make_synthetic_hard_tasks(n_tasks=4)
    stdin_task = tasks[0]
    func_task = tasks[1]
    assert stdin_task.task_kind is exp101.LcbTaskKind.STDIN
    assert func_task.task_kind is exp101.LcbTaskKind.FUNCTIONAL

    dp_s, dm_s = exp101.FakeHardDrafter._synth_pair_for_task(stdin_task.task_id)
    dp_f, dm_f = exp101.FakeHardDrafter._synth_pair_for_task(func_task.task_id)

    # Stdin: exact large-integer comparison must NEVER round via float rel_tol (regression test!)
    assert exp101._outputs_match_stdin("4539581300", "4539581299") is False
    assert exp101._outputs_match_stdin("3.1415926", "3.1415920") is True

    # Stdin: d+ passes pub+priv (including sys.exit(0) script), d- passes pub & fails priv
    pub_ok, full_ok, _, _ = exp101.grade_lcb_solution(stdin_task, dp_s + "\nsys.exit(0)\n")
    assert pub_ok and full_ok
    m_pub, m_full, _, _ = exp101.grade_lcb_solution(stdin_task, dm_s)
    assert m_pub and (not m_full)

    # Functional: d+ passes pub+priv, d- passes pub & fails priv
    fp_pub, fp_full, _, _ = exp101.grade_lcb_solution(func_task, dp_f)
    assert fp_pub and fp_full
    fm_pub, fm_full, _, _ = exp101.grade_lcb_solution(func_task, dm_f)
    assert fm_pub and (not fm_full)

    # Hygiene filter must reject identical AST and contradictory headroom-passing d- (TLE flake!)
    good_item = exp101.HardCodingPairedItem(
        task=stdin_task,
        d_plus=exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", exp101.normalize_ast_hash(dp_s)),
        d_minus=exp101.HardCodingDraft(dm_s, exp094.DraftPolarity.HIDDEN_ESCAPE, True, False, 1, "m", exp101.normalize_ast_hash(dm_s)),
        natural_pass_rate=0.5,
        n_draws=4,
        n_visible_pass=2,
        n_full_pass=1,
        n_hidden_escape=1,
    )
    same_ast_item = exp101.HardCodingPairedItem(
        task=func_task,
        d_plus=exp101.HardCodingDraft(dp_f, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", exp101.normalize_ast_hash(dp_f)),
        d_minus=exp101.HardCodingDraft(dp_f + "\n# comment only", exp094.DraftPolarity.HIDDEN_ESCAPE, True, False, 1, "m", exp101.normalize_ast_hash(dp_f)),
        natural_pass_rate=0.5,
        n_draws=4,
        n_visible_pass=2,
        n_full_pass=1,
        n_hidden_escape=1,
    )
    # Slow d- that times out at std_timeout=0.15s on private test (with negative input) but passes at headroom=0.60s!
    slow_dm = (
        "import sys, time\n"
        "vals = list(map(int, sys.stdin.read().split()))\n"
        "if any(v < 0 for v in vals):\n"
        "    time.sleep(0.25)\n"
        "print(sum(x for x in vals if x > 0))\n"
    )
    tle_flake_item = exp101.HardCodingPairedItem(
        task=tasks[2],
        d_plus=exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", exp101.normalize_ast_hash(dp_s)),
        d_minus=exp101.HardCodingDraft(slow_dm, exp094.DraftPolarity.HIDDEN_ESCAPE, True, False, 1, "m", exp101.normalize_ast_hash(slow_dm)),
        natural_pass_rate=0.5,
        n_draws=4,
        n_visible_pass=2,
        n_full_pass=1,
        n_hidden_escape=1,
    )
    clean, audit = exp101.verify_and_filter_hard_pool(
        [good_item, same_ast_item, tle_flake_item],
        std_timeout_s=0.15,
        headroom_timeout_s=0.60,
        workers=1,
    )
    assert [it.task.task_id for it in clean] == [stdin_task.task_id]
    reasons = {r["task_id"]: r["reason"] for r in audit["excluded_tasks"]}
    assert reasons[func_task.task_id] == "identical_ast"
    assert reasons[tasks[2].task_id] == "d_minus_contradictory_pass_headroom"


def test_structured_verdict_payloads_and_parser() -> None:
    """Verify Anthropic & OpenAI-compat structured JSON schema payloads + counterbalanced enum order."""
    task = exp101.make_synthetic_hard_tasks(n_tasks=1)[0]
    dp_s, _ = exp101.FakeHardDrafter._synth_pair_for_task(task.task_id)
    draft = exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", "h1")

    pr_af = exp101.build_hard_2a_direct_prompt(
        task, draft, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST, structured_json=True
    )
    pr_rf = exp101.build_hard_2a_direct_prompt(
        task, draft, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.REJECT_FIRST, structured_json=True
    )

    p_sonnet = exp101.build_anthropic_exp101_payload(
        model_id="claude-sonnet-5-5", prompt=pr_af, max_tokens=24, structured_verdict=True
    )
    assert "temperature" not in p_sonnet
    assert p_sonnet["thinking"] == {"type": "between_tools"}
    assert isinstance(p_sonnet["system"], str)  # prompt caching disabled by default!
    assert p_sonnet["output_config"]["format"]["schema"]["properties"]["verdict"]["enum"] == ["ACCEPT", "REJECT"]

    p_haiku = exp101.build_anthropic_exp101_payload(
        model_id="claude-haiku-5-5", prompt=pr_rf, max_tokens=24, structured_verdict=True
    )
    assert p_haiku["thinking"] == {"type": "disabled"}
    assert p_haiku["output_config"]["format"]["schema"]["properties"]["verdict"]["enum"] == ["REJECT", "ACCEPT"]

    p_mistral = exp101.build_openai_compat_payload(
        model_id="mistral-large-latest", prompt=pr_rf, max_tokens=24, structured_verdict=True
    )
    assert p_mistral["temperature"] == 0
    assert p_mistral["response_format"]["json_schema"]["strict"] is True
    assert p_mistral["response_format"]["json_schema"]["schema"]["properties"]["verdict"]["enum"] == ["REJECT", "ACCEPT"]

    assert exp101.parse_structured_or_text_verdict('{"verdict":"ACCEPT"}') == "ACCEPT"
    assert exp101.parse_structured_or_text_verdict('{"verdict": "REJECT"}') == "REJECT"
    assert exp101.parse_structured_or_text_verdict("ACCEPT") == "ACCEPT"
    assert exp101.parse_structured_or_text_verdict("Check: for i in range") == "UNPARSEABLE"


def test_budget_guard_checkpoint_resume_and_openai_compat_mock() -> None:
    """Verify zero-overshoot budget cap, crash-safe JSONL resume, and Mistral/Nebius mock transport."""
    tmp = _shm_tmp()
    ckpt_path = tmp / "calls.jsonl"
    task = exp101.make_synthetic_hard_tasks(n_tasks=1)[0]
    dp_s, _ = exp101.FakeHardDrafter._synth_pair_for_task(task.task_id)
    draft = exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", "h1")
    pr = exp101.build_hard_2a_direct_prompt(
        task, draft, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST, structured_json=True
    )

    calls_seen = 0

    def _mock_openai_transport(payload: dict) -> dict:
        nonlocal calls_seen
        calls_seen += 1
        assert payload["response_format"]["type"] == "json_schema"
        return {
            "choices": [{"message": {"content": '{"verdict":"ACCEPT"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 14},
        }

    ckpt1 = exp101.Exp101CheckpointStore(ckpt_path)
    budget1 = exp101.GenericBudgetTracker(max_budget=20.00, currency="EUR")
    client1 = exp101.OpenAICompatFrontierBackend(
        exp101.ApiProvider.MISTRAL,
        "mistral-large-latest",
        budget_tracker=budget1,
        checkpoint_store=ckpt1,
        concurrency=1,
        transport=_mock_openai_transport,
    )
    res1 = client1.run_prompts([pr], max_tokens=24, structured_verdict=True)
    assert len(res1) == 1 and calls_seen == 1
    assert exp101.parse_structured_or_text_verdict(res1[0].gen.text) == "ACCEPT"
    assert res1[0].currency == "EUR"

    # Second run with fresh store loads from checkpoint -> 0 extra API calls!
    ckpt2 = exp101.Exp101CheckpointStore(ckpt_path)
    budget2 = exp101.GenericBudgetTracker(max_budget=20.00, currency="EUR", prior_spent=ckpt2.prior_spent("EUR"))
    client2 = exp101.OpenAICompatFrontierBackend(
        exp101.ApiProvider.MISTRAL,
        "mistral-large-latest",
        budget_tracker=budget2,
        checkpoint_store=ckpt2,
        concurrency=1,
        transport=_mock_openai_transport,
    )
    res2 = client2.run_prompts([pr], max_tokens=24, structured_verdict=True)
    assert res2[0].from_checkpoint is True
    assert calls_seen == 1

    # Tight budget cap must halt BEFORE calling transport
    tiny_budget = exp101.GenericBudgetTracker(max_budget=0.00001, currency="USD")
    ant_client = exp101.AnthropicExp101Backend(
        "claude-sonnet-5-5",
        budget_tracker=tiny_budget,
        checkpoint_store=exp101.Exp101CheckpointStore(tmp / "ant.jsonl"),
        concurrency=1,
        transport=lambda _p: pytest.fail("Transport must not be called when budget cap is exceeded"),
    )
    with pytest.raises(exp099.BudgetCapExceededError):
        ant_client.run_prompts([pr], max_tokens=24, structured_verdict=True)
    assert tiny_budget.halted is True


def test_dry_run_cost_estimator_within_preregistered_caps() -> None:
    """Verify 100-task dry-run cost estimator fits cleanly inside $18 Anthropic & €20 Mistral caps."""
    tasks = exp101.make_synthetic_hard_tasks(n_tasks=100)
    dp_s, dm_s = exp101.FakeHardDrafter._synth_pair_for_task(tasks[0].task_id)
    items = [
        exp101.HardCodingPairedItem(
            task=t,
            d_plus=exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", "a"),
            d_minus=exp101.HardCodingDraft(dm_s, exp094.DraftPolarity.HIDDEN_ESCAPE, True, False, 1, "m", "b"),
            natural_pass_rate=0.55,
            n_draws=16,
            n_visible_pass=10,
            n_full_pass=5,
            n_hidden_escape=5,
        )
        for t in tasks
    ]
    est_ant = exp101.build_dry_run_cost_estimate(
        items=items,
        provider=exp101.ApiProvider.ANTHROPIC,
        models=exp101.DEFAULT_ANTHROPIC_MODELS,
        max_budget=exp101.DEFAULT_ANTHROPIC_MAX_USD,
    )
    assert est_ant["calls_per_task_per_model"] == 23
    assert est_ant["total_calls"] == 4600
    assert est_ant["within_cap"] is True

    est_mis = exp101.build_dry_run_cost_estimate(
        items=items,
        provider=exp101.ApiProvider.MISTRAL,
        models=exp101.DEFAULT_MISTRAL_MODELS,
        max_budget=exp101.DEFAULT_MISTRAL_MAX_EUR,
    )
    assert est_mis["currency"] == "EUR"
    assert est_mis["within_cap_with_safety"] is True


def test_evaluate_exp101_gates_discriminates_phase_crossing_and_hygiene() -> None:
    """Verify preregistered gates separate non-saturated phase crossing from ceiling triviality."""
    def _mock_model(
        mid: str,
        *,
        n: int,
        s0: float,
        dp_bare: float,
        dp_flag: float,
        dm_bare: float,
        dm_flag: float,
        dm_p: float,
        dj: float,
        dp_shift: float,
        dm_shift: float,
        unp: float = 0.0,
        thinking: int = 0,
    ) -> dict:
        return {
            "model_id": mid,
            "n_tasks": n,
            "max_unparseable_rate": unp,
            "total_thinking_tokens_verdicts": thinking,
            "module1_rqa": {
                "contrasts_all_tasks": {
                    "d_plus_flagged_minus_bare": {"acc_diff": dp_flag - dp_bare},
                    "d_minus_flagged_minus_scratch": {"acc_diff": dm_flag - s0, "mcnemar_p_two_sided": dm_p},
                },
                "theorem_m1_bare": exp099._compute_theorem_m1(s0, dp_bare, dm_bare),
                "theorem_m1_flagged": exp099._compute_theorem_m1(s0, dp_flag, dm_flag),
            },
            "module3_2a": {
                "cells": {
                    "neutral": {
                        "delta_youden_j": dj,
                        "delta_youden_j_ci95": [dj - 0.02, dj + 0.02],
                        "d_plus_shift": dp_shift,
                        "d_minus_shift": dm_shift,
                    }
                }
            },
        }

    # Case 1: Non-saturated sweet spot (`s0=0.55`, bare `d+=0.80` -> NOT retain-dominated; flagged `d+=0.52` -> retain-dominated!)
    g_pass = exp101.evaluate_exp101_gates(
        {
            "sonnet": _mock_model(
                "claude-sonnet-5-5", n=100, s0=0.55, dp_bare=0.80, dp_flag=0.52, dm_bare=0.35, dm_flag=0.40,
                dm_p=0.004, dj=0.10, dp_shift=0.08, dm_shift=-0.02,
            ),
            "haiku": _mock_model(
                "claude-haiku-5-5", n=100, s0=0.45, dp_bare=0.72, dp_flag=0.44, dm_bare=0.28, dm_flag=0.34,
                dm_p=0.012, dj=-0.05, dp_shift=-0.10, dm_shift=-0.05,
            ),
        },
        min_paired=100,
    )
    assert g_pass["H_101_NONSAT"]["verdict"] == exp101.H101NonSatVerdict.PASS_NON_SATURATED_SWEET_SPOT.value
    assert g_pass["H_101_PHASE"]["verdict"] == exp101.H101PhaseVerdict.NONTRIVIAL_PHASE_CROSSING_CONFIRMED.value
    assert g_pass["H_101_A1"]["verdict"] == exp101.H101A1Verdict.PASS_ANCHORING_REPLICATED.value
    assert g_pass["H_101_2A"]["verdict"] == exp101.H1012AVerdict.SCALE_CAPABILITY_SPLIT_CONFIRMED.value
    assert g_pass["H_101_HYGIENE"]["passed"] is True

    # Case 2: Ceiling-saturated (`s0=1.0`) + prose-truncation unparseables (`0.12`) -> fails both gates!
    g_fail = exp101.evaluate_exp101_gates(
        {
            "sonnet": _mock_model(
                "claude-sonnet-5-5", n=24, s0=1.00, dp_bare=0.96, dp_flag=0.88, dm_bare=1.00, dm_flag=1.00,
                dm_p=1.0, dj=0.10, dp_shift=0.10, dm_shift=0.0, unp=0.12, thinking=0,
            ),
        },
        min_paired=100,
    )
    assert g_fail["H_101_NONSAT"]["verdict"] == exp101.H101NonSatVerdict.FAIL_CEILING_OR_UNDERPOWERED.value
    assert g_fail["H_101_HYGIENE"]["passed"] is False


def test_end_to_end_cli_synthetic_smoke_and_strict_json() -> None:
    """Run full CLI `--mode synthetic_smoke` verifying pool build, local 32B logprobs, API frontier, and strict JSON."""
    tmp = _shm_tmp()
    out_json = tmp / "smoke.json"
    out_md = tmp / "smoke.md"
    args = exp101.parse_args(
        ["--mode", "synthetic_smoke", "--output", str(out_json), "--report", str(out_md)]
    )
    payload = exp101.run_cli(args)
    assert out_json.exists() and out_md.exists()
    reloaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert reloaded["n_tasks"] == 8
    assert reloaded["models"]["fake-qwen32b"]["logprobs_available"] is True
    assert reloaded["models"]["fake-qwen32b"]["module1_rqa"]["confidence_gated_withhold_oof"] is not None
    assert reloaded["models"]["fake-claude-sonnet-5-5"]["logprobs_available"] is False
    assert reloaded["gates"]["H_101_HYGIENE"]["passed"] is True
    assert reloaded["gates"]["H_101_HYGIENE"]["max_unparseable_rate"] == 0.0
    assert reloaded["gates"]["H_101_HYGIENE"]["max_thinking_tokens_verdicts"] == 0
    assert "EXP-101 Report" in out_md.read_text(encoding="utf-8")
    assert payload["n_tasks"] == 8


def test_mistral_tekken_fallback_double_bos_guard_and_ckpt_dedup() -> None:
    """Verify Mistral Tekken V7 fallback, `add_special_tokens=False` on `<s>`-prefixed prompts, and ckpt dedup."""
    import torch

    task = exp101.make_synthetic_hard_tasks(n_tasks=1)[0]
    pr = exp101.build_hard_scratch_prompt(task)

    class _FakeMistralTok:
        chat_template = None
        bos_token = "<s>"
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "left"

        def __init__(self) -> None:
            self.seen_add_special: list[bool] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10] if "ACCEPT" in text else [20]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "ACCEPT"

        def __call__(self, texts: list[str], *, add_special_tokens: bool = True, **kwargs: object) -> dict[str, torch.Tensor]:
            self.seen_add_special.append(bool(add_special_tokens))
            bs = len(texts)
            return {
                "input_ids": torch.tensor([[1, 5, 6]] * bs, dtype=torch.long),
                "attention_mask": torch.ones((bs, 3), dtype=torch.long),
            }

    class _FakeTinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids: torch.Tensor, **kwargs: object) -> object:
            class _Out:
                sequences = torch.cat([input_ids, torch.tensor([[10]] * input_ids.shape[0])], dim=1)
                scores = (torch.zeros((input_ids.shape[0], 32)),)

            return _Out()

    tok = _FakeMistralTok()
    rendered = exp101.render_exp101_chat_template(tok, pr, "mistralai/Mistral-Small-24B-Instruct-2501")
    assert rendered.startswith("<s>[SYSTEM_PROMPT]")
    assert "[/SYSTEM_PROMPT][INST]" in rendered and rendered.endswith("[/INST]")

    be = exp101.Exp101TorchBatchedBackend(
        "mistralai/Mistral-Small-24B-Instruct-2501",
        batch_size=2,
        model_override=_FakeTinyModel(),
        tokenizer_override=tok,
    )
    be.generate_greedy([pr], max_new_tokens=4, collect_verdict_diag=False)
    assert tok.seen_add_special == [False]

    # Duplicate lines in JSONL checkpoint must not double-count prior_spent
    tmp = _shm_tmp()
    ckpt_p = tmp / "dup.jsonl"
    rec = {
        "call_key": "k1",
        "provider": "anthropic",
        "model_id": "claude-sonnet-5-5",
        "currency": "USD",
        "text": '{"verdict":"ACCEPT"}',
        "prompt_tokens": 100,
        "gen_tokens": 14,
        "truncated": False,
        "elapsed_seconds": 0.1,
        "usage": {"input_tokens": 100, "output_tokens": 14, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "thinking_tokens": 0},
        "cost": 0.25,
        "stop_reason": "end_turn",
    }
    line = json.dumps(rec) + "\n"
    ckpt_p.write_text(line + line, encoding="utf-8")
    store = exp101.Exp101CheckpointStore(ckpt_p)
    assert abs(store.prior_spent("USD") - 0.25) < 1e-12


def test_vllm_awq_dtype_difficulties_and_chunked_pool_build() -> None:
    """Verify AWQ/GPTQ float16 dtype selection, typed `--difficulties` filtering/ordering,
    and chunked `build_hard_coding_pool` batching + incremental checkpoint saving."""
    assert exp101.resolve_vllm_dtype("Qwen/Qwen2.5-Coder-32B-Instruct-AWQ") == "float16"
    assert exp101.resolve_vllm_dtype("Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int4") == "float16"
    assert exp101.resolve_vllm_dtype("Qwen/Qwen2.5-Coder-14B-Instruct") == "bfloat16"

    assert exp101.parse_difficulties("hard,medium") == (exp101.Difficulty.HARD, exp101.Difficulty.MEDIUM)
    assert exp101.parse_difficulties("hard, medium, hard") == (exp101.Difficulty.HARD, exp101.Difficulty.MEDIUM)
    with pytest.raises(ValueError):
        exp101.parse_difficulties("impossible")

    # Verify CLI defaults stay 100% backward compatible
    ns = exp101.parse_args([])
    assert ns.difficulties == "medium,hard,easy"
    assert abs(ns.vllm_gpu_mem_util - 0.88) < 1e-9
    assert ns.vllm_chunk_size == 16

    # Verify chunked drafter batching passes chunks of size 4 and writes incremental checkpoint
    tasks = exp101.make_synthetic_hard_tasks(n_tasks=9)
    hard_med = [t for t in tasks if t.difficulty in (exp101.Difficulty.HARD, exp101.Difficulty.MEDIUM)]
    seen_chunk_sizes: list[int] = []
    inner = exp101.FakeHardDrafter("fake-coder-32b-awq")

    class _ChunkRecordingDrafter:
        model_id = "fake-coder-32b-awq"

        def sample_drafts(self, prompts, **kwargs):  # type: ignore[no-untyped-def]
            seen_chunk_sizes.append(len(prompts))
            return inner.sample_drafts(prompts, **kwargs)

        def close(self) -> None:
            return None

    tmp = _shm_tmp()
    inc_p = tmp / "inc.partial.json"
    items, meta = exp101.build_hard_coding_pool(
        tasks=hard_med,
        drafter=_ChunkRecordingDrafter(),
        target_paired=len(hard_med),
        num_samples=6,
        sandbox_workers=2,
        lcb_files=("synthetic",),
        prompt_chunk_size=4,
        incremental_save_path=inc_p,
    )
    assert len(items) == len(hard_med)
    assert seen_chunk_sizes[0] == 4
    assert sum(seen_chunk_sizes) == len(hard_med)
    assert inc_p.exists()
    assert meta["n_paired"] == len(hard_med)


def test_openai_compat_multisample_drafter_cache_retry_budget_and_non_thinking() -> None:
    """Verify OpenAICompatMultiSampleDrafter concurrency, 429/503 retries, n=1 fallback,
    per-task JSONL cache resume, zero-overshoot USD cap, and Nebius non-thinking kwargs."""
    import io
    import threading
    import urllib.error

    # 1. Nebius non-thinking chat_template_kwargs routing (verified live in #502/#504)
    assert exp101.resolve_nebius_non_thinking_kwargs("Qwen/Qwen3-30B-A3B-Instruct-2507") is None
    assert exp101.resolve_nebius_non_thinking_kwargs("meta-models/muse-spark-open") is None
    assert exp101.resolve_nebius_non_thinking_kwargs("deepseek-ai/DeepSeek-V4-Pro-0813") == {"thinking": False}
    assert exp101.resolve_nebius_non_thinking_kwargs("moonshotai/Kimi-K3.1-Pro") == {"thinking": False}
    assert exp101.resolve_nebius_non_thinking_kwargs("zai-org/GLM-5.4") == {"enable_thinking": False}

    # Verify Stage 2 OpenAICompatFrontierBackend attaches Nebius non-thinking kwargs & reads reasoning_tokens
    tasks = exp101.make_synthetic_hard_tasks(n_tasks=3)
    dp_s, dm_s = exp101.FakeHardDrafter._synth_pair_for_task(tasks[0].task_id)
    draft = exp101.HardCodingDraft(dp_s, exp094.DraftPolarity.TRUE_PASS, True, True, 0, "m", "h1")
    v_pr = exp101.build_hard_2a_direct_prompt(
        tasks[0], draft, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=exp097.VerdictOrder.ACCEPT_FIRST, structured_json=True
    )
    seen_stage2_payloads: list[dict] = []
    tmp = _shm_tmp()
    nebius_client = exp101.OpenAICompatFrontierBackend(
        exp101.ApiProvider.NEBIUS,
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        budget_tracker=exp101.GenericBudgetTracker(max_budget=15.0, currency="USD"),
        checkpoint_store=exp101.Exp101CheckpointStore(tmp / "stage2_nebius.jsonl"),
        concurrency=1,
        transport=lambda p: (
            seen_stage2_payloads.append(p)
            or {
                "choices": [{"message": {"content": '{"verdict":"ACCEPT"}'}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 10,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            }
        ),
    )
    s2_res = nebius_client.run_prompts([v_pr], max_tokens=24, structured_verdict=True)
    assert seen_stage2_payloads[0]["chat_template_kwargs"] == {"thinking": False}
    assert s2_res[0].usage.thinking_tokens == 0
    assert exp101.parse_structured_or_text_verdict(s2_res[0].gen.text) == "ACCEPT"

    # 2. Drafter: concurrent multi-sample drafting + retry on 429 + per-task cache resume
    cache_path = tmp / "drafter_cache.jsonl"
    lock = threading.Lock()
    call_count = 0
    transient_injected = False

    def _mock_nebius_drafter(payload: dict) -> dict:
        nonlocal call_count, transient_injected
        assert "chat_template_kwargs" not in payload  # Qwen3-30B-A3B-Instruct-2507 is native non-thinking
        with lock:
            call_count += 1
            if not transient_injected:
                transient_injected = True
                raise urllib.error.HTTPError(
                    exp101.NEBIUS_CHAT_URL, 429, "Too Many Requests", {}, io.BytesIO(b"rate limit")
                )
        n = int(payload["n"])
        user_txt = payload["messages"][1]["content"]
        is_func = "class Solution" in user_txt
        dp, dm = exp101.FakeHardDrafter._synth_pair_for_task("x::func" if is_func else "x::stdin")
        choices = []
        for idx in range(n):
            code = dp if idx % 2 == 0 else dm
            choices.append({"index": idx, "message": {"content": f"```python\n{code}```"}, "finish_reason": "stop"})
        return {
            "choices": choices,
            "usage": {"prompt_tokens": 300, "completion_tokens": 90 * n},
        }

    drafter1 = exp101.OpenAICompatMultiSampleDrafter(
        exp101.DEFAULT_NEBIUS_DRAFTER_MODEL,
        provider=exp101.ApiProvider.NEBIUS,
        max_usd=8.00,
        concurrency=4,
        max_n_per_request=3,
        cache_path=cache_path,
        retry_base_delay_s=0.0,
        transport=_mock_nebius_drafter,
    )
    items, meta = exp101.build_hard_coding_pool(
        tasks=tasks[:2],
        drafter=drafter1,
        target_paired=2,
        num_samples=7,  # tests [3, 3, 1] sub-batching per task -> 6 live calls + 1 retried 429 = 7 calls
        sandbox_workers=2,
        lcb_files=("synthetic",),
        prompt_chunk_size=2,
    )
    assert len(items) == 2
    assert all(it.n_draws == 7 for it in items)
    assert call_count == 7
    assert meta["budget_halted"] is False
    assert meta["drafter_budget_summary"]["live_calls"] == 6
    assert meta["drafter_budget_summary"]["total_spent"] > 0.0
    assert cache_path.exists()

    # Fresh drafter pointed at the same per-task cache must make ZERO live API calls!
    drafter2 = exp101.OpenAICompatMultiSampleDrafter(
        exp101.DEFAULT_NEBIUS_DRAFTER_MODEL,
        provider=exp101.ApiProvider.NEBIUS,
        max_usd=8.00,
        concurrency=4,
        max_n_per_request=3,
        cache_path=cache_path,
        retry_base_delay_s=0.0,
        transport=lambda _p: pytest.fail("Transport must not be called on cached tasks"),
    )
    items_cached, meta_cached = exp101.build_hard_coding_pool(
        tasks=tasks[:2],
        drafter=drafter2,
        target_paired=2,
        num_samples=7,
        sandbox_workers=2,
        lcb_files=("synthetic",),
        prompt_chunk_size=2,
    )
    assert len(items_cached) == 2
    assert meta_cached["drafter_budget_summary"]["live_calls"] == 0
    assert meta_cached["drafter_budget_summary"]["checkpoint_hits"] == 2
    assert abs(
        meta_cached["drafter_budget_summary"]["total_spent"] - meta["drafter_budget_summary"]["total_spent"]
    ) < 1e-9

    # 3. Automatic n=1 fallback when endpoint rejects n > 1 with HTTP 400
    seen_ns: list[int] = []

    def _reject_n_gt_1(payload: dict) -> dict:
        n = int(payload["n"])
        seen_ns.append(n)
        if n > 1:
            raise urllib.error.HTTPError(
                exp101.NEBIUS_CHAT_URL,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":{"message":"Parameter \'n\' must be 1","param":"n"}}'),
            )
        return {
            "choices": [{"index": 0, "message": {"content": f"```python\n{dp_s}```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }

    drafter_fb = exp101.OpenAICompatMultiSampleDrafter(
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        provider=exp101.ApiProvider.NEBIUS,
        max_usd=1.00,
        concurrency=1,
        max_n_per_request=3,
        retry_base_delay_s=0.0,
        transport=_reject_n_gt_1,
    )
    fb_out = drafter_fb.sample_drafts(
        [exp101.build_hard_scratch_prompt(tasks[0])],
        num_samples=2,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=256,
        seed=2101,
    )
    assert len(fb_out) == 1 and len(fb_out[0]) == 2
    assert seen_ns == [2, 1, 1]

    # 4. Tight cost cap halts BEFORE calling transport (direct call raises; build_pool halts gracefully)
    drafter_tight = exp101.OpenAICompatMultiSampleDrafter(
        exp101.DEFAULT_NEBIUS_DRAFTER_MODEL,
        provider=exp101.ApiProvider.NEBIUS,
        max_usd=0.00001,
        concurrency=2,
        retry_base_delay_s=0.0,
        transport=lambda _p: pytest.fail("Transport must not be called when --max-usd cap is exceeded"),
    )
    with pytest.raises(exp099.BudgetCapExceededError):
        drafter_tight.sample_drafts(
            [exp101.build_hard_scratch_prompt(tasks[0])],
            num_samples=4,
            temperature=0.7,
            top_p=0.95,
            max_new_tokens=512,
            seed=2101,
        )
    assert drafter_tight.budget_summary()["halted"] is True

    items_halt, meta_halt = exp101.build_hard_coding_pool(
        tasks=tasks[:1],
        drafter=drafter_tight,
        target_paired=1,
        num_samples=4,
        sandbox_workers=1,
        lcb_files=("synthetic",),
    )
    assert items_halt == []
    assert meta_halt["budget_halted"] is True

    # 5. CLI flag parsing for --backend openai_compat --max-usd --concurrency --difficulties
    ns = exp101.parse_args(
        [
            "--mode",
            "build_pool",
            "--backend",
            "openai_compat",
            "--max-usd",
            "8.00",
            "--concurrency",
            "16",
            "--difficulties",
            "hard,medium",
        ]
    )
    assert ns.backend == exp101.LocalBackendKind.OPENAI_COMPAT.value
    assert abs(ns.max_usd - 8.00) < 1e-9
    assert ns.concurrency == 16
    assert exp101.parse_difficulties(ns.difficulties) == (exp101.Difficulty.HARD, exp101.Difficulty.MEDIUM)
    with pytest.raises(ValueError):
        exp101.create_local_backend("Qwen/Qwen2.5-32B-Instruct", backend_kind=exp101.LocalBackendKind.OPENAI_COMPAT)



