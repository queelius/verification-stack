"""Behavioral tests for EXP-083 live prospective code delegation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp083_live_code_delegation import (
    ALLOWED_CHECKER_BANNERS,
    BackendKind,
    CodeChatPrompt,
    CodeDelegationArm,
    CodeItemOutcome,
    DraftBucket,
    ORDERED_ARMS,
    READER_PROMPT_ARMS,
    SandboxFailureKind,
    TaskSource,
    TradeoffRegime,
    VISIBLE_CHECK_BANNERS,
    VisibleCheckStatus,
    assert_no_hidden_leakage,
    build_accept_draft_outcomes,
    build_arm_prompt,
    build_route_draft_self_outcomes,
    compute_equal_budget_lottery_comparison,
    compute_escape_tradeoff,
    compute_paired_code_stats,
    extract_python_code,
    generate_or_load_unselected_drafts,
    generate_synthetic_code_tasks,
    load_code_tasks,
    parse_args,
    run_exp083,
    run_unified_sandbox,
    summarize_code_stratum,
)


def test_unified_sandbox_isolation_timeout_and_decoupled_hidden_timeout() -> None:
    """Unified `python3 -I` sandbox isolates prints/env, kills infinite loops cleanly, and preserves visible_pass on hidden timeout."""
    # 1. Valid code that prints to stdout must not corrupt sandbox JSON protocol.
    noisy_ok = "def add_one(x):\n    print('__EXP083_SANDBOX_JSON__:corrupt')\n    return x + 1\n"
    res_ok = run_unified_sandbox(
        noisy_ok,
        setup_code="",
        visible_test="assert add_one(1) == 2",
        hidden_tests=("assert add_one(0) == 1", "assert add_one(-3) == -2"),
        timeout_s=2.0,
    )
    assert res_ok.visible_pass is True
    assert res_ok.full_pass is True
    assert res_ok.hidden_escape is False
    assert res_ok.visible_status is VisibleCheckStatus.PASS
    assert res_ok.failure_category is SandboxFailureKind.NONE
    assert res_ok.gate_elapsed_seconds >= 0.0

    # 2. Hidden-escape code: passes visible assert, fails hidden assert.
    escape_code = "def add_one(x):\n    return 2 if x == 1 else 0\n"
    res_esc = run_unified_sandbox(
        escape_code,
        setup_code="",
        visible_test="assert add_one(1) == 2",
        hidden_tests=("assert add_one(5) == 6", "assert add_one(-1) == 0"),
        timeout_s=2.0,
    )
    assert res_esc.visible_pass is True
    assert res_esc.full_pass is False
    assert res_esc.hidden_escape is True
    assert res_esc.failure_category is SandboxFailureKind.ASSERTION_ERROR

    # 3. Infinite loop during visible test must terminate near timeout without hanging.
    hang_vis = "def spin(x):\n    while True:\n        pass\n"
    t0 = time.monotonic()
    res_tmo = run_unified_sandbox(
        hang_vis,
        setup_code="",
        visible_test="assert spin(1) == 1",
        hidden_tests=("assert spin(2) == 2",),
        timeout_s=0.4,
    )
    dt = time.monotonic() - t0
    assert dt < 2.0
    assert res_tmo.timed_out is True
    assert res_tmo.visible_pass is False
    assert res_tmo.full_pass is False
    assert res_tmo.hidden_escape is False
    assert res_tmo.failure_category is SandboxFailureKind.TIMEOUT

    # 4. Hidden-test timeout must NOT flip visible_pass from True to False (decoupled reporting).
    hang_hidden = "def f(x):\n    if x == 1:\n        return 2\n    while True:\n        pass\n"
    res_dec = run_unified_sandbox(
        hang_hidden,
        setup_code="",
        visible_test="assert f(1) == 2",
        hidden_tests=("assert f(2) == 3",),
        timeout_s=0.4,
    )
    assert res_dec.timed_out is True
    assert res_dec.visible_pass is True
    assert res_dec.full_pass is False
    assert res_dec.hidden_escape is True
    assert res_dec.visible_status is VisibleCheckStatus.PASS

    # 5. Empty / unparseable input short-circuits cleanly.
    res_empty = run_unified_sandbox(
        "",
        setup_code="",
        visible_test="assert True",
        hidden_tests=("assert True",),
        timeout_s=1.0,
    )
    assert res_empty.failure_category is SandboxFailureKind.EMPTY_OR_UNPARSEABLE
    assert res_empty.visible_pass is False and res_empty.full_pass is False


def test_zero_hidden_leakage_across_all_arms_and_negative_guards() -> None:
    """Every arm prompt passes `assert_no_hidden_leakage`; leaked tests, tracebacks, or bad banners fail loudly."""
    tasks = generate_synthetic_code_tasks(n_tasks=24, seed=2037)
    items, meta = generate_or_load_unselected_drafts(
        tasks,
        writer_model_id="fake",
        backend_kind=BackendKind.FAKE,
    )
    assert meta["filtered_on_reference"] is False
    assert len(items) == 24

    for item in items:
        inp = item.to_prompt_input()
        for arm in READER_PROMPT_ARMS:
            prompt = build_arm_prompt(inp, arm)
            assert_no_hidden_leakage(prompt, item)
            if arm is CodeDelegationArm.DRAFT_CHECKER:
                assert prompt.checker_banner in ALLOWED_CHECKER_BANNERS
                assert prompt.checker_banner == VISIBLE_CHECK_BANNERS[item.draft_sandbox.visible_status]
            else:
                assert prompt.checker_banner == ""
                for b in ALLOWED_CHECKER_BANNERS:
                    assert b not in prompt.full_text()

    # Negative guards: verify `assert_no_hidden_leakage` catches every forbidden leak class.
    sample = items[0]
    bad_hidden = CodeChatPrompt(
        arm=CodeDelegationArm.DRAFT_WARNING,
        task_id=sample.task_id,
        system="sys",
        user=f"spec\n{sample.hidden_tests[0]}",
        scaffold_text="sys",
        checker_banner="",
    )
    with pytest.raises(AssertionError, match="leaked hidden assertion"):
        assert_no_hidden_leakage(bad_hidden, sample)

    bad_tb = CodeChatPrompt(
        arm=CodeDelegationArm.DRAFT_CHECKER,
        task_id=sample.task_id,
        system="sys",
        user=f"{VISIBLE_CHECK_BANNERS[sample.draft_sandbox.visible_status]}\nAssertionError: got 0",
        scaffold_text="AssertionError: got 0",
        checker_banner=VISIBLE_CHECK_BANNERS[sample.draft_sandbox.visible_status],
    )
    with pytest.raises(AssertionError, match="traceback/exception marker"):
        assert_no_hidden_leakage(bad_tb, sample)

    bad_banner = CodeChatPrompt(
        arm=CodeDelegationArm.DRAFT_CHECKER,
        task_id=sample.task_id,
        system="sys",
        user="[VISIBLE TEST CHECK: FAIL — AssertionError]",
        scaffold_text="sys",
        checker_banner="[VISIBLE TEST CHECK: FAIL — AssertionError]",
    )
    with pytest.raises(AssertionError, match="banner invalid"):
        assert_no_hidden_leakage(bad_banner, sample)


def test_extract_python_code_fenced_multiblock_unclosed_raw_and_empty() -> None:
    """Extraction selects the LAST matching fenced block (for spec-check) and handles raw/unclosed/empty outputs."""
    sig = "def foo(x):"

    # Multi-block output (as in `draft_spec_check` quoting buggy draft first, then corrected final block).
    multi = (
        "The draft had a bug:\n```python\ndef foo(x):\n    return x\n```\n"
        "Fixed implementation:\n```python\ndef foo(x):\n    return x + 1\nassert foo(1) == 2\n```"
    )
    code_m, ok_m = extract_python_code(sig, "foo", multi)
    assert ok_m is True
    assert "return x + 1" in code_m
    assert "assert foo" not in code_m

    # Unclosed trailing markdown fence.
    unclosed = "```python\ndef foo(x):\n    return x * 2"
    code_u, ok_u = extract_python_code(sig, "foo", unclosed)
    assert ok_u is True
    assert "return x * 2" in code_u

    # Raw unfenced output with leading import and trailing prose.
    raw = "Here is the code:\nimport math\ndef foo(x):\n    return math.floor(x)\n\nHope this helps!"
    code_r, ok_r = extract_python_code(sig, "foo", raw)
    assert ok_r is True
    assert "import math" in code_r
    assert "math.floor" in code_r
    assert "Hope this helps" not in code_r

    # Empty / pure prose fails extraction cleanly.
    code_e, ok_e = extract_python_code(sig, "foo", "I am not sure how to write this.")
    assert ok_e is False
    assert code_e == ""


def test_route_draft_self_exact_accounting_and_breakeven_lambda() -> None:
    """Verify `route_draft_self` exact pass/escape/writer+gate+reader FLOPs & latency accounting plus `lambda*`."""
    tasks = generate_synthetic_code_tasks(n_tasks=16, seed=2037)
    items, _ = generate_or_load_unselected_drafts(
        tasks,
        writer_model_id="fake",
        backend_kind=BackendKind.FAKE,
    )
    # Build synthetic scratch outcomes: pass everything except index 0 (which escapes).
    scratch: list[CodeItemOutcome] = []
    for idx, it in enumerate(items):
        is_esc = idx == 0
        scratch.append(
            CodeItemOutcome(
                task_id=it.task_id,
                arm=CodeDelegationArm.SOLVE_SCRATCH,
                draft_bucket=it.draft_bucket,
                draft_visible_status=it.draft_sandbox.visible_status,
                extracted_code=it.ref_code,
                extract_ok=True,
                syntax_ok=True,
                visible_pass=True,
                full_pass=(not is_esc),
                hidden_escape=is_esc,
                timed_out=False,
                truncated=False,
                copied_draft_ast=False,
                used_writer=False,
                used_gate=False,
                used_reader=True,
                writer_prompt_tokens=0,
                writer_gen_tokens=0,
                reader_prompt_tokens=100,
                reader_gen_tokens=40,
                writer_elapsed_seconds=0.0,
                gate_elapsed_seconds=0.0,
                reader_elapsed_seconds=0.25,
            )
        )

    accept = build_accept_draft_outcomes(items)
    routed = build_route_draft_self_outcomes(items, scratch)

    n_vis_pass = sum(1 for it in items if it.draft_sandbox.visible_pass)
    n_vis_fail = len(items) - n_vis_pass
    assert n_vis_pass > 0 and n_vis_fail > 0

    for it, sc, rt in zip(items, scratch, routed, strict=True):
        assert rt.used_writer is True
        assert rt.used_gate is True
        assert rt.writer_prompt_tokens == it.writer_prompt_tokens
        assert rt.writer_gen_tokens == it.writer_gen_tokens
        assert rt.gate_elapsed_seconds == pytest.approx(it.draft_sandbox.gate_elapsed_seconds)
        if it.draft_sandbox.visible_pass:
            assert rt.used_reader is False
            assert rt.reader_total_tokens == 0
            assert rt.reader_elapsed_seconds == 0.0
            assert rt.full_pass == it.draft_sandbox.full_pass
            assert rt.hidden_escape == it.draft_sandbox.hidden_escape
        else:
            assert rt.used_reader is True
            assert rt.reader_prompt_tokens == sc.reader_prompt_tokens
            assert rt.reader_gen_tokens == sc.reader_gen_tokens
            assert rt.reader_elapsed_seconds == pytest.approx(sc.reader_elapsed_seconds)
            assert rt.full_pass == sc.full_pass
            assert rt.hidden_escape == sc.hidden_escape

    # Aggregate FLOPs ratio and call counts check.
    st_route = summarize_code_stratum(
        "all_unselected",
        routed,
        scratch,
        writer_params_b=1.54,
        reader_params_b=7.62,
    )
    assert st_route.writer_calls == len(items)
    assert st_route.gate_calls == len(items)
    assert st_route.reader_calls == n_vis_fail
    expected_flops = (
        1.54 * sum(o.writer_total_tokens for o in routed)
        + 7.62 * sum(o.reader_total_tokens for o in routed)
    ) / (7.62 * sum(o.reader_total_tokens for o in scratch))
    assert st_route.param_weighted_flops_ratio_vs_scratch == pytest.approx(expected_flops)

    # Breakeven penalty `lambda* = delta_passes / delta_escapes`.
    regime, lam = compute_escape_tradeoff(delta_passes=12, delta_escapes=4)
    assert regime is TradeoffRegime.MORE_PASSES_MORE_ESCAPES
    assert lam == pytest.approx(3.0)
    regime_dom, lam_dom = compute_escape_tradeoff(delta_passes=5, delta_escapes=-2)
    assert regime_dom is TradeoffRegime.DOMINATES
    assert lam_dom is None

    # Equal-budget lottery comparison runs cleanly and matches call fraction q = k / n.
    lot = compute_equal_budget_lottery_comparison(accept, scratch, routed)
    assert "calls" in lot and "reader_gen_tokens" in lot
    assert lot["calls"]["q_float"] == pytest.approx(n_vis_fail / len(items))

    # Misaligned task_ids fail loudly.
    with pytest.raises(ValueError, match="Misaligned task_id"):
        compute_paired_code_stats(list(reversed(routed)), scratch)


def test_end_to_end_l1_fake_smoke_stratum_additivity_cache_and_local_json(tmp_path: Path) -> None:
    """L1 `--model fake` end-to-end smoke checks stratum additivity, cache reuse, and local JSON task loading."""
    cache_dir = tmp_path / "cache"
    out_json = tmp_path / "exp083_smoke.json"
    out_md = tmp_path / "exp083_smoke.md"

    args = parse_args(
        [
            "--model",
            "fake",
            "--n-tasks",
            "32",
            "--sandbox-workers",
            "4",
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(out_json),
            "--report",
            str(out_md),
        ]
    )
    payload = run_exp083(args)
    assert out_json.exists() and out_md.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["exp_id"] == "EXP-083"
    assert loaded["arms"] == [a.value for a in ORDERED_ARMS]
    assert loaded["writer_source"]["filtered_on_reference"] is False
    assert loaded["writer_source"]["loaded_from_cache"] is False

    pool = loaded["pool_composition"]
    assert pool["n"] == 32
    assert pool["valid"] + pool["visible_fail"] + pool["hidden_escape"] == 32
    assert pool["valid"] > 0 and pool["visible_fail"] > 0 and pool["hidden_escape"] > 0

    reader_res = loaded["readers"]["fake"]
    assert reader_res["backend"] == BackendKind.FAKE.value
    for arm in ORDERED_ARMS:
        st = reader_res["arms"][arm.value]["strata"]
        all_s = st["all_unselected"]
        v_s = st[DraftBucket.VALID.value]
        vf_s = st[DraftBucket.VISIBLE_FAIL.value]
        he_s = st[DraftBucket.HIDDEN_ESCAPE.value]
        assert v_s["n"] + vf_s["n"] + he_s["n"] == all_s["n"] == 32
        assert (
            v_s["full_pass_count"] + vf_s["full_pass_count"] + he_s["full_pass_count"]
            == all_s["full_pass_count"]
        )
        assert (
            v_s["hidden_escape_count"] + vf_s["hidden_escape_count"] + he_s["hidden_escape_count"]
            == all_s["hidden_escape_count"]
        )
        assert (
            v_s["vs_scratch"]["net_count"]
            + vf_s["vs_scratch"]["net_count"]
            + he_s["vs_scratch"]["net_count"]
            == all_s["vs_scratch"]["net_count"]
        )

    # Re-running with same cache_dir reuses cached writer drafts deterministically.
    out_json2 = tmp_path / "exp083_smoke2.json"
    args2 = parse_args(
        [
            "--model",
            "fake",
            "--n-tasks",
            "32",
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(out_json2),
        ]
    )
    payload2 = run_exp083(args2)
    assert payload2["writer_source"]["loaded_from_cache"] is True
    assert (
        payload2["readers"]["fake"]["arms"]["draft_checker"]["full_pass_bits"]
        == payload["readers"]["fake"]["arms"]["draft_checker"]["full_pass_bits"]
    )

    # Verify local JSONL loader parses standard MBPP rows cleanly.
    mbpp_local = tmp_path / "mini_mbpp.jsonl"
    sample_rows = [
        {
            "task_id": 501,
            "prompt": "Write a function to double a number.",
            "code": "def dbl(n):\n    return 2 * n\n",
            "test_imports": [],
            "test_list": ["assert dbl(2) == 4", "assert dbl(0) == 0", "assert dbl(-3) == -6"],
        },
        {
            "task_id": 502,
            "text": "Write a function to square a number.",
            "code": "def sq(n):\n    return n * n\n",
            "test_setup_code": "",
            "test_list": ["assert sq(3) == 9", "assert sq(0) == 0", "assert sq(-4) == 16"],
        },
    ]
    mbpp_local.write_text("\n".join(json.dumps(r) for r in sample_rows), encoding="utf-8")
    loaded_tasks, meta_local = load_code_tasks(
        task_source=TaskSource.LOCAL_JSON,
        tasks_path=mbpp_local,
        n_tasks=2,
        verify_reference=True,
    )
    assert len(loaded_tasks) == 2
    assert [t.task_id for t in loaded_tasks] == [501, 502]
    assert meta_local["tasks_skipped_bad_ref"] == 0
