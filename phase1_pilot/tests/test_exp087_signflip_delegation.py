"""Behavioral tests for EXP-087 Sign-Flip Law of Permission-to-Defer Verification."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp087_signflip_delegation import (
    ALLOWED_STATUS_LINES,
    BackendKind,
    CheckStatus,
    GradedBucket,
    GradedOutcome,
    ORDERED_ARMS,
    READER_PROMPT_ARMS,
    STATUS_LINES,
    SignFlipArm,
    SignFlipPrompt,
    TaskSource,
    aggregate_signflip_law,
    assert_no_hidden_leakage,
    build_accept_draft_outcomes_at_k,
    build_route_draft_self_outcomes_at_k,
    build_signflip_prompt,
    compute_equal_budget_lottery_at_k,
    compute_pareto_frontier,
    compute_signflip_law_cell,
    generate_or_load_unselected_drafts,
    generate_synthetic_graded_tasks,
    load_graded_code_tasks,
    parse_args,
    run_exp087,
    run_graded_sandbox,
    summarize_graded_stratum,
)


def test_graded_sandbox_nesting_evalplus_oracle_and_decoupled_timeout() -> None:
    """Unified `python3 -I` sandbox preserves nested `pass_k`, catches EvalPlus escapes, and decouples timeouts."""
    vis = (
        "assert f(1) == 2",
        "assert f(2) == 3",
        "assert f(3) == 4",
    )
    evalplus_code = (
        "for x in (0, -1, 10):\n"
        "    assert f(x) == x + 1\n"
    )

    # 1. Valid noisy code passes k=1,2,3 and EvalPlus hidden oracle despite hostile stdout print.
    noisy_ok = "def f(x):\n    print('__EXP087_SANDBOX_JSON__:corrupt')\n    return x + 1\n"
    res_ok = run_graded_sandbox(
        noisy_ok,
        setup_code="",
        visible_assertions=vis,
        k_levels=(1, 2, 3),
        hidden_assertions=(),
        evalplus_hidden_code=evalplus_code,
        timeout_s=2.0,
    )
    assert res_ok.pass_by_k == {1: True, 2: True, 3: True}
    assert res_ok.full_pass is True
    assert res_ok.hidden_escape_by_k == {1: False, 2: False, 3: False}
    assert res_ok.gate_elapsed_by_k[1] <= res_ok.gate_elapsed_by_k[2] + 1e-6
    assert res_ok.gate_elapsed_by_k[2] <= res_ok.gate_elapsed_by_k[3] + 1e-6

    # 2. Code passing k=1,2,3 but failing EvalPlus hidden oracle -> hidden_escape at all k=1,2,3.
    esc_k3 = "def f(x):\n    return x + 1 if x in (1, 2, 3) else 999\n"
    res_e3 = run_graded_sandbox(
        esc_k3,
        setup_code="",
        visible_assertions=vis,
        k_levels=(1, 2, 3),
        hidden_assertions=(),
        evalplus_hidden_code=evalplus_code,
        timeout_s=2.0,
    )
    assert res_e3.pass_by_k == {1: True, 2: True, 3: True}
    assert res_e3.full_pass is False
    assert res_e3.hidden_escape_by_k == {1: True, 2: True, 3: True}

    # 3. Code passing k=1,2 but failing assert_2 -> escapes k=1,2, caught at k=3!
    esc_k2 = "def f(x):\n    return x + 1 if x in (1, 2) else 0\n"
    res_e2 = run_graded_sandbox(
        esc_k2,
        setup_code="",
        visible_assertions=vis,
        k_levels=(1, 2, 3),
        hidden_assertions=(),
        evalplus_hidden_code=evalplus_code,
        timeout_s=2.0,
    )
    assert res_e2.pass_by_k == {1: True, 2: True, 3: False}
    assert res_e2.full_pass is False
    assert res_e2.hidden_escape_by_k == {1: True, 2: True, 3: False}

    # 4. Decoupled timeout: passes assert_0 (k=1), hangs on assert_1 (k=2) -> pass_1 MUST remain True!
    hang_k2 = "def f(x):\n    if x == 1:\n        return 2\n    while True:\n        pass\n"
    t0 = time.monotonic()
    res_tmo = run_graded_sandbox(
        hang_k2,
        setup_code="",
        visible_assertions=vis,
        k_levels=(1, 2, 3),
        hidden_assertions=(),
        evalplus_hidden_code=evalplus_code,
        timeout_s=0.4,
    )
    assert (time.monotonic() - t0) < 2.0
    assert res_tmo.timed_out is True
    assert res_tmo.pass_by_k == {1: True, 2: False, 3: False}
    assert res_tmo.full_pass is False
    assert res_tmo.hidden_escape_by_k == {1: True, 2: False, 3: False}


def test_prompt_byte_identity_across_k_and_zero_hidden_leakage() -> None:
    """Prompt wording is 100% byte-identical across k=1,2,3 and strictly zero-leakage with negative guards."""
    tasks = generate_synthetic_graded_tasks(n_tasks=12, seed=2087)
    items, meta = generate_or_load_unselected_drafts(
        tasks,
        k_levels=(1, 2, 3),
        writer_model_id="fake",
        backend_kind=BackendKind.FAKE,
        sandbox_workers=4,
    )
    assert meta["filtered_on_reference"] is False

    for item in items:
        for arm in READER_PROMPT_ARMS:
            prompts_by_k = {
                k: build_signflip_prompt(item.to_prompt_input(k), arm) for k in (1, 2, 3)
            }
            for k, pr in prompts_by_k.items():
                assert_no_hidden_leakage(pr, item)
                assert not re.search(r"\d", pr.scaffold_text)
                assert not re.search(r"\d", pr.status_line)
                # Visible assertions assert_0..k-1 MUST appear; assert_k..end MUST NOT appear!
                for vis_a in item.task.visible_tests_for_k(k):
                    assert vis_a in pr.user
                for hid_a in item.task.hidden_assertions_for_k(k):
                    assert hid_a not in pr.full_text()

            # 100% BYTE-IDENTICAL system & final_instruction across k=1,2,3!
            assert len({p.system for p in prompts_by_k.values()}) == 1
            assert len({p.final_instruction for p in prompts_by_k.values()}) == 1
            # For fixed arms without status change (solve_scratch, bare_draft), scaffold is 100% identical across k.
            if arm in (SignFlipArm.SOLVE_SCRATCH, SignFlipArm.BARE_DRAFT):
                assert len({p.scaffold_text for p in prompts_by_k.values()}) == 1

        # At every k, `bare_draft` vs `clean_pass_fail` share byte-identical neutral scaffold (barring status_line),
        # and `clean_pass_fail` vs `perm_pass_fail` share byte-identical `Automated check: PASS./FAIL.` status_line!
        for k in (1, 2, 3):
            p_bare = build_signflip_prompt(item.to_prompt_input(k), SignFlipArm.BARE_DRAFT)
            p_clean = build_signflip_prompt(item.to_prompt_input(k), SignFlipArm.CLEAN_PASS_FAIL)
            p_perm = build_signflip_prompt(item.to_prompt_input(k), SignFlipArm.PERM_PASS_FAIL)
            assert p_bare.system == p_clean.system
            assert p_bare.final_instruction == p_clean.final_instruction
            stripped_clean = p_clean.scaffold_text.replace(f"\n\n{p_clean.status_line}\n\n", "\n\n")
            assert stripped_clean == p_bare.scaffold_text
            assert p_clean.status_line == p_perm.status_line
            assert p_perm.status_line in ALLOWED_STATUS_LINES
            assert "reuse the draft directly" in p_perm.system
            assert "reuse the draft" not in p_clean.system

    # Negative guards catch every leakage class loudly.
    sample = items[0]
    with pytest.raises(AssertionError, match="leaked hidden assertion"):
        assert_no_hidden_leakage(
            SignFlipPrompt(
                arm=SignFlipArm.BARE_DRAFT,
                task_id=sample.task_id,
                k=1,
                system="sys",
                user=f"spec\n{sample.task.visible_assertions[1]}",
                scaffold_text="sys",
                status_line="",
                final_instruction="go",
            ),
            sample,
        )

    with pytest.raises(AssertionError, match="EvalPlus hidden harness"):
        assert_no_hidden_leakage(
            SignFlipPrompt(
                arm=SignFlipArm.BARE_DRAFT,
                task_id=sample.task_id,
                k=3,
                system="sys",
                user="def assertion(out, exp, atol): pass",
                scaffold_text="sys",
                status_line="",
                final_instruction="go",
            ),
            sample,
        )

    with pytest.raises(AssertionError, match="traceback/exception marker"):
        assert_no_hidden_leakage(
            SignFlipPrompt(
                arm=SignFlipArm.PERM_PASS_FAIL,
                task_id=sample.task_id,
                k=1,
                system="sys",
                user=STATUS_LINES[sample.draft_sandbox.status_for_k(1)],
                scaffold_text="AssertionError",
                status_line=STATUS_LINES[sample.draft_sandbox.status_for_k(1)],
                final_instruction="go",
            ),
            sample,
        )

    with pytest.raises(AssertionError, match="contains digit"):
        assert_no_hidden_leakage(
            SignFlipPrompt(
                arm=SignFlipArm.CLEAN_PASS_FAIL,
                task_id=sample.task_id,
                k=2,
                system="sys",
                user="Automated check: PASS (2 tests).",
                scaffold_text="sys",
                status_line="Automated check: PASS (2 tests).",
                final_instruction="go",
            ),
            sample,
        )


def test_signflip_law_exact_math_pareto_frontier_and_route_accounting() -> None:
    """Verify exact Sign-Flip Law fit (r=1, MAE=0, sign flip), Pareto sets, and `route_draft_self_k` costs."""
    def _mk(tid: int, k: int, arm: SignFlipArm, draft_ok: bool, full_ok: bool, copied: bool, gen_tok: int) -> GradedOutcome:
        return GradedOutcome(
            task_id=tid,
            k=k,
            arm=arm,
            draft_status_k=CheckStatus.PASS,
            draft_bucket_k=GradedBucket.TRUE_PASS if draft_ok else GradedBucket.FALSE_PASS,
            draft_full_pass=draft_ok,
            extracted_code="def f(): return 1",
            extract_ok=True,
            syntax_ok=True,
            visible_pass_k=True,
            full_pass=full_ok,
            hidden_escape_k=(not full_ok),
            timed_out=False,
            truncated=False,
            copied_draft_ast=copied,
            used_writer=(arm is not SignFlipArm.SOLVE_SCRATCH),
            used_gate=(arm in (SignFlipArm.CLEAN_PASS_FAIL, SignFlipArm.PERM_PASS_FAIL)),
            used_reader=True,
            writer_prompt_tokens=20 if arm is not SignFlipArm.SOLVE_SCRATCH else 0,
            writer_gen_tokens=15 if arm is not SignFlipArm.SOLVE_SCRATCH else 0,
            reader_prompt_tokens=60,
            reader_gen_tokens=gen_tok,
            writer_elapsed_seconds=0.01,
            gate_elapsed_seconds=0.005,
            reader_elapsed_seconds=0.05,
        )

    # Construct 3 exact cells spanning negative -> zero -> positive (pi_k - s_k):
    # Cell 1 (k=1): pi=0.40, s=0.90 -> pi-s = -0.50; r_perm=1.0, r_bare=0.0 -> pred=-0.50, obs=-0.50
    # Cell 2 (k=2): pi=0.70, s=0.70 -> pi-s =  0.00; r_perm=1.0, r_bare=0.0 -> pred= 0.00, obs= 0.00
    # Cell 3 (k=3): pi=0.90, s=0.50 -> pi-s = +0.40; r_perm=1.0, r_bare=0.0 -> pred=+0.40, obs=+0.40
    specs = [(1, 4, 9), (2, 7, 7), (3, 9, 5)]
    cells = []
    for k, n_tp, n_solo in specs:
        sc = [_mk(i, k, SignFlipArm.SOLVE_SCRATCH, i < n_tp, i < n_solo, False, 100) for i in range(10)]
        ba = [_mk(i, k, SignFlipArm.BARE_DRAFT, i < n_tp, i < n_solo, False, 100) for i in range(10)]
        cl = [_mk(i, k, SignFlipArm.CLEAN_PASS_FAIL, i < n_tp, i < n_solo, False, 100) for i in range(10)]
        pe = [_mk(i, k, SignFlipArm.PERM_PASS_FAIL, i < n_tp, i < n_tp, True, 65) for i in range(10)]
        cells.append(
            compute_signflip_law_cell(
                reader="exact-reader",
                k=k,
                scratch_pass_k=sc,
                bare_pass_k=ba,
                clean_pass_k=cl,
                perm_pass_k=pe,
            )
        )

    agg = aggregate_signflip_law(cells)
    assert agg["perm_vs_bare"]["pearson_r"] == pytest.approx(1.0)
    assert agg["perm_vs_bare"]["mae"] == pytest.approx(0.0)
    assert agg["perm_vs_bare"]["sign_agreement_rate"] == pytest.approx(1.0)
    assert agg["regime_span"]["observed_sign_flip_across_zero"] is True
    assert agg["mean_perm_token_savings_vs_bare_on_pass_k"] == pytest.approx(0.35)

    # Verify 2D & 3D Pareto frontier separation when an arm saves FLOPs + ties acc but adds escapes.
    pf = compute_pareto_frontier(
        {
            "solve_scratch": {"param_weighted_flops_ratio_vs_scratch": 1.0, "full_pass_rate": 0.80, "hidden_escape_rate": 0.04},
            "route_draft_self": {"param_weighted_flops_ratio_vs_scratch": 0.55, "full_pass_rate": 0.80, "hidden_escape_rate": 0.09},
            "perm_pass_fail": {"param_weighted_flops_ratio_vs_scratch": 1.20, "full_pass_rate": 0.78, "hidden_escape_rate": 0.08},
        }
    )
    assert "route_draft_self" in pf["frontier_2d_flops_acc"]
    assert "solve_scratch" not in pf["frontier_2d_flops_acc"]  # dominated in 2D by cheaper equal-acc route
    assert "solve_scratch" in pf["frontier_3d_flops_acc_escapes"]  # undominated in 3D due to lower escapes!
    assert "route_draft_self" in pf["frontier_3d_flops_acc_escapes"]
    assert "perm_pass_fail" not in pf["frontier_3d_flops_acc_escapes"]

    # Verify `route_draft_self_k` exact writer + k-gate + reader accounting and lottery lambda*.
    tasks = generate_synthetic_graded_tasks(n_tasks=16, seed=2087)
    items, _ = generate_or_load_unselected_drafts(
        tasks, k_levels=(1, 2, 3), writer_model_id="fake", backend_kind=BackendKind.FAKE
    )
    sc_k2 = [
        GradedOutcome(
            task_id=it.task_id,
            k=2,
            arm=SignFlipArm.SOLVE_SCRATCH,
            draft_status_k=it.draft_sandbox.status_for_k(2),
            draft_bucket_k=it.draft_sandbox.bucket_for_k(2),
            draft_full_pass=it.draft_sandbox.full_pass,
            extracted_code=it.task.ref_code,
            extract_ok=True,
            syntax_ok=True,
            visible_pass_k=True,
            full_pass=True,
            hidden_escape_k=False,
            timed_out=False,
            truncated=False,
            copied_draft_ast=False,
            used_writer=False,
            used_gate=False,
            used_reader=True,
            writer_prompt_tokens=0,
            writer_gen_tokens=0,
            reader_prompt_tokens=80,
            reader_gen_tokens=40,
            writer_elapsed_seconds=0.0,
            gate_elapsed_seconds=0.0,
            reader_elapsed_seconds=0.2,
        )
        for it in items
    ]
    acc_k2 = build_accept_draft_outcomes_at_k(items, k=2)
    rt_k2 = build_route_draft_self_outcomes_at_k(items, sc_k2, k=2)
    st_rt = summarize_graded_stratum(
        "all_unselected", rt_k2, sc_k2, writer_params_b=1.54, reader_params_b=7.62
    )
    n_fail_2 = sum(not it.draft_sandbox.pass_by_k[2] for it in items)
    assert st_rt.writer_calls == 16
    assert st_rt.gate_calls == 16
    assert st_rt.reader_calls == n_fail_2
    assert st_rt.total_gate_seconds == pytest.approx(
        sum(it.draft_sandbox.gate_elapsed_by_k[2] for it in items)
    )
    lot = compute_equal_budget_lottery_at_k(acc_k2, sc_k2, rt_k2)
    assert lot["calls"]["q_float"] == pytest.approx(n_fail_2 / 16)


def test_structural_eligibility_loader_and_l1_fake_smoke_signflip() -> None:
    """Verify MBPP vs MBPP+ structural eligibility filtering AND full L1 `--model fake` Sign-Flip Law smoke."""
    tmp_root = Path("/dev/shm/test_exp087_smoke")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Local JSONL with 3-test standard MBPP rows: eligible for k=(1,2), INELIGIBLE for k=(1,2,3)!
        std_mbpp = tmp_root / "std_mbpp.jsonl"
        std_rows = [
            {
                "task_id": 101,
                "prompt": "Double n.",
                "code": "def dbl(n):\n    return 2 * n\n",
                "test_list": ["assert dbl(1) == 2", "assert dbl(2) == 4", "assert dbl(3) == 6"],
            },
            {
                "task_id": 102,
                "prompt": "Square n.",
                "code": "def sq(n):\n    return n * n\n",
                "test_list": ["assert sq(2) == 4", "assert sq(3) == 9", "assert sq(4) == 16"],
            },
        ]
        std_mbpp.write_text("\n".join(json.dumps(r) for r in std_rows), encoding="utf-8")
        loaded_k12, meta_k12 = load_graded_code_tasks(
            task_source=TaskSource.LOCAL_JSON,
            tasks_path=std_mbpp,
            n_tasks=2,
            k_levels=(1, 2),
        )
        assert len(loaded_k12) == 2
        assert meta_k12["n_structurally_eligible"] == 2
        with pytest.raises(RuntimeError, match="no_held_out_hidden_test"):
            load_graded_code_tasks(
                task_source=TaskSource.LOCAL_JSON,
                tasks_path=std_mbpp,
                n_tasks=2,
                k_levels=(1, 2, 3),
            )

        # 2. Local JSONL in MBPP+ schema (3 `test_list` asserts + EvalPlus `test` harness): ELIGIBLE for k=(1,2,3)!
        plus_mbpp = tmp_root / "plus_mbpp.jsonl"
        plus_rows = [
            {**std_rows[0], "test": "assert dbl(0) == 0\nassert dbl(-5) == -10\n"},
            {**std_rows[1], "test": "assert sq(0) == 0\nassert sq(-5) == 25\n"},
        ]
        plus_mbpp.write_text("\n".join(json.dumps(r) for r in plus_rows), encoding="utf-8")
        loaded_plus, meta_plus = load_graded_code_tasks(
            task_source=TaskSource.LOCAL_JSON,
            tasks_path=plus_mbpp,
            n_tasks=2,
            k_levels=(1, 2, 3),
        )
        assert len(loaded_plus) == 2
        assert meta_plus["has_evalplus_hidden_count"] == 2

        # 3. Full L1 `--model fake` end-to-end smoke across 3 reader tiers x k=1,2,3 (`9` cells).
        cache_dir = tmp_root / "cache"
        out_json = tmp_root / "exp087_smoke.json"
        out_md = tmp_root / "exp087_smoke.md"
        args = parse_args(
            [
                "--model", "fake",
                "--n-tasks", "44",
                "--k-levels", "1", "2", "3",
                "--sandbox-workers", "8",
                "--cache-dir", str(cache_dir),
                "--output", str(out_json),
                "--report", str(out_md),
            ]
        )
        payload = run_exp087(args)
        assert out_json.exists() and out_md.exists()
        assert payload["exp_id"] == "EXP-087"
        assert payload["writer_source"]["filtered_on_reference"] is False
        assert payload["kill_triggers"]["any_triggered"] is False

        # Strict monotonic pi_1 < pi_2 < pi_3 on real python3 -I sandbox!
        pool = payload["pool_composition"]
        pi1 = pool["by_k"]["1"]["pi_k"]
        pi2 = pool["by_k"]["2"]["pi_k"]
        pi3 = pool["by_k"]["3"]["pi_k"]
        assert pool["monotonic_pi_non_decreasing"] is True
        assert pi1 < pi2 < pi3

        # Sign-Flip Law fit across all 9 (reader, k) cells!
        law = payload["signflip_law_pooled"]
        assert law["n_cells"] == 9
        assert law["perm_vs_bare"]["pearson_r"] is not None
        assert law["perm_vs_bare"]["pearson_r"] > 0.70
        assert law["perm_vs_bare"]["mae"] < 0.08
        assert law["regime_span"]["observed_sign_flip_across_zero"] is True
        assert law["mean_perm_token_savings_vs_bare_on_pass_k"] > 0.0

        # Stratum additivity at every (reader, k, arm).
        for rdata in payload["readers"].values():
            for ks in ("1", "2", "3"):
                for arm in ORDERED_ARMS:
                    st = rdata["by_k"][ks]["arms"][arm.value]["strata"]
                    assert st["pass_k"]["n"] + st["fail_k"]["n"] == st["all_unselected"]["n"] == 44
                    assert (
                        st["true_pass"]["n"] + st["false_pass"]["n"] + st["true_fail"]["n"]
                        == st["all_unselected"]["n"]
                    )

        # Deterministic cache reuse on second run.
        payload2 = run_exp087(args)
        assert payload2["writer_source"]["loaded_from_cache"] is True
        assert (
            payload2["readers"]["fake-mid"]["by_k"]["2"]["arms"]["perm_pass_fail"]["full_pass_bits"]
            == payload["readers"]["fake-mid"]["by_k"]["2"]["arms"]["perm_pass_fail"]["full_pass_bits"]
        )
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
