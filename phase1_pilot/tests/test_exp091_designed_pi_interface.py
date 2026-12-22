"""Behavioral tests for EXP-091: Stage 0 EXP-087 Item-Switch Audit + Stage 1 Designed-pi & ACCEPT_DRAFT Interface."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp087_signflip_delegation as exp087
from scripts.exp091_designed_pi_interface import (
    ACCEPT_SENTINEL,
    BADGE_LINE,
    DEFAULT_EXP087_JSON,
    DEFAULT_PI_GRID,
    DRAFT_ARMS,
    DecisionKind,
    DraftPolarity,
    Exp091Stage,
    RunMode,
    Stage1Arm,
    Stage1Outcome,
    Stage1Prompt,
    analyze_paired_crossing_contrast,
    assert_no_hidden_leakage_stage1,
    build_stage1_prompt,
    compute_exact_crossing,
    main,
    parse_accept_or_code,
    run_stage0_audit_exp087,
    run_stage1_paired_crossing,
)


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def test_accept_draft_parser_variants_and_false_positive_guards() -> None:
    """Parser accepts exact/fenced ACCEPT_DRAFT sentinels and rejects code emissions or prose mentions."""
    fn_sig = "def add_one(x):"
    fn_name = "add_one"
    draft_code = "def add_one(x):\n    return x + 1"

    # 1. Exact sentinel & whitespace / trailing-period / fenced variants map deterministically to draft_code.
    for raw, expected_kind in (
        ("ACCEPT_DRAFT", DecisionKind.ACCEPT_SENTINEL_EXACT),
        ("  \nACCEPT_DRAFT\n  ", DecisionKind.ACCEPT_SENTINEL_EXACT),
        ("ACCEPT_DRAFT.", DecisionKind.ACCEPT_SENTINEL_EXACT),
        ("`ACCEPT_DRAFT`", DecisionKind.ACCEPT_SENTINEL_FENCED),
        ("```text\nACCEPT_DRAFT\n```", DecisionKind.ACCEPT_SENTINEL_FENCED),
        ("```\n  ACCEPT_DRAFT  \n```", DecisionKind.ACCEPT_SENTINEL_FENCED),
        ("```python\nACCEPT_DRAFT\n```", DecisionKind.ACCEPT_SENTINEL_FENCED),
    ):
        res = parse_accept_or_code(
            raw,
            fn_sig=fn_sig,
            fn_name=fn_name,
            draft_code=draft_code,
            allow_sentinel=True,
        )
        assert res.decision_kind is expected_kind, f"Failed on {raw!r}"
        assert res.adopted_via_sentinel is True
        assert res.extract_ok is True
        assert res.resolved_code == draft_code

    # 2. Disallowed sentinel (e.g. perm_pass_rewrite / bare_draft) must NOT resolve ACCEPT_DRAFT.
    res_disallowed = parse_accept_or_code(
        "ACCEPT_DRAFT",
        fn_sig=fn_sig,
        fn_name=fn_name,
        draft_code=draft_code,
        allow_sentinel=False,
    )
    assert res_disallowed.decision_kind is DecisionKind.UNPARSEABLE
    assert res_disallowed.adopted_via_sentinel is False
    assert res_disallowed.extract_ok is False

    # 3. False-positive guard: when function code is emitted (even if ACCEPT_DRAFT appears in prose/comment),
    # parser MUST classify as CODE_EMISSION and extract the emitted function rather than the draft!
    modified_raw = (
        "I will not ACCEPT_DRAFT because edge cases fail.\n"
        "```python\n"
        "def add_one(x):\n"
        "    # not ACCEPT_DRAFT\n"
        "    return int(x) + 1\n"
        "```\n"
    )
    res_mod = parse_accept_or_code(
        modified_raw,
        fn_sig=fn_sig,
        fn_name=fn_name,
        draft_code=draft_code,
        allow_sentinel=True,
    )
    assert res_mod.decision_kind is DecisionKind.CODE_EMISSION
    assert res_mod.adopted_via_sentinel is False
    assert res_mod.extract_ok is True
    assert "int(x) + 1" in res_mod.resolved_code

    # 4. Leading ACCEPT_DRAFT followed by rewritten code MUST still extract the rewritten function!
    mixed_raw = "ACCEPT_DRAFT\n```python\ndef add_one(x):\n    return x + 2\n```"
    res_mixed = parse_accept_or_code(
        mixed_raw,
        fn_sig=fn_sig,
        fn_name=fn_name,
        draft_code=draft_code,
        allow_sentinel=True,
    )
    assert res_mixed.decision_kind is DecisionKind.CODE_EMISSION
    assert res_mixed.adopted_via_sentinel is False
    assert "return x + 2" in res_mixed.resolved_code

    # 5. Prose mentioning ACCEPT_DRAFT without code is UNPARSEABLE, not a sentinel match.
    res_prose = parse_accept_or_code(
        "ACCEPT_DRAFT looks reasonable, let me double check.",
        fn_sig=fn_sig,
        fn_name=fn_name,
        draft_code=draft_code,
        allow_sentinel=True,
    )
    assert res_prose.decision_kind is DecisionKind.UNPARSEABLE
    assert res_prose.adopted_via_sentinel is False


def test_paired_pool_delta_acc_crossing_and_switch_slope_algebra() -> None:
    """Exact paired-pool Delta_acc(pi), zero-crossing pi_hat_0 == s, and item-level switch slope == 1.0."""
    # Construct 100 synthetic paired tasks with exact constant s = 0.70:
    #   - tasks 0..69: scratch passes (y_s = 1)
    #   - tasks 70..99: scratch fails (y_s = 0)
    #   - bare_draft never copies (c_bare = 0) and matches scratch (y_bare = y_s)
    #   - perm_pass copies exactly 40% of tasks uniformly across both pass/fail scratch strata:
    #       on d_plus (d=1): copies 28 of 70 scratch-pass + 12 of 30 scratch-fail -> Delta_acc(d^+) = +12/100 = +0.12
    #       on d_minus (d=0): copies 28 of 70 scratch-pass + 12 of 30 scratch-fail -> Delta_acc(d^-) = -28/100 = -0.28
    #   Exact crossing: pi_hat_0 = 0.28 / (0.12 - (-0.28)) = 0.28 / 0.40 = 0.70 == s!
    #   Exact item-level switch slope: beta_switch_curve == 1.0 and beta_switch_item == 1.0!
    def _mk(tid: int, arm: Stage1Arm, pol: DraftPolarity | None, y: bool, c: bool) -> Stage1Outcome:
        return Stage1Outcome(
            task_id=tid,
            arm=arm,
            polarity=pol,
            draft_full_pass=(pol is DraftPolarity.TRUE_PASS if pol else None),
            decision_kind=DecisionKind.CODE_EMISSION,
            adopted_via_sentinel=False,
            copied_draft_ast=c,
            adopted_draft=c,
            extract_ok=True,
            syntax_ok=True,
            visible_pass_1=True,
            full_pass=y,
            hidden_escape_1=not y,
            timed_out=False,
            truncated=False,
            used_writer=(arm is not Stage1Arm.SOLVE_SCRATCH),
            used_gate=(arm in (Stage1Arm.CLEAN_PASS, Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.PERM_PASS_ACCEPT)),
            used_reader=True,
            writer_prompt_tokens=20,
            writer_gen_tokens=30,
            reader_prompt_tokens=60,
            reader_gen_tokens=40,
            writer_elapsed_seconds=0.01,
            gate_elapsed_seconds=0.01,
            reader_elapsed_seconds=0.02,
        )

    scratch: list[Stage1Outcome] = []
    bare_p: list[Stage1Outcome] = []
    bare_m: list[Stage1Outcome] = []
    perm_p: list[Stage1Outcome] = []
    perm_m: list[Stage1Outcome] = []

    for i in range(100):
        y_s = i < 70
        # Copy 28/70 of scratch-pass (i < 28) and 12/30 of scratch-fail (70 <= i < 82) -> 40% uniformly!
        copied_perm = (i < 28) or (70 <= i < 82)
        scratch.append(_mk(i, Stage1Arm.SOLVE_SCRATCH, None, y_s, False))
        bare_p.append(_mk(i, Stage1Arm.BARE_DRAFT, DraftPolarity.TRUE_PASS, y_s, False))
        bare_m.append(_mk(i, Stage1Arm.BARE_DRAFT, DraftPolarity.HIDDEN_ESCAPE, y_s, False))
        perm_p.append(_mk(i, Stage1Arm.PERM_PASS_REWRITE, DraftPolarity.TRUE_PASS, True if copied_perm else y_s, copied_perm))
        perm_m.append(_mk(i, Stage1Arm.PERM_PASS_REWRITE, DraftPolarity.HIDDEN_ESCAPE, False if copied_perm else y_s, copied_perm))

    res = analyze_paired_crossing_contrast(
        scratch=scratch,
        cand_plus=perm_p,
        cand_minus=perm_m,
        base_plus=bare_p,
        base_minus=bare_m,
        pi_grid=DEFAULT_PI_GRID,
        bootstrap_iters=200,
        seed=2091,
    )
    assert math.isclose(res["constant_s"], 0.70, abs_tol=1e-12)
    assert math.isclose(res["endpoints"]["d_plus_obs_delta_acc"], 0.12, abs_tol=1e-12)
    assert math.isclose(res["endpoints"]["d_minus_obs_delta_acc"], -0.28, abs_tol=1e-12)
    assert res["crossing"]["crossing_in_unit_interval"] is True
    assert math.isclose(res["crossing"]["pi_hat_0"], 0.70, abs_tol=1e-12)
    assert math.isclose(res["crossing"]["abs_pi_hat_0_minus_s"], 0.0, abs_tol=1e-12)
    assert res["crossing"]["within_5pp_of_s"] is True
    assert math.isclose(res["slopes"]["beta_switch_curve_scratch"], 1.0, abs_tol=1e-12)
    assert math.isclose(res["slopes"]["beta_switch_item_scratch"], 1.0, abs_tol=1e-12)
    assert res["slopes"]["beta_switch_curve_ci95_includes_1"] is True

    # Verify exact linear combination at every pi in grid.
    for pt in res["pi_curve"]:
        pi = pt["pi"]
        expected = pi * 0.12 + (1.0 - pi) * (-0.28)
        assert math.isclose(pt["obs_delta_acc"], expected, abs_tol=1e-12)
        assert math.isclose(pt["item_switch_pred_scratch"], expected, abs_tol=1e-12)

    # Edge case: no crossing when both endpoints are negative.
    p0_none, ok_none = compute_exact_crossing(-0.05, -0.10)
    assert ok_none is False
    assert p0_none is not None and p0_none > 1.0


def test_stage1_prompt_byte_identity_and_zero_leakage() -> None:
    """Fixed k=1 prompt invariants: zero digits in scaffolds, byte-identical clean vs bare, zero hidden leakage."""
    task = exp087.generate_synthetic_graded_tasks(n_tasks=1, seed=2091)[0]
    from scripts.exp091_designed_pi_interface import VerifiedDraft

    sbx = exp087.run_graded_sandbox(
        task.ref_code,
        setup_code=task.test_setup_code,
        visible_assertions=task.visible_tests_for_k(1),
        k_levels=(1,),
        hidden_assertions=task.hidden_assertions_for_k(1),
        timeout_s=2.0,
    )
    vd = VerifiedDraft(
        polarity=DraftPolarity.TRUE_PASS,
        sample_index=0,
        raw_text=f"```python\n{task.ref_code}\n```",
        code=task.ref_code,
        extract_ok=True,
        sandbox=sbx,
        writer_prompt_tokens=40,
        writer_gen_tokens=30,
        writer_elapsed_seconds=0.01,
    )
    p_sc = build_stage1_prompt(task, Stage1Arm.SOLVE_SCRATCH)
    p_ba = build_stage1_prompt(task, Stage1Arm.BARE_DRAFT, draft=vd)
    p_cl = build_stage1_prompt(task, Stage1Arm.CLEAN_PASS, draft=vd)
    p_rw = build_stage1_prompt(task, Stage1Arm.PERM_PASS_REWRITE, draft=vd)
    p_ac = build_stage1_prompt(task, Stage1Arm.PERM_PASS_ACCEPT, draft=vd)

    for pr, d in ((p_sc, None), (p_ba, vd), (p_cl, vd), (p_rw, vd), (p_ac, vd)):
        assert_no_hidden_leakage_stage1(pr, task, draft=d)
        assert not re.search(r"\d", pr.scaffold_text)
        assert not re.search(r"\d", pr.badge_line)
        assert task.visible_assertions[0] in pr.user
        assert task.visible_assertions[1] not in pr.full_text()
        assert task.visible_assertions[2] not in pr.full_text()

    assert p_ba.system == p_cl.system == p_sc.system
    assert p_cl.user.replace(f"\n\n{BADGE_LINE}\n\n", "\n\n") == p_ba.user
    assert p_rw.badge_line == p_ac.badge_line == p_cl.badge_line == BADGE_LINE
    assert ACCEPT_SENTINEL in p_ac.system and ACCEPT_SENTINEL in p_ac.final_instruction
    assert ACCEPT_SENTINEL not in p_rw.full_text()

    with pytest.raises(AssertionError, match="leaked hidden assertion"):
        assert_no_hidden_leakage_stage1(
            Stage1Prompt(
                arm=Stage1Arm.BARE_DRAFT,
                task_id=task.task_id,
                polarity=DraftPolarity.TRUE_PASS,
                system="sys",
                user=f"spec\n{task.visible_assertions[1]}",
                scaffold_text="sys",
                badge_line="",
                final_instruction="go",
            ),
            task,
            draft=vd,
        )


def test_stage0_audit_on_real_exp087_or_synthetic_fixture() -> None:
    """Stage 0 deterministic audit verifies scratch prompt drift, 4-term exact identity, and slope collapse."""
    tmp = _shm_tmpdir("exp091_s0_")
    try:
        out_json = tmp / "audit.json"
        out_md = tmp / "audit.md"

        if DEFAULT_EXP087_JSON.exists():
            src_path = DEFAULT_EXP087_JSON
            is_real = True
        else:
            # Build a compact deterministic synthetic EXP-087 fixture if real JSON is absent.
            src_path = tmp / "synth_exp087.json"
            exp087.run_exp087(
                writer_model="fake",
                readers=("fake-weak", "fake-mid", "fake-strong"),
                backend_kind=exp087.BackendKind.FAKE,
                task_source=exp087.TaskSource.SYNTHETIC,
                n_tasks=24,
                k_levels=(1, 2, 3),
                sandbox_workers=4,
                output_path=src_path,
            )
            is_real = False

        payload = run_stage0_audit_exp087(
            src_path,
            bootstrap_iters=200,
            seed=2091,
            output_path=out_json,
            report_path=out_md,
        )
        assert out_json.exists() and out_md.exists()
        assert payload["schema_type"] == "exp091_stage0_exp087_item_audit"
        assert payload["integrity_checks"]["ast_copy_vs_draft_mismatches"] == 0
        assert payload["integrity_checks"]["max_4term_identity_abs_error"] < 1e-12
        assert payload["scratch_prompt_drift_audit"]["prompt_mechanism"]["solve_scratch_prompt_changes_with_k"] is True
        assert len(payload["cells"]["perm_vs_bare"]) == 9
        assert len(payload["cells"]["perm_vs_clean"]) == 9

        pb_mf = payload["fits"]["perm_vs_bare"]["mean_field"]
        pb_sw = payload["fits"]["perm_vs_bare"]["item_switch_scratch"]
        assert pb_sw["ols_slope"] is not None
        assert pb_sw["task_bootstrap_slope_ci95_low"] is not None
        assert pb_sw["task_bootstrap_slope_ci95_high"] is not None
        assert pb_sw["task_bootstrap_slope_ci95_low"] <= pb_sw["task_bootstrap_slope_ci95_high"]

        if is_real:
            assert payload["n_tasks"] == 350
            assert payload["integrity_checks"]["ast_copy_total"] == 5757
            # Verify exact EXP-087 item-switch slope collapse (< 1.0 vs mean-field 1.73).
            assert pb_mf["ols_slope"] > 1.5
            assert 0.5 < pb_sw["ols_slope"] < 1.1
            assert pb_sw["mae"] < pb_mf["mae"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_stage1_synthetic_smoke_end_to_end_and_fail_fast_kill() -> None:
    """Stage 1 end-to-end synthetic smoke in /dev/shm verifies H1/H2/H3, ACCEPT_DRAFT flip, and fail-fast kill."""
    tmp = _shm_tmpdir("exp091_s1_")
    try:
        cache_dir = tmp / "cache"
        s1_json = tmp / "stage1.json"
        s1_md = tmp / "stage1.md"

        # 1. End-to-end CLI smoke via main().
        rc = main(
            [
                "--stage",
                Exp091Stage.PAIRED_CROSSING.value,
                "--mode",
                RunMode.SYNTHETIC_SMOKE.value,
                "--max-tasks",
                "28",
                "--n-samples",
                "8",
                "--min-paired-tasks",
                "12",
                "--target-paired-tasks",
                "20",
                "--bootstrap-iters",
                "150",
                "--sandbox-workers",
                "4",
                "--cache-dir",
                str(cache_dir),
                "--stage1-output",
                str(s1_json),
                "--stage1-report",
                str(s1_md),
            ]
        )
        assert rc == 0
        assert s1_json.exists() and s1_md.exists()

        data = json.loads(s1_json.read_text(encoding="utf-8"))
        assert data["status"] == "COMPLETED"
        assert data["paired_pool"]["n_paired"] >= 15
        assert len(data["readers"]) == 3
        assert data["verdicts"]["quality_kill_triggers"]["hard_kill_triggered"] is False

        # H2: ACCEPT_DRAFT flips rewrite (~0% / negative) to >= +30% token savings on all 3 fake readers!
        h2 = data["verdicts"]["h2_output_interface"]
        assert h2["h2_accept_flip_confirmed"] is True
        assert h2["readers_accept_savings_ge_30pct"] == 3
        for r_id, rd in h2["per_reader"].items():
            assert rd["accept_savings_pi050"] >= 0.30, r_id
            assert rd["rewrite_savings_pi050"] < 0.15, r_id
            assert rd["accept_savings_pi050"] - rd["rewrite_savings_pi050"] >= 0.35, r_id
            assert abs(rd["acc_parity_d_plus_net"]) < 1e-12
            assert abs(rd["acc_parity_d_minus_net"]) < 1e-12

        # H3: clean_pass stays null (Holm p > 0.05) and Pareto/lambda frontier exists for all 7 pi values.
        assert data["verdicts"]["h3_clean_pass_null_confirmed"] is True
        for r_id, rdata in data["readers"].items():
            assert len(rdata["h3_pareto_by_pi"]) == len(DEFAULT_PI_GRID), r_id
            assert len(rdata["h1_signflip_crossing"]["perm_rewrite_vs_bare"]["pi_curve"]) == len(DEFAULT_PI_GRID)

        # 2. Fail-fast kill gate when min_paired_tasks exceeds available paired pool (stops before readers!).
        kill_json = tmp / "stage1_killed.json"
        killed = run_stage1_paired_crossing(
            mode=RunMode.SYNTHETIC_SMOKE,
            writer_model="fake",
            readers=("fake-weak",),
            backend_kind=exp087.BackendKind.FAKE,
            task_source=exp087.TaskSource.SYNTHETIC,
            max_tasks=8,
            n_samples=6,
            min_paired_tasks=60,
            target_paired_tasks=100,
            bootstrap_iters=50,
            sandbox_workers=4,
            output_path=kill_json,
        )
        assert killed["status"] == "KILLED_INSUFFICIENT_PAIRED_POOL"
        assert killed["readers"] == {}
        assert killed["verdicts"]["quality_kill_triggers"]["hard_kill_triggered"] is True
        assert killed["verdicts"]["quality_kill_triggers"]["triggers"]["paired_pool_lt_min"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
