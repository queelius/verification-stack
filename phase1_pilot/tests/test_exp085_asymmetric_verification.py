"""Behavioral tests for EXP-085 controlled asymmetric verification reporting."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp085_asymmetric_verification import (
    ALL_STRATA,
    BackendKind,
    CLEAN_DRAFT_CELLS,
    CLEAN_STATUS_LINES,
    DomainKind,
    GATE_USING_POLICIES,
    Gsm8kSource,
    MessageCell,
    ORDERED_CELLS,
    ORDERED_POLICIES,
    PolicyArm,
    UnifiedItem,
    UnifiedOutcome,
    UnifiedPrompt,
    VerificationStatus,
    VerificationStratum,
    WRITER_USING_POLICIES,
    assert_no_prompt_leakage,
    build_unified_prompt,
    check_math_note_strict_no_leak,
    classify_stratum,
    clean_status_line,
    compose_policy_outcomes,
    compute_paired_contrast,
    compute_reliance_law_summary,
    compute_template_clustered_contrast,
    decimals_equal,
    evaluate_three_part_win_rule,
    extract_answer_decimal,
    holm_adjust_pvalues,
    load_code_mbpp_items,
    load_math_gsm8k_items,
    load_math_templated_items,
    parse_args,
    parse_terminal_math_answer,
    policy_cell_for_status,
    run_exp085,
)


def test_strict_ast_checker_fixes_all_exp082_defects() -> None:
    """Verify all 8 verified EXP-082 parser/AST defects are cleanly fixed."""
    # 1. Valid multi-step math with $, %, commas, LaTeX, trailing units, and linked Final answer.
    valid_rich = (
        "Step 1: $1,200 \\times 2 = $2,400 dollars\n"
        "Step 2: 2,400 * 25% = 600\n"
        "Step 3: \\frac{600}{3} = 200\n"
        "Final answer: $200.00"
    )
    res_ok = check_math_note_strict_no_leak(valid_rich)
    assert res_ok.status is VerificationStatus.PASS
    assert res_ok.n_eq_lines_total == 3
    assert res_ok.n_eq_lines_parsed == 3
    assert res_ok.n_mismatches == 0
    assert res_ok.terminal_linked is True
    assert res_ok.terminal_answer == "200"

    # 2. Defect (i): unparseable equation line MUST NOT be silently skipped to emit PASS!
    partial_unparseable = (
        "Step 1: 3 apples + 2 apples = 5 apples\n"
        "Step 2: 5 * 2 = 10\n"
        "Final answer: 10"
    )
    res_part = check_math_note_strict_no_leak(partial_unparseable)
    assert res_part.status is VerificationStatus.UNCHECKED
    assert res_part.n_eq_lines_total == 2
    assert res_part.n_eq_lines_parsed == 1

    # 3. Defect (ii): missing terminal answer MUST NOT default `terminal_linked=True` -> UNCHECKED!
    no_terminal = "Step 1: 4 * 5 = 20\nStep 2: 20 + 3 = 23"
    res_noterm = check_math_note_strict_no_leak(no_terminal)
    assert res_noterm.status is VerificationStatus.UNCHECKED
    assert res_noterm.terminal_linked is False
    assert res_noterm.terminal_answer is None

    # 4. Disagreement between last step and terminal answer -> FAIL.
    unlinked = "Step 1: 4 * 5 = 20\nFinal answer: 25"
    res_unlinked = check_math_note_strict_no_leak(unlinked)
    assert res_unlinked.status is VerificationStatus.FAIL
    assert res_unlinked.terminal_linked is False

    # 5. Defect (iv): printed-decimal tolerance passes `10/3 = 3.33`, rejects `3.35` and `3`.
    rounded_ok = "Step 1: 10 / 3 = 3.33\nFinal answer: 3.33"
    rounded_bad = "Step 1: 10 / 3 = 3.35\nFinal answer: 3.35"
    trunc_bad = "Step 1: 10 / 3 = 3\nFinal answer: 3"
    assert check_math_note_strict_no_leak(rounded_ok).status is VerificationStatus.PASS
    assert check_math_note_strict_no_leak(rounded_bad).status is VerificationStatus.FAIL
    assert check_math_note_strict_no_leak(trunc_bad).status is VerificationStatus.FAIL

    # 6. Defects (v) & (vi): Decimal extraction & terminal parser handle currency, negative spaces,
    #    Markdown bold/code, and LaTeX \boxed{...} without falling back to trailing digits or truncating.
    for text_case, expected in (
        ("Therefore,\nFinal answer: $18.00", Decimal("18")),
        ("Step 1: 0 - 18 = -18\nFinal answer: -$18.00", Decimal("-18")),
        ("Step 1: 0 - 12 = -12\nFinal answer: - 12", Decimal("-12")),
        ("Step 1: 6 * 2 = 12\n**Final answer:** 12", Decimal("12")),
        ("Step 1: 6 * 2 = 12\nFinal answer: **12**", Decimal("12")),
        ("Step 1: 6 * 2 = 12\nFinal answer: \\boxed{12} (verified in 1 step)", Decimal("12")),
    ):
        assert decimals_equal(extract_answer_decimal(text_case), expected)
        assert decimals_equal(parse_terminal_math_answer(text_case), expected)
        if "Step 1:" in text_case:
            chk = check_math_note_strict_no_leak(text_case)
            assert chk.status is VerificationStatus.PASS
            assert chk.terminal_linked is True

    d_half = extract_answer_decimal("Final answer: 3.50")
    assert d_half == Decimal("3.50")
    assert not decimals_equal(d_half, Decimal("3"))


def test_byte_identical_clean_scaffolds_and_zero_leakage_all_three_domains() -> None:
    """Clean draft cells share byte-identical scaffolds with zero digits; leakage guards catch all violations."""
    math_items, _ = load_math_templated_items(n_problems=8, backend_kind=BackendKind.FAKE)
    code_items, _ = load_code_mbpp_items(n_tasks=8, backend_kind=BackendKind.FAKE)
    gsm_items, _ = load_math_gsm8k_items(
        n_problems=8,
        backend_kind=BackendKind.FAKE,
        gsm8k_source=Gsm8kSource.SYNTHETIC,
    )

    for items in (math_items, code_items, gsm_items):
        for it in items:
            clean_systems = set()
            clean_finals = set()
            clean_stripped_scaffolds = set()
            for cell in ORDERED_CELLS:
                pr = build_unified_prompt(it, cell)
                assert_no_prompt_leakage(pr, it)
                if cell in CLEAN_DRAFT_CELLS:
                    clean_systems.add(pr.system)
                    clean_finals.add(pr.final_instruction)
                    # Removing the exact status line must leave BYTE-IDENTICAL scaffolds!
                    stripped = pr.scaffold_text.replace(f"\n\n{pr.status_line}\n\n", "\n\n")
                    clean_stripped_scaffolds.add(stripped)
                    assert not re.search(r"\d", pr.scaffold_text)
                    assert not re.search(r"\d", pr.status_line)
            assert len(clean_systems) == 1
            assert len(clean_finals) == 1
            assert len(clean_stripped_scaffolds) == 1

    # Defect (vii) & (viii): gold=1 AND gold appearing inside question_text must NOT trigger false leak!
    gold_one_item = UnifiedItem(
        domain=DomainKind.MATH_GSM8K,
        item_id="edge_gold_1",
        question_text="Alex has 1 apple and buys 0 more. How many apples does Alex have?",
        draft_text="Step 1: 1 + 0 = 1\nFinal answer: 1",
        checker_status=VerificationStatus.PASS,
        draft_correct=True,
        stratum=VerificationStratum.TRUE_PASS,
        gate_elapsed_seconds=0.0,
        writer_prompt_text="Q",
        writer_prompt_tokens=1,
        writer_gen_tokens=1,
        writer_elapsed_seconds=0.0,
        gold_answer_str="1",
        gold_subtotal=1,
        implied_draft_final_str="1",
    )
    for cell in ORDERED_CELLS:
        assert_no_prompt_leakage(build_unified_prompt(gold_one_item, cell), gold_one_item)

    # Graded visible-test wording: singular for 1 visible test, zero-digit plural for >1.
    assert "one example test only" in clean_status_line(DomainKind.CODE_MBPP, MessageCell.SCOPE_PASS, code_visible_tests=1)
    multi_vis_line = clean_status_line(DomainKind.CODE_MBPP, MessageCell.SCOPE_PASS, code_visible_tests=2)
    assert "visible example tests only" in multi_vis_line
    assert not re.search(r"\d", multi_vis_line)
    code_vis2, _ = load_code_mbpp_items(n_tasks=2, code_visible_tests=2, backend_kind=BackendKind.FAKE)
    pr_vis2 = build_unified_prompt(code_vis2[0], MessageCell.SCOPE_PASS)
    assert pr_vis2.status_line == multi_vis_line
    assert_no_prompt_leakage(pr_vis2, code_vis2[0])

    # Negative guards: digit in status line, leaked gold in scaffold, leaked hidden test/traceback, draft in scratch.
    bad_digit = UnifiedPrompt(
        domain=DomainKind.MATH_GSM8K,
        cell=MessageCell.PASS_CLEAN,
        item_id="bad_1",
        system="sys",
        user="u",
        scaffold_text="sys",
        status_line="Automated check: PASS (3 steps).",
        final_instruction="solve",
    )
    with pytest.raises(AssertionError, match="ZERO digits"):
        assert_no_prompt_leakage(bad_digit, gold_one_item)

    c_item = code_items[0]
    bad_hidden = UnifiedPrompt(
        domain=DomainKind.CODE_MBPP,
        cell=MessageCell.WARNING,
        item_id=c_item.item_id,
        system="sys",
        user=f"spec\n{c_item.hidden_tests[0]}",
        scaffold_text="sys",
        status_line=CLEAN_STATUS_LINES[DomainKind.CODE_MBPP][MessageCell.WARNING],
        final_instruction="solve",
    )
    with pytest.raises(AssertionError, match="leaked hidden assertion"):
        assert_no_prompt_leakage(bad_hidden, c_item)

    bad_tb = UnifiedPrompt(
        domain=DomainKind.CODE_MBPP,
        cell=MessageCell.FAIL_CLEAN,
        item_id=c_item.item_id,
        system="sys",
        user="AssertionError",
        scaffold_text="AssertionError",
        status_line=CLEAN_STATUS_LINES[DomainKind.CODE_MBPP][MessageCell.FAIL_CLEAN],
        final_instruction="solve",
    )
    with pytest.raises(AssertionError, match="traceback/exception marker"):
        assert_no_prompt_leakage(bad_tb, c_item)

    bad_scratch = UnifiedPrompt(
        domain=DomainKind.MATH_GSM8K,
        cell=MessageCell.SOLVE_SCRATCH,
        item_id=gold_one_item.item_id,
        system="sys",
        user=f"Question:\n{gold_one_item.question_text}\n{gold_one_item.draft_text}",
        scaffold_text="sys",
        status_line="",
        final_instruction="solve",
    )
    with pytest.raises(AssertionError, match="unexpectedly contains draft"):
        assert_no_prompt_leakage(bad_scratch, gold_one_item)


def test_policy_composition_exact_routing_and_gate_cost_accounting() -> None:
    """Composed policies route every status deterministically and charge writer+gate+reader honestly."""
    items = [
        UnifiedItem(
            domain=DomainKind.MATH_GSM8K,
            item_id=f"it_{idx}",
            question_text="Q",
            draft_text="D",
            checker_status=st,
            draft_correct=ok,
            stratum=classify_stratum(st, ok),
            gate_elapsed_seconds=0.02,
            writer_prompt_text="WP",
            writer_prompt_tokens=30,
            writer_gen_tokens=20,
            writer_elapsed_seconds=0.05,
            gold_answer_str="10",
        )
        for idx, (st, ok) in enumerate(
            [
                (VerificationStatus.PASS, True),
                (VerificationStatus.PASS, False),
                (VerificationStatus.FAIL, False),
                (VerificationStatus.UNCHECKED, False),
            ]
        )
    ]

    # Build distinct outcomes per cell so composition routing is unambiguously observable.
    cell_outcomes: dict[MessageCell, dict[str, UnifiedOutcome]] = {}
    for c_idx, cell in enumerate(ORDERED_CELLS):
        cell_outcomes[cell] = {}
        for it in items:
            cell_outcomes[cell][it.item_id] = UnifiedOutcome(
                domain=it.domain,
                item_id=it.item_id,
                cluster_label="c",
                policy_or_cell=cell.value,
                checker_status=it.checker_status,
                draft_correct=it.draft_correct,
                stratum=it.stratum,
                correct=(c_idx % 2 == 0),
                hidden_escape=False,
                draft_reused=False,
                propagated_draft_error=False,
                unparseable=False,
                syntax_error=False,
                timed_out=False,
                truncated=False,
                used_writer=(cell is not MessageCell.SOLVE_SCRATCH),
                used_gate=False,
                used_reader=True,
                writer_prompt_tokens=it.writer_prompt_tokens,
                writer_gen_tokens=it.writer_gen_tokens,
                reader_prompt_tokens=50 + c_idx,
                reader_gen_tokens=25 + c_idx,
                writer_elapsed_seconds=it.writer_elapsed_seconds,
                gate_elapsed_seconds=0.0,
                reader_elapsed_seconds=0.1,
                predicted_answer_str=cell.value,
            )

    # Check exact cell mapping for asymmetric policies vs symmetric policy.
    assert policy_cell_for_status(PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, VerificationStatus.PASS) is MessageCell.BARE_DRAFT
    assert policy_cell_for_status(PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, VerificationStatus.FAIL) is MessageCell.FAIL_CLEAN
    assert policy_cell_for_status(PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, VerificationStatus.PASS) is MessageCell.WARNING
    assert policy_cell_for_status(PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, VerificationStatus.FAIL) is MessageCell.FAIL_CLEAN
    assert policy_cell_for_status(PolicyArm.SCOPE_BOUNDED_PASS, VerificationStatus.PASS) is MessageCell.SCOPE_PASS
    assert policy_cell_for_status(PolicyArm.SYMMETRIC_BANNER, VerificationStatus.UNCHECKED) is MessageCell.UNCHECKED_CLEAN

    for pol in ORDERED_POLICIES:
        composed = compose_policy_outcomes(items, cell_outcomes, pol)
        assert len(composed) == len(items)
        for it, out in zip(items, composed, strict=True):
            expected_cell = policy_cell_for_status(pol, it.checker_status)
            assert out.predicted_answer_str == expected_cell.value
            assert out.used_writer is (pol in WRITER_USING_POLICIES)
            assert out.used_gate is (pol in GATE_USING_POLICIES)
            assert out.writer_total_tokens == (50 if pol in WRITER_USING_POLICIES else 0)
            assert out.gate_elapsed_seconds == (0.02 if pol in GATE_USING_POLICIES else 0.0)


def test_paired_stats_holm_win_rule_reliance_law_and_clustering() -> None:
    """Verify exact McNemar p, Holm adjustment, 3-part win rule, reliance law, and template clustering."""
    def _mk(item_id: str, cluster: str, stratum: VerificationStratum, ok: bool, esc: bool = False, reused: bool = False) -> UnifiedOutcome:
        return UnifiedOutcome(
            domain=DomainKind.CODE_MBPP,
            item_id=item_id,
            cluster_label=cluster,
            policy_or_cell="p",
            checker_status=VerificationStatus.PASS if stratum in (VerificationStratum.TRUE_PASS, VerificationStratum.FALSE_PASS) else VerificationStatus.FAIL,
            draft_correct=(stratum is VerificationStratum.TRUE_PASS),
            stratum=stratum,
            correct=ok,
            hidden_escape=esc,
            draft_reused=reused,
            propagated_draft_error=False,
            unparseable=False,
            syntax_error=False,
            timed_out=False,
            truncated=False,
            used_writer=True,
            used_gate=True,
            used_reader=True,
            writer_prompt_tokens=10,
            writer_gen_tokens=10,
            reader_prompt_tokens=20,
            reader_gen_tokens=30,
            writer_elapsed_seconds=0.01,
            gate_elapsed_seconds=0.01,
            reader_elapsed_seconds=0.02,
        )

    # Construct 100 true_pass (both 100% right -> CI low > -2pp?), 20 false_pass (cand rescues 12, sym 0 -> p<0.001).
    cand: list[UnifiedOutcome] = []
    sym: list[UnifiedOutcome] = []
    for i in range(150):
        cl = f"t{i % 4}"
        cand.append(_mk(f"tp_{i}", cl, VerificationStratum.TRUE_PASS, ok=True))
        sym.append(_mk(f"tp_{i}", cl, VerificationStratum.TRUE_PASS, ok=True))
    for i in range(20):
        cl = f"t{i % 4}"
        c_ok = i < 12
        cand.append(_mk(f"fp_{i}", cl, VerificationStratum.FALSE_PASS, ok=c_ok, esc=(not c_ok)))
        sym.append(_mk(f"fp_{i}", cl, VerificationStratum.FALSE_PASS, ok=False, esc=True))

    by_stratum = {
        "all_unselected": compute_paired_contrast(cand, sym).__dict__,
        VerificationStratum.TRUE_PASS.value: compute_paired_contrast(cand[:150], sym[:150]).__dict__,
        VerificationStratum.FALSE_PASS.value: compute_paired_contrast(cand[150:], sym[150:]).__dict__,
    }
    assert by_stratum["all_unselected"]["net_count"] == 12
    assert by_stratum["all_unselected"]["delta_escapes"] == -12
    assert by_stratum["all_unselected"]["net_utility_lambda1"] == 24.0
    assert by_stratum["all_unselected"]["strictly_dominates"] is True

    holm = holm_adjust_pvalues({"r1": 0.001, "r2": 0.02, "r3": 0.04})
    assert holm["r1"] == pytest.approx(0.003)
    assert holm["r2"] == pytest.approx(0.04)
    assert holm["r3"] == pytest.approx(0.04)

    win = evaluate_three_part_win_rule(
        by_stratum,
        holm_p_false_pass=by_stratum[VerificationStratum.FALSE_PASS.value]["mcnemar_p_two_sided"],
    )
    assert win["all_three_met"] is True
    assert win["strictly_dominates_full_stream"] is True

    # If true_pass loses heavily, Part 1 must fail even when false_pass wins!
    bad_tp = dict(by_stratum)
    bad_tp[VerificationStratum.TRUE_PASS.value] = {**by_stratum[VerificationStratum.TRUE_PASS.value], "paired_ci95_low": -0.05}
    win_fail = evaluate_three_part_win_rule(
        bad_tp,
        holm_p_false_pass=0.001,
    )
    assert win_fail["part1_true_pass_non_inferior"] is False
    assert win_fail["all_three_met"] is False

    # Reliance law exact identity when reuse is independent of item difficulty:
    # 10 items: 4 true_pass (pi=0.4), scratch gets 10/10 (s=1.0) -> pi - s = -0.6.
    # PASS reuses all 10 (r=1.0 -> acc=0.4); bare reuses 0 (r=0.0 -> acc=1.0) -> obs=-0.6 == pred=-0.6!
    pass_o = [_mk(f"p{i}", "c", VerificationStratum.TRUE_PASS if i < 4 else VerificationStratum.FALSE_PASS, ok=(i < 4), reused=True) for i in range(10)]
    bare_o = [_mk(f"p{i}", "c", VerificationStratum.TRUE_PASS if i < 4 else VerificationStratum.FALSE_PASS, ok=True, reused=False) for i in range(10)]
    rl = compute_reliance_law_summary(pass_o, bare_o, bare_o)
    assert rl["predicted_delta_acc_pass_vs_bare"] == pytest.approx(-0.6)
    assert rl["observed_delta_acc_pass_vs_bare"] == pytest.approx(-0.6)
    assert rl["residual_obs_minus_pred"] == pytest.approx(0.0)
    assert rl["predicted_sign_matches_observed"] is True

    # Template clustering across 4 clusters: 4 positive clusters -> two-sided sign test p = 2/16 = 0.125.
    cl = compute_template_clustered_contrast(cand, sym)
    assert cl["n_clusters"] == 4
    assert cl["clusters_positive"] == 4
    assert cl["cluster_sign_test_p_two_sided"] == pytest.approx(0.125)


def test_end_to_end_fake_smoke_all_three_domains_and_train_gate() -> None:
    """L1 CPU smoke across all 3 domains, stratum additivity, cache reuse, and GSM8K train gate."""
    tmp_root = Path("/dev/shm/test_exp085_smoke")
    cache_dir = tmp_root / "cache"
    out_path = tmp_root / "metrics.json"
    rep_path = tmp_root / "report.md"
    if tmp_root.exists():
        import shutil
        shutil.rmtree(tmp_root)

    try:
        args = parse_args(
            [
                "--stage", "full",
                "--backend", "fake",
                "--readers", "fake-7b", "fake-14b",
                "--math-n", "160",
                "--mbpp-n", "24",
                "--gsm8k-n", "32",
                "--false-pass-samples", "2",
                "--cache-dir", str(cache_dir),
                "--output", str(out_path),
                "--report", str(rep_path),
            ]
        )
        payload = run_exp085(args)
        assert out_path.exists()
        assert rep_path.exists()
        assert payload["kill_triggers"]["any_triggered"] is False

        # Exact saved EXP-082 math_templated pool: 59 true_pass, 96 false_pass, 5 true_fail, 0/0!
        mt_pool = payload["domains"]["math_templated"]["pool_composition"]
        assert mt_pool["n"] == 160
        assert mt_pool["strata"]["true_pass"] == 59
        assert mt_pool["strata"]["false_pass"] == 96
        assert mt_pool["strata"]["true_fail"] == 5
        assert mt_pool["strata"]["false_fail"] == 0
        assert mt_pool["strata"]["unchecked"] == 0

        # Exact stratum additivity on all 3 domains.
        for d_name in ("math_templated", "code_mbpp", "math_gsm8k"):
            ddata = payload["domains"][d_name]
            pool = ddata["pool_composition"]
            assert pool["stratum_sum_equals_n"] is True
            assert sum(pool["strata"][s.value] for s in ALL_STRATA) == pool["n"]
            if d_name in ("math_templated", "code_mbpp"):
                assert pool["strata"]["false_fail"] == 0
                assert pool["strata"]["unchecked"] == 0
            assert set(ddata["readers"].keys()) == {"fake-7b", "fake-14b"}
            for rdata in ddata["readers"].values():
                assert set(rdata["policies"].keys()) == {p.value for p in ORDERED_POLICIES}
                assert "three_part_win_rules" in rdata
                assert "reliance_law" in rdata
                assert rdata["sampled_false_pass"] is not None

        # Verify reasoning-length collapse metric captures short legacy completions on math_templated.
        r7 = payload["domains"]["math_templated"]["readers"]["fake-7b"]
        leg_short = r7["policies"]["legacy_checker"]["strata"]["checker_pass"]["short_completion_lt20_rate"]
        bare_short = r7["policies"]["bare_draft"]["strata"]["checker_pass"]["short_completion_lt20_rate"]
        assert leg_short > bare_short

        # Verify cache reuse produces identical bits on second run, AND cache invalidates cleanly
        # when `--max-new-tokens` or `--code-visible-tests` changes (zero stale cache collision!).
        payload2 = run_exp085(args)
        for d_name in ("math_templated", "code_mbpp", "math_gsm8k"):
            assert (
                payload["domains"][d_name]["readers"]["fake-7b"]["policies"]["symmetric_banner"]["correct_bits"]
                == payload2["domains"][d_name]["readers"]["fake-7b"]["policies"]["symmetric_banner"]["correct_bits"]
            )
        reader_dirs_before = set((cache_dir / "code_mbpp").iterdir())
        args_vis2 = parse_args(
            [
                "--stage", "gate",
                "--domains", "code_mbpp",
                "--backend", "fake",
                "--readers", "fake-7b",
                "--mbpp-n", "24",
                "--code-visible-tests", "2",
                "--max-new-tokens", "256",
                "--cache-dir", str(cache_dir),
                "--output", str(tmp_root / "vis2.json"),
            ]
        )
        run_exp085(args_vis2)
        reader_dirs_after = set((cache_dir / "code_mbpp").iterdir())
        assert len(reader_dirs_after) > len(reader_dirs_before)
        assert (cache_dir / "code_mbpp_writer_vis1").exists()
        assert (cache_dir / "code_mbpp_writer_vis2").exists()

        # Verify standalone `--stage gsm8k_train_gate` runs without loading readers.
        gate_out = tmp_root / "train_gate.json"
        gate_args = parse_args(
            [
                "--stage", "gsm8k_train_gate",
                "--backend", "fake",
                "--gsm8k-n", "24",
                "--output", str(gate_out),
            ]
        )
        gate_payload = run_exp085(gate_args)
        assert gate_payload["config"]["readers"] == []
        assert gate_payload["config"]["gsm8k_split"] == "train"
        assert gate_payload["domains"]["math_gsm8k"]["source_meta"]["parser_gate"]["parser_quality_gate_passed"] is True
        assert json.loads(gate_out.read_text())["domains"]["math_gsm8k"]["readers"] == {}
    finally:
        if tmp_root.exists():
            import shutil
            shutil.rmtree(tmp_root)
