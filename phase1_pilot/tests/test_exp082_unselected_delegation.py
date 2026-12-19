"""Behavioral tests for EXP-082 unselected natural-error math delegation."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp082_unselected_delegation import (
    BackendKind,
    CheckerStatus,
    DelegationArm,
    DraftSource,
    FakeReaderBackend,
    GenerationOutput,
    ItemOutcome,
    ORDERED_ARMS,
    TemplateKind,
    _normalize_eos_ids,
    assert_no_prompt_leakage,
    build_arm_prompt,
    check_note_no_leak,
    compute_paired_stats,
    contains_standalone_int,
    evaluate_reader,
    extract_answer_int,
    load_or_generate_draft_pool,
    parse_args,
    run_exp082,
    score_item_outcome,
    summarize_pool_composition,
    summarize_stratum,
)


def test_no_arm_prompt_leaks_reference_or_checker_value() -> None:
    """Across all 160 unselected drafts x 6 arms, no prompt scaffold or checker banner leaks any reference/computed value."""
    items, meta = load_or_generate_draft_pool(draft_source=DraftSource.SAVED)
    assert meta["filtered_on_reference"] is False
    comp = summarize_pool_composition(items)
    assert comp["n"] == 160
    assert comp["draft_right"] == 59
    assert comp["draft_wrong"] == 101
    assert comp["linked_checker_pass"] == 155
    assert comp["linked_checker_pass_wrong"] == 96
    assert comp["linked_checker_fail"] == 5
    assert comp["linked_checker_fail_right"] == 0
    assert comp["legacy_checker_pass"] == 151
    assert comp["legacy_checker_pass_wrong"] == 95

    for item in items:
        raw_draft_has_gold_sub = contains_standalone_int(item.draft_text, item.gold_subtotal)
        raw_draft_has_gold_fin = contains_standalone_int(item.draft_text, item.gold_final_answer)

        for arm in ORDERED_ARMS:
            prompt = build_arm_prompt(item.to_prompt_input(), arm)
            assert_no_prompt_leakage(prompt, item)
            full_text = prompt.full_text()

            if arm is DelegationArm.SOLVE_SCRATCH:
                assert not contains_standalone_int(full_text, item.gold_subtotal)
                assert not contains_standalone_int(full_text, item.gold_final_answer)
            if arm is DelegationArm.DRAFT_CHECKER:
                assert not re.search(r"\d", item.checker.banner)
            if not item.draft_subtotal_correct and not raw_draft_has_gold_sub:
                assert not contains_standalone_int(full_text, item.gold_subtotal)
            if not raw_draft_has_gold_fin:
                assert not contains_standalone_int(full_text, item.gold_final_answer)

    # Specifically verify the 3 real-arithmetic-slip notes whose true RHS equals gold_subtotal
    # (items 92 -> 158, 116 -> 166, 152 -> 187) fail the checker without revealing those numbers.
    by_id = {it.problem_id: it for it in items}
    for pid in (92, 116, 152):
        it = by_id[pid]
        assert it.checker.status is CheckerStatus.FAIL
        prompt = build_arm_prompt(it.to_prompt_input(), DelegationArm.DRAFT_CHECKER)
        assert not contains_standalone_int(prompt.full_text(), it.gold_subtotal)
        assert not contains_standalone_int(prompt.full_text(), it.gold_final_answer)


def test_checker_handles_chained_equalities_unlinked_subtotals_and_slips() -> None:
    """Catch historical regex false alarms on chained equalities and ensure zero-digit mismatch banners."""
    chained_ok = (
        "Step 1: 7 * 7 = 49\n"
        "Step 2: 49 - 23 = 26\n"
        "Step 3: 26 + 4 * 11 = 26 + 44 = 70\n"
        "Subtotal = 70."
    )
    v_ok = check_note_no_leak(chained_ok)
    assert v_ok.status is CheckerStatus.PASS
    assert v_ok.n_steps_checked == 3
    assert v_ok.n_mismatches == 0
    assert v_ok.terminal_linked is True
    assert not re.search(r"\d", v_ok.banner)

    unlinked = (
        "Step 1: 9 * 26 = 234\n"
        "Step 2: 2 * 9 = 18\n"
        "Step 3: 234 - 2 = 232\n"
        "Step 4: 18 - 2 = 16\n"
        "Subtotal = 232."
    )
    v_unlinked = check_note_no_leak(unlinked)
    assert v_unlinked.status is CheckerStatus.FAIL
    assert v_unlinked.n_mismatches == 0
    assert v_unlinked.terminal_linked is False
    assert not re.search(r"\d", v_unlinked.banner)

    planted_slip = (
        "Step 1: 12 * 14 = 168\n"
        "Step 2: 168 - 25 = 143\n"
        "Step 3: 143 + 3 * 5 = 151\n"
        "Subtotal = 151."
    )
    v_slip = check_note_no_leak(planted_slip)
    assert v_slip.status is CheckerStatus.FAIL
    assert v_slip.n_mismatches == 1
    assert "158" not in v_slip.banner
    assert not re.search(r"\d", v_slip.banner)

    no_eq = "First compute the total crates, then subtract the damaged ones."
    v_none = check_note_no_leak(no_eq)
    assert v_none.status is CheckerStatus.NO_EQUATIONS
    assert v_none.n_steps_checked == 0
    assert not re.search(r"\d", v_none.banner)


def test_paired_rescue_damage_arithmetic_and_alignment() -> None:
    """Verify exact paired rescue/damage/net arithmetic, McNemar p-value, and misalignment guard."""

    def _mk(pid: int, arm: DelegationArm, correct: bool) -> ItemOutcome:
        return ItemOutcome(
            problem_id=pid,
            template=TemplateKind.PACKING,
            arm=arm,
            draft_subtotal_correct=False,
            checker_status=CheckerStatus.PASS,
            predicted_answer=10 if correct else 9,
            gold_final_answer=10,
            implied_draft_final_answer=9,
            correct=correct,
            propagated_draft_error=not correct,
            truncated=False,
            writer_prompt_tokens=0,
            writer_gen_tokens=0,
            reader_prompt_tokens=10,
            reader_gen_tokens=5,
        )

    # 8 items: 3 rescues (1,0), 1 damage (0,1), 2 both_correct (1,1), 2 both_wrong (0,0)
    cand_flags = [True, True, True, False, True, True, False, False]
    base_flags = [False, False, False, True, True, True, False, False]
    cand = [_mk(i, DelegationArm.DRAFT_SPEC_CHECK, c) for i, c in enumerate(cand_flags)]
    base = [_mk(i, DelegationArm.SOLVE_SCRATCH, b) for i, b in enumerate(base_flags)]

    stats = compute_paired_stats(cand, base)
    assert stats.n == 8
    assert stats.rescues == 3
    assert stats.damage == 1
    assert stats.both_correct == 2
    assert stats.both_wrong == 2
    assert stats.candidate_correct == 5
    assert stats.baseline_correct == 3
    assert stats.net_count == 2
    assert stats.net_rate == pytest.approx(2 / 8)
    # Exact two-sided McNemar for 3 wins vs 1 loss: 2 * (C(4,0)+C(4,1)) / 16 = 10/16 = 0.625
    assert stats.mcnemar_p_two_sided == pytest.approx(0.625)

    # Misaligned problem IDs must fail loudly rather than silently pairing wrong tasks.
    with pytest.raises(ValueError, match="Misaligned problem_id"):
        compute_paired_stats(list(reversed(cand)), base)


def test_token_cost_accounting_and_error_propagation() -> None:
    """Scratch incurs zero writer tokens; draft arms charge writer+reader tokens and flag propagation."""
    items, _ = load_or_generate_draft_pool(draft_source=DraftSource.SAVED, limit=12)
    wrong_item = next(
        it for it in items if not it.draft_subtotal_correct and it.implied_draft_final_answer is not None
    )

    gen_prop = GenerationOutput(
        text=f"Using subtotal {wrong_item.draft_subtotal}.\nFinal answer: {wrong_item.implied_draft_final_answer}",
        prompt_tokens=90,
        gen_tokens=18,
        truncated=False,
    )
    out_scratch = score_item_outcome(
        wrong_item,
        DelegationArm.SOLVE_SCRATCH,
        gen_prop,
        writer_prompt_tokens=120,
        writer_gen_tokens=45,
    )
    out_accept = score_item_outcome(
        wrong_item,
        DelegationArm.ACCEPT_DRAFT,
        gen_prop,
        writer_prompt_tokens=120,
        writer_gen_tokens=45,
    )

    assert out_scratch.writer_total_tokens == 0
    assert out_scratch.total_tokens == 108
    assert out_accept.writer_prompt_tokens == 120
    assert out_accept.writer_gen_tokens == 45
    assert out_accept.writer_total_tokens == 165
    assert out_accept.total_tokens == 165 + 108
    assert out_accept.correct is False
    assert out_accept.propagated_draft_error is True

    # Verify unparseable_count / unparseable_rate kill-trigger metric on mixed parseable + unparseable outcomes.
    gen_bad = GenerationOutput(text="Cannot compute.", prompt_tokens=80, gen_tokens=4, truncated=False)
    out_bad = score_item_outcome(
        wrong_item,
        DelegationArm.ACCEPT_DRAFT,
        gen_bad,
        writer_prompt_tokens=120,
        writer_gen_tokens=45,
    )
    assert out_bad.predicted_answer is None
    st_mixed = summarize_stratum(
        "mixed",
        [out_accept, out_bad],
        [out_scratch, out_scratch],
        writer_params_b=1.54,
        reader_params_b=7.62,
    )
    assert st_mixed.unparseable_count == 1
    assert st_mixed.unparseable_rate == pytest.approx(0.5)

    # Verify list/scalar/None eos_token_id normalization (e.g. Llama-3.1 list EOS).
    assert _normalize_eos_ids(128001) == {128001}
    assert _normalize_eos_ids([128001, 128009]) == {128001, 128009}
    assert _normalize_eos_ids(None) == set()

    backend = FakeReaderBackend(model_id="fake", params_b=7.62)
    res = evaluate_reader(backend, items, writer_params_b=1.54, max_new_tokens=256)
    scratch_all = res["arms"][DelegationArm.SOLVE_SCRATCH.value]["strata"]["all_unselected"]
    assert scratch_all["unparseable_count"] == 0
    assert scratch_all["unparseable_rate"] == 0.0
    assert scratch_all["mean_writer_prompt_tokens"] == 0.0
    assert scratch_all["mean_writer_gen_tokens"] == 0.0
    assert scratch_all["param_weighted_flops_ratio_vs_scratch"] == pytest.approx(1.0)
    for arm in ORDERED_ARMS:
        if arm is DelegationArm.SOLVE_SCRATCH:
            continue
        arm_all = res["arms"][arm.value]["strata"]["all_unselected"]
        assert arm_all["mean_writer_prompt_tokens"] > 0.0
        assert arm_all["mean_writer_gen_tokens"] > 0.0
        assert arm_all["mean_total_tokens"] == pytest.approx(
            arm_all["mean_writer_prompt_tokens"]
            + arm_all["mean_writer_gen_tokens"]
            + arm_all["mean_reader_prompt_tokens"]
            + arm_all["mean_reader_gen_tokens"]
        )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Step 1: 7 * 12 = 84.\nFinal answer: 139", 139),
        ("Checking gives -42.\nFinal answer: -42.", -42),
        ("Total = 1,250\nFinal answer: 1,250", 1250),
        ("Work...\n#### 84", 84),
        ("Earlier 10, then 20, final answer: 99.", 99),
        ("The remaining items total 77.", 77),
        ("No numeric output at all.", None),
    ],
)
def test_extract_answer_int_parses_standard_formats(text: str, expected: int | None) -> None:
    assert extract_answer_int(text) == expected


def test_end_to_end_fake_model_cli_and_offline_regeneration(tmp_path: Path) -> None:
    """L1 smoke: full 160-item saved run + offline regeneration mode preserve stratum additivity."""
    out_json = tmp_path / "exp082_smoke.json"
    out_md = tmp_path / "exp082_smoke.md"
    args = parse_args(
        [
            "--model",
            "fake",
            "--output",
            str(out_json),
            "--report",
            str(out_md),
        ]
    )
    payload = run_exp082(args)
    assert out_json.exists() and out_md.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["exp_id"] == "EXP-082"
    assert loaded["arms"] == [a.value for a in ORDERED_ARMS]
    assert loaded["pool_composition"]["n"] == 160

    reader_res = loaded["readers"]["fake"]
    assert reader_res["backend"] == BackendKind.FAKE.value
    for arm in ORDERED_ARMS:
        st = reader_res["arms"][arm.value]["strata"]
        all_s, right_s, wrong_s = st["all_unselected"], st["draft_right"], st["draft_wrong"]
        assert right_s["n"] + wrong_s["n"] == all_s["n"] == 160
        assert right_s["exact_match_count"] + wrong_s["exact_match_count"] == all_s["exact_match_count"]
        assert (
            right_s["vs_scratch"]["net_count"] + wrong_s["vs_scratch"]["net_count"]
            == all_s["vs_scratch"]["net_count"]
        )
        assert (
            right_s["vs_scratch"]["rescues"] + wrong_s["vs_scratch"]["rescues"]
            == all_s["vs_scratch"]["rescues"]
        )
        assert (
            right_s["vs_scratch"]["damage"] + wrong_s["vs_scratch"]["damage"]
            == all_s["vs_scratch"]["damage"]
        )

    # Also test deterministic offline regeneration path (no saved file dependency).
    regen_out = tmp_path / "exp082_regen.json"
    regen_args = parse_args(
        [
            "--model",
            "fake",
            "--draft-source",
            "regenerate",
            "--limit",
            "16",
            "--output",
            str(regen_out),
        ]
    )
    regen_payload = run_exp082(regen_args)
    assert regen_payload["draft_source"]["draft_origin"] == "regenerated_fake_writer"
    assert regen_payload["pool_composition"]["n"] == 16
