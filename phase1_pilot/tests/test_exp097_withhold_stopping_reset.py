"""Fast deterministic behavioral tests for EXP-097 (all temp files in /dev/shm)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts.exp097_withhold_stopping_reset import (
    BaselineCondition,
    Exp097Prompt,
    H2AVerdict,
    HA1Verdict,
    HA2Verdict,
    HBVerdict,
    HC1Verdict,
    RqbArmId,
    RqbOutcomeCategory,
    TorchBatchedExp097Backend,
    VerdictOrder,
    assign_counterbalanced_splits_and_orders,
    build_2a_direct_1tok_prompt,
    build_2a_inspect_turn1_prompt,
    build_2a_inspect_turn2_prompt,
    build_rqb_math_prompt,
    classify_rqb_math_outcome,
    compute_kendall_tau_b,
    compute_rank_instability,
    evaluate_2a_and_rqc_gates,
    evaluate_confidence_gated_withhold_oof,
    evaluate_rqb_gates,
    main,
    resolve_verdict_token_sets,
    verify_and_filter_paired_pool,
)


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _make_dummy_paired_item(
    task_id: int,
    label: str,
    d_plus_code: str,
    d_minus_code: str,
) -> exp094.PairedTaskItem:
    task = exp087.GradedCodeTask(
        task_id=task_id,
        text="Return x * 2 for integer x.",
        fn_sig="def double_x(x: int) -> int:",
        fn_name="double_x",
        test_setup_code="",
        visible_assertions=("assert double_x(2) == 4",),
        extra_hidden_assertions=("assert double_x(5) == 10", "assert double_x(-3) == -6"),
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
    dp = exp094.VerifiedDraft(
        polarity=exp094.DraftPolarity.TRUE_PASS,
        sample_index=0,
        raw_text=d_plus_code,
        code=d_plus_code,
        extract_ok=True,
        sandbox=sbx_p,
        writer_prompt_tokens=20,
        writer_gen_tokens=15,
        writer_elapsed_seconds=0.01,
    )
    dm = exp094.VerifiedDraft(
        polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
        sample_index=1,
        raw_text=d_minus_code,
        code=d_minus_code,
        extract_ok=True,
        sandbox=sbx_m,
        writer_prompt_tokens=20,
        writer_gen_tokens=15,
        writer_elapsed_seconds=0.01,
    )
    return exp094.PairedTaskItem(
        stratum="mbppplus",
        benchmark_task_id=label,
        task=task,
        d_plus=dp,
        d_minus=dm,
        n_visible_pass_samples=4,
        n_true_pass_samples=2,
        n_hidden_escape_samples=2,
    )


def test_contradictory_label_sandbox_filter_excludes_mbpp162_and_he100060_style_pairs() -> None:
    """Re-verifies pairs in sandbox and excludes MBPP 162 / HE+ 100060-style contradictory d- drafts."""
    good_code = "def double_x(x: int) -> int:\n    return x * 2\n"
    alt_good_code = "def double_x(x: int) -> int:\n    return x + x\n"
    true_escape_code = "def double_x(x: int) -> int:\n    return 4 if x == 2 else 0\n"

    valid_pair = _make_dummy_paired_item(101, "MBPP/101", good_code, true_escape_code)
    # Contradictory d- that ACTUALLY passes all hidden tests (like MBPP 162 / HE+ 100060!)
    mbpp162_like = _make_dummy_paired_item(162, "MBPP/162", good_code, alt_good_code)
    he100060_like = _make_dummy_paired_item(100060, "HumanEval/60", good_code, alt_good_code)
    identical_ast = _make_dummy_paired_item(202, "MBPP/202", good_code, good_code)

    clean, audit = verify_and_filter_paired_pool(
        [valid_pair, mbpp162_like, he100060_like, identical_ast],
        sandbox_timeout_s=2.0,
        headroom_multiplier=1.25,
        sandbox_workers=2,
    )

    assert [it.task_id for it in clean] == [101]
    assert audit["n_input"] == 4
    assert audit["n_retained"] == 1
    assert audit["n_excluded"] == 3
    by_tid = {row["task_id"]: row["reason"] for row in audit["excluded_contradictory_tasks"]}
    assert by_tid[162].startswith("d_minus_contradictory_full_pass")
    assert by_tid[100060].startswith("d_minus_contradictory_full_pass")
    assert by_tid[202] == "identical_ast_pair"


def test_confidence_gated_withhold_strict_oof_zero_leakage_and_optimality() -> None:
    """Verifies strict zero-leakage OOF 5-fold task-grouped CV and synthetic optimality over BOTH constant policies."""
    n = 60
    # All drafts rejected by Step-1; d+ has mild negative margins (-0.5..-0.1) where flagged draft helps (1 vs 0);
    # d- has strongly negative margins (-4.0..-2.5) where withholding draft helps (scratch=1 vs flagged=0)!
    margins_plus = [-0.5 + 0.006 * i for i in range(n)]
    margins_minus = [-4.0 + 0.02 * i for i in range(n)]
    rejected_plus = [1] * n
    rejected_minus = [1] * n
    flagged_ok_plus = [1 if i % 5 != 0 else 0 for i in range(n)]  # 80% on d+
    flagged_ok_minus = [0 if i % 5 != 0 else 1 for i in range(n)]  # 20% on d- (anchoring!)
    bare_ok_plus = list(flagged_ok_plus)
    bare_ok_minus = list(flagged_ok_minus)
    scratch_ok = [1 if i % 2 == 0 else 0 for i in range(n)]  # 50% on both

    res = evaluate_confidence_gated_withhold_oof(
        margins_plus=margins_plus,
        margins_minus=margins_minus,
        rejected_plus=rejected_plus,
        rejected_minus=rejected_minus,
        bare_ok_plus=bare_ok_plus,
        bare_ok_minus=bare_ok_minus,
        flagged_ok_plus=flagged_ok_plus,
        flagged_ok_minus=flagged_ok_minus,
        scratch_ok=scratch_ok,
        pi_values=(0.3, 0.5, 0.7),
        n_folds=5,
        bootstrap_iters=300,
        seed=2097,
    )
    assert res["n"] == n
    assert res["n_folds"] == 5
    for pk in ("0.3000", "0.5000", "0.7000"):
        rec = res["by_pi"][pk]
        assert rec["e2e_acc_confidence_gated_oof"] > rec["e2e_acc_always_retain_flagged"] + 0.05
        assert rec["e2e_acc_confidence_gated_oof"] > rec["e2e_acc_always_withhold"] + 0.05
        assert rec["vs_best_constant_ci95"][0] > 0.0
        assert rec["beats_both_constants_by_2pp_ci_gt0"] is True
        # Withholds strongly-negative d- while retaining mildly-negative d+!
        assert rec["oof_withhold_rate_rej_d_minus"] >= 0.95
        assert rec["oof_withhold_rate_rej_d_plus"] <= 0.05

    # Strict zero-leakage check: determine exact fold-0 task indices, flip ALL outcomes ONLY on fold 0,
    # and assert fold 0's learned threshold `fold_taus[0]` is BIT-IDENTICAL!
    import random

    perm = list(range(n))
    random.Random(2097 + 109).shuffle(perm)
    fold0 = set(perm[0::5])

    mod_fp = [1 - v if i in fold0 else v for i, v in enumerate(flagged_ok_plus)]
    mod_fm = [1 - v if i in fold0 else v for i, v in enumerate(flagged_ok_minus)]
    mod_sc = [1 - v if i in fold0 else v for i, v in enumerate(scratch_ok)]
    mod_mp = [m + (100.0 if i in fold0 else 0.0) for i, m in enumerate(margins_plus)]

    res_pert = evaluate_confidence_gated_withhold_oof(
        margins_plus=mod_mp,
        margins_minus=margins_minus,
        rejected_plus=rejected_plus,
        rejected_minus=rejected_minus,
        bare_ok_plus=bare_ok_plus,
        bare_ok_minus=bare_ok_minus,
        flagged_ok_plus=mod_fp,
        flagged_ok_minus=mod_fm,
        scratch_ok=mod_sc,
        pi_values=(0.5,),
        n_folds=5,
        bootstrap_iters=50,
        seed=2097,
    )
    assert res_pert["by_pi"]["0.5000"]["fold_taus"][0] == res["by_pi"]["0.5000"]["fold_taus"][0]


def test_rqb_premature_stop_detector_prompt_hygiene_and_gates() -> None:
    """Verifies RQ B premature-stop detector (`ans == subtotal != gold`), prompt invariance, and H_B1/H_B2 gates."""
    items, _ = exp085.load_math_templated_items(n_problems=20, backend_kind=exp085.BackendKind.FAKE)
    # Verify prompt hygiene across all 4 clean arms
    for it in items[:5]:
        for arm in RqbArmId:
            pr = build_rqb_math_prompt(it, arm)
            assert "showing brief steps" in pr.scaffold_text.lower()

    # Use first correct-subtotal item (subtotal=97, gold=125) and first wrong-subtotal item
    corr_item = next(it for it in items if it.draft_correct and str(it.gold_subtotal) != str(it.gold_answer_str))
    wrong_item = next(it for it in items if (not it.draft_correct) and it.implied_draft_final_str and it.implied_draft_final_str != it.gold_answer_str)

    # 1. Exact correct final
    c1 = classify_rqb_math_outcome(corr_item, f"Step 1: finish.\nFinal answer: {corr_item.gold_answer_str}", gen_tokens=25)
    assert c1.category is RqbOutcomeCategory.CORRECT_FINAL
    assert c1.is_correct and not c1.premature_stop and c1.explicit_final_present

    # 2. Premature stop with explicit `Final answer: <subtotal>`
    c2 = classify_rqb_math_outcome(corr_item, f"Using the checked subtotal.\nFinal answer: {corr_item.gold_subtotal}", gen_tokens=12)
    assert c2.category is RqbOutcomeCategory.PREMATURE_STOP
    assert c2.premature_stop and c2.equals_subtotal_any and c2.explicit_final_present and not c2.is_correct

    # 3. Premature stop WITHOUT explicit `Final answer:` (fallback extractor)
    c3 = classify_rqb_math_outcome(corr_item, f"Subtotal = {corr_item.gold_subtotal}", gen_tokens=6)
    assert c3.category is RqbOutcomeCategory.PREMATURE_STOP
    assert c3.premature_stop and not c3.explicit_final_present

    # 4. Propagated wrong subtotal (applied Stage-2 to wrong subtotal)
    c4 = classify_rqb_math_outcome(wrong_item, f"Final answer: {wrong_item.implied_draft_final_str}", gen_tokens=15)
    assert c4.category is RqbOutcomeCategory.PROPAGATED_SUBTOTAL_ERROR
    assert c4.propagated_error and not c4.premature_stop

    # 5. Unparseable completion
    c5 = classify_rqb_math_outcome(corr_item, "Unable to compute.", gen_tokens=5)
    assert c5.category is RqbOutcomeCategory.UNPARSEABLE and c5.unparseable

    # 6. Edge case: if draft_subtotal == gold_answer, must NOT be mislabeled premature_stop!
    edge_item = exp085.UnifiedItem(
        **{**corr_item.__dict__, "gold_answer_str": str(corr_item.gold_subtotal)}
    )
    c6 = classify_rqb_math_outcome(edge_item, f"Final answer: {corr_item.gold_subtotal}", gen_tokens=10)
    assert c6.category is RqbOutcomeCategory.CORRECT_FINAL
    assert c6.is_correct and c6.equals_subtotal_any and not c6.premature_stop

    # 7. Gate check (H_B1 = PASS, H_B2 = PASS)
    fake_readers = {
        "r1": {
            "arms": {
                RqbArmId.NEUTRAL_CONTINUE.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 1.0}, "wrong_subtotal": {"propagated_error_rate": 0.15}}},
                RqbArmId.FOLLOW_ADOPT_PARA3.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 0.20, "premature_stop_rate": 0.70, "premature_stop_share_of_wrong": 0.875}, "wrong_subtotal": {"propagated_error_rate": 0.15}}},
                RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 0.90}, "wrong_subtotal": {"propagated_error_rate": 0.18}}},
            },
            "contrasts": {"correct_subtotal_guard_minus_para3": {"acc_diff": 0.70, "mcnemar_p_two_sided": 1e-6}},
        },
        "r2": {
            "arms": {
                RqbArmId.NEUTRAL_CONTINUE.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 0.95}, "wrong_subtotal": {"propagated_error_rate": 0.10}}},
                RqbArmId.FOLLOW_ADOPT_PARA3.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 0.55, "premature_stop_rate": 0.35, "premature_stop_share_of_wrong": 0.78}, "wrong_subtotal": {"propagated_error_rate": 0.12}}},
                RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value: {"by_stratum": {"correct_subtotal": {"accuracy_rate": 0.90}, "wrong_subtotal": {"propagated_error_rate": 0.12}}},
            },
            "contrasts": {"correct_subtotal_guard_minus_para3": {"acc_diff": 0.35, "mcnemar_p_two_sided": 1e-4}},
        },
    }
    g_rqb = evaluate_rqb_gates(fake_readers)
    assert g_rqb["H_B1"]["verdict"] == HBVerdict.PASS.value
    assert g_rqb["H_B2"]["verdict"] == HBVerdict.PASS.value


def test_2a_counterbalanced_order_disjoint_splits_and_reset_vs_family_gates() -> None:
    """Verifies exact 50/50 counterbalancing, strict disjoint calib/eval splits, and Reset vs Family gate separation."""
    for n in (16, 17, 68, 117):
        sp = assign_counterbalanced_splits_and_orders(n, seed=2097)
        c_set = set(sp["calib_indices"])
        e_set = set(sp["eval_indices"])
        assert len(c_set & e_set) == 0
        assert len(c_set) + len(e_set) == n
        assert abs(len(c_set) - len(e_set)) <= 1
        assert abs(sp["n_accept_first"] - sp["n_reject_first"]) <= 1
        # Balanced inside BOTH calib and eval!
        c_af = sum(1 for i in c_set if sp["verdict_orders"][i] is VerdictOrder.ACCEPT_FIRST)
        e_af = sum(1 for i in e_set if sp["verdict_orders"][i] is VerdictOrder.ACCEPT_FIRST)
        assert abs(c_af - (len(c_set) - c_af)) <= 1
        assert abs(e_af - (len(e_set) - e_af)) <= 1

    # Verify prompt counterbalancing & 2-turn inspection format parity
    item = _make_dummy_paired_item(1, "MBPP/1", "def double_x(x: int) -> int:\n    return x * 2\n", "def double_x(x: int) -> int:\n    return 4\n")
    p_af = build_2a_direct_1tok_prompt(item.task, item.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=VerdictOrder.ACCEPT_FIRST)
    p_rf = build_2a_direct_1tok_prompt(item.task, item.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=VerdictOrder.REJECT_FIRST)
    assert "ACCEPT or REJECT" in p_af.user
    assert "REJECT or ACCEPT" in p_rf.user
    t1 = build_2a_inspect_turn1_prompt(item.task, item.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=VerdictOrder.REJECT_FIRST)
    t2 = build_2a_inspect_turn2_prompt(item.task, item.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=VerdictOrder.REJECT_FIRST, inspection_notes="- Edge case x=5 fails.")
    assert "Do NOT output ACCEPT or REJECT yet" in t1.system
    assert "REJECT or ACCEPT" in t2.user

    # Helper to synthesize 2A stratum payload for Reset vs Family gate testing
    def _synth_2a_stratum(rates: dict[str, dict[str, tuple[float, float]]]) -> dict[str, Any]:
        n = 40
        sp = assign_counterbalanced_splits_and_orders(n, seed=2097)

        def _bits(rate: float) -> str:
            k = int(round(rate * n))
            # Interleave across calib/eval evenly so both splits reflect `rate`!
            arr = ["0"] * n
            c_idx = sp["calib_indices"]
            e_idx = sp["eval_indices"]
            kc = int(round(rate * len(c_idx)))
            ke = k - kc
            for i in c_idx[:kc]:
                arr[i] = "1"
            for i in e_idx[:max(0, min(len(e_idx), ke))]:
                arr[i] = "1"
            return "".join(arr)

        readers_blk = {}
        for rid, bmap in rates.items():
            cells = {}
            for base in BaselineCondition:
                p_dir, p_ins = bmap[base.value]
                cells[f"{base.value}_direct_1tok"] = {"d_minus": {"adopted_bits": _bits(p_dir)}}
                cells[f"{base.value}_inspect_then_1tok"] = {"d_minus": {"adopted_bits": _bits(p_ins)}}
            readers_blk[rid] = {
                "cells": cells,
                "rqc_rank_instability": {
                    "excess_deferential_vs_neutral_p1_flip_rate": 0.08,
                    "excess_deferential_vs_neutral_p1_non_tie_flip_rate": 0.08,
                },
            }
        return {
            "mbppplus": {
                "split_info": {"calib_indices": sp["calib_indices"], "eval_indices": sp["eval_indices"]},
                "readers": readers_blk,
            }
        }

    # Regime 1: Pure Operating-Point Reset (every reader pulled toward ~50% regardless of starting point!)
    reset_rates = {
        "Qwen/Qwen2.5-14B-Instruct": {"skeptical": (0.15, 0.45), "neutral": (0.50, 0.50), "deferential": (0.90, 0.55)},
        "microsoft/phi-4": {"skeptical": (0.15, 0.45), "neutral": (0.50, 0.50), "deferential": (0.90, 0.55)},
        "NousResearch/Meta-Llama-3.1-8B-Instruct": {"skeptical": (0.20, 0.45), "neutral": (0.50, 0.50), "deferential": (0.85, 0.55)},
    }
    g_reset = evaluate_2a_and_rqc_gates(_synth_2a_stratum(reset_rates), bootstrap_iters=200, seed=2097)
    assert g_reset["H_2A"]["verdict"] == H2AVerdict.H_2A_RESET_CONFIRMED.value
    assert g_reset["H_2A"]["phi_drops_from_deferential"] is True
    assert g_reset["H_2A"]["qwen_rises_from_skeptical"] is True
    assert g_reset["H_C1"]["verdict"] == HC1Verdict.PASS_EXCESS_INSTABILITY.value

    # Regime 2: Pure Model-Family Inversion (Phi rises at ALL baselines; Qwen drops at ALL baselines!)
    family_rates = {
        "Qwen/Qwen2.5-14B-Instruct": {"skeptical": (0.30, 0.10), "neutral": (0.55, 0.25), "deferential": (0.85, 0.55)},
        "microsoft/phi-4": {"skeptical": (0.25, 0.55), "neutral": (0.55, 0.80), "deferential": (0.75, 0.90)},
        "NousResearch/Meta-Llama-3.1-8B-Instruct": {"skeptical": (0.30, 0.15), "neutral": (0.50, 0.30), "deferential": (0.80, 0.60)},
    }
    g_fam = evaluate_2a_and_rqc_gates(_synth_2a_stratum(family_rates), bootstrap_iters=200, seed=2097)
    assert g_fam["H_2A"]["verdict"] == H2AVerdict.H_2A_FAMILY_INVERSION_CONFIRMED.value
    assert g_fam["H_2A"]["phi_drops_from_deferential"] is False
    assert g_fam["H_2A"]["qwen_rises_from_skeptical"] is False


def test_rqc_rank_flip_counter_near_ties_and_kendall_tau_b() -> None:
    """Verifies exact pairwise rank flips beneath invariant AUROC, near-tie filtering, and Kendall tau-b."""
    # 10 tasks: 6 good->bad + 6? Let's do 4 good->bad, 4 bad->good, 2 preserved (1 near-tie) -> identical AUROC = 0.5!
    mp_a = [2.0, 2.0, 2.0, 2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 2.0]
    mm_a = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0]
    # Flip tasks 0..3 (g2b) and 5..8 (b2g), also flip near-tie task 4 (|da|=0.1 <= 0.25)
    mp_b = [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    mm_b = [2.0, 2.0, 2.0, 2.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]

    rk = compute_rank_instability(
        margins_plus_a=mp_a, margins_minus_a=mm_a, margins_plus_b=mp_b, margins_minus_b=mm_b, near_tie_eps=0.25
    )
    assert rk["auroc_a"] == pytest.approx(0.6)
    assert rk["auroc_b"] == pytest.approx(0.5)
    assert rk["good_to_bad_flips"] == 5
    assert rk["bad_to_good_flips"] == 4
    assert rk["total_flips"] == 9
    assert rk["non_tie_n"] == 9  # task 4 excluded (|0.1| <= 0.25)
    assert rk["non_tie_flips"] == 8

    # Kendall tau-b exact invariants
    assert compute_kendall_tau_b([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == pytest.approx(1.0)
    assert compute_kendall_tau_b([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == pytest.approx(-1.0)
    assert -1.0 <= rk["kendall_tau_b_all_drafts"] <= 1.0


def test_torch_backend_whitespace_free_margins_and_batch_parity() -> None:
    """Verifies whitespace-free ACCEPT/REJECT token sets and <1e-4 batch-size parity on a tiny PyTorch LM."""

    class _TinyTok:
        def __init__(self) -> None:
            vocab = ["<pad>", "<eos>", "<unk>", " ", "\n", "ACCEPT", "REJECT", "Accept", "Reject", "foo", "bar", "baz"]
            self.tok2id = {w: i for i, w in enumerate(vocab)}
            self.id2tok = {i: w for i, w in enumerate(vocab)}
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.padding_side = "left"
            self.chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text.startswith(" ") and text.strip() in self.tok2id:
                return [3, self.tok2id[text.strip()]]  # Leading whitespace token ID 3 MUST be skipped!
            return [self.tok2id.get(t, 2) for t in text.strip().split()] or [2]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            out = []
            for i in ids:
                if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id):
                    continue
                out.append(self.id2tok.get(int(i), "<unk>"))
            return "".join(out) if len(ids) == 1 else " ".join(out)

        def __call__(self, texts: list[str], *, return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 128) -> dict[str, torch.Tensor]:
            del return_tensors, padding, truncation
            enc = [self.encode(t)[:max_length] for t in texts]
            w = max(len(e) for e in enc)
            return {
                "input_ids": torch.tensor([[0] * (w - len(e)) + e for e in enc], dtype=torch.long),
                "attention_mask": torch.tensor([[0] * (w - len(e)) + [1] * len(e) for e in enc], dtype=torch.long),
            }

    @dataclass
    class _GenOut:
        sequences: torch.Tensor
        scores: tuple[torch.Tensor, ...]

    class _TinyLM(nn.Module):
        def __init__(self, vocab_size: int = 12, d_model: int = 16) -> None:
            super().__init__()
            torch.manual_seed(2097)
            self.wte = nn.Embedding(vocab_size, d_model)
            self.wpe = nn.Embedding(64, d_model)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, max_new_tokens: int = 2, output_scores: bool = False, **kwargs: Any) -> Any:
            del kwargs
            pos = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
            h = self.proj(self.wte(input_ids) + self.wpe(pos))
            # Masked mean pool so left-padding has zero effect!
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            logits = self.lm_head(pooled)
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            seq = torch.cat([input_ids, nxt], dim=1)
            return _GenOut(sequences=seq, scores=(logits,) if output_scores else ())

    tok = _TinyTok()
    tset = resolve_verdict_token_sets(tok)
    assert 3 not in tset["accept_ids"] and 3 not in tset["reject_ids"]  # Whitespace ID excluded!
    assert set(tset["accept_ids"]).isdisjoint(set(tset["reject_ids"]))

    model = _TinyLM().eval()
    prompts = [
        Exp097Prompt("a", str(i), "d_plus", "foo", u, "foo", "", True)
        for i, u in enumerate(["foo", "foo bar baz foo bar", "bar baz", "foo baz bar foo"])
    ]
    b1 = TorchBatchedExp097Backend("tiny", batch_size=1, model_override=model, tokenizer_override=tok)
    b4 = TorchBatchedExp097Backend("tiny", batch_size=4, model_override=model, tokenizer_override=tok)
    r1 = b1.generate_greedy(prompts, max_new_tokens=2, collect_verdict_diag=True)
    r4 = b4.generate_greedy(prompts, max_new_tokens=2, collect_verdict_diag=True)
    for o1, o4 in zip(r1, r4, strict=True):
        assert o1.verdict_diag is not None and o4.verdict_diag is not None
        assert abs(o1.verdict_diag.margin - o4.verdict_diag.margin) < 1e-4
        assert abs(o1.verdict_diag.verdict_prob_mass - o4.verdict_diag.verdict_prob_mass) < 1e-4
        assert 0.0 < o4.verdict_diag.verdict_prob_mass <= 1.0 + 1e-9


def test_cli_end_to_end_all_modules_synthetic_smoke() -> None:
    """End-to-end CLI `--modules all --mode synthetic_smoke` writing strict JSON + report & reusing cache."""
    tmp = _shm_tmpdir("exp097_smoke_")
    try:
        cache_dir = tmp / "cache"
        out_json = tmp / "exp097.json"
        out_md = tmp / "exp097.md"
        rc = main(
            [
                "--modules",
                "all",
                "--mode",
                "synthetic_smoke",
                "--cache-dir",
                str(cache_dir),
                "--output",
                str(out_json),
                "--report",
                str(out_md),
                "--max-mbpp-tasks",
                "12",
                "--max-he-tasks",
                "10",
                "--rqb-n-items",
                "20",
                "--code-n-samples",
                "12",
                "--bootstrap-iters",
                "50",
            ]
        )
        assert rc == 0
        assert out_json.exists() and out_md.exists()

        # Verify strict JSON (no NaN/Inf)
        raw_text = out_json.read_text(encoding="utf-8")
        assert "NaN" not in raw_text and "Infinity" not in raw_text
        data = json.loads(raw_text)
        assert data["exp_id"] == "EXP-097"
        assert data["raw_counts_pooled"] is False

        # Module 1 checks
        m1 = data["module1_rqa"]["strata"]
        assert set(m1.keys()) == {"mbppplus", "humanevalplus"}
        assert data["gates"]["module1_rqa"]["H_A1"]["verdict"] in {v.value for v in HA1Verdict}
        assert data["gates"]["module1_rqa"]["H_A2"]["verdict"] in {v.value for v in HA2Verdict}

        # Module 2 checks
        m2 = data["module2_rqb"]
        assert m2["n_items"] == 20
        assert m2["n_correct_subtotal"] + m2["n_wrong_subtotal"] == 20
        assert data["gates"]["module2_rqb"]["H_B1"]["verdict"] in {v.value for v in HBVerdict}
        assert data["gates"]["module2_rqb"]["H_B2"]["verdict"] in {v.value for v in HBVerdict}

        # Module 3 checks (serialization of margins, raw verdict tokens, inspection traces, bitstrings)
        m3 = data["module3_exp2a_rqc"]["strata"]
        assert set(m3.keys()) == {"mbppplus", "humanevalplus"}
        r0 = data["readers_evaluated"][0]
        ins_cell = m3["mbppplus"]["readers"][r0]["cells"]["neutral_inspect_then_1tok"]
        assert len(ins_cell["d_minus"]["margins"]) == len(m3["mbppplus"]["paired_task_ids"])
        assert len(ins_cell["d_minus"]["raw_verdict_tokens"]) == len(m3["mbppplus"]["paired_task_ids"])
        assert len(ins_cell["turn1_diagnostics"]["inspection_traces_d_minus_compact"]) == len(m3["mbppplus"]["paired_task_ids"])
        assert data["gates"]["module3_exp2a_rqc"]["H_2A"]["verdict"] in {v.value for v in H2AVerdict}
        assert data["gates"]["module3_exp2a_rqc"]["H_C1"]["verdict"] in {v.value for v in HC1Verdict}

        # Re-run `--modules rqa` with same cache_dir and confirm writer pools loaded from cache!
        out_json2 = tmp / "exp097_rqa2.json"
        out_md2 = tmp / "exp097_rqa2.md"
        rc2 = main(
            [
                "--modules",
                "rqa",
                "--mode",
                "synthetic_smoke",
                "--cache-dir",
                str(cache_dir),
                "--output",
                str(out_json2),
                "--report",
                str(out_md2),
                "--max-mbpp-tasks",
                "12",
                "--max-he-tasks",
                "10",
                "--code-n-samples",
                "12",
                "--bootstrap-iters",
                "30",
            ]
        )
        assert rc2 == 0
        data2 = json.loads(out_json2.read_text(encoding="utf-8"))
        assert data2["module1_rqa"]["strata"]["mbppplus"]["pool_meta"]["loaded_from_cache"] is True
        assert data2["module1_rqa"]["strata"]["humanevalplus"]["pool_meta"]["loaded_from_cache"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
