"""Fast, deterministic L0/L1 tests for EXP-092 (Track 3 Last-Chance Gate).

Temporary test artifacts are written under `/dev/shm` and cleaned up automatically.
Covers:
  1. Exact full-binding derangement invariants (`palette_identical=True`, `0` bindings
     unchanged, `buried_mid` zero-state-vocab in head/tail, `palette_only_oracle` `vs_deranged == 0`).
  2. Exact `sibling_contrastive` reward algebra (palette-only notes score `~0`,
     binding-specific notes score strictly positive, `j != i` sibling disjointness).
  3. `best_of_8_raw_16tok_spans` extraction bounds (`<= 16` tokens, strictly verbatim
     substrings of `background`, interior coverage, oracle >= best-of-8 selection score).
  4. Restart-clean `< 1e-4` single-vs-batch parity, greedy cap prefix-slicing parity,
     and `DE-030` batched KV-cache parity.
  5. Strict Stage 0 kill-gate triggers (i)-(iii), `--stage0-gate-json` blocking of Stage 1,
     and Stage 1 final Track 3 kill gate.
  6. Synthetic smoke tests for Stage 0 and Stage 1 (verifying `diagnostic_summary` schema,
     `reader_frozen_verified=True`, `steps_matched=True`, and report generation).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
import re
import shutil
import sys
import uuid
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_pilot.search_notes import (
    ContinuationScore,
    _EVAL_COLORS,
    _EVAL_CONTAINERS,
    _EVAL_OBJECTS,
    _TRAIN_COLORS,
    _TRAIN_CONTAINERS,
    _TRAIN_OBJECTS,
    format_reader_prompt,
    score_continuation_nll,
)
from scripts.exp079_search_exit_notes import (
    ByteLevelLocalTokenizer,
    MultiBranchAgg,
    generate_token_continuation,
)
from scripts.exp089_notes_scale_crossover import (
    build_smoke_tiny_gpt2,
    make_literal_head,
    make_literal_tail,
)
from scripts.exp092_contrastive_notes_gate import (
    DerangedArmScores,
    Stage0GateThresholds,
    Stage0Verdict,
    Stage1FinalGateThresholds,
    Stage1Verdict,
    build_exp092_dataset,
    compute_sibling_contrastive_reward,
    evaluate_deranged_arms,
    evaluate_stage0_kill_gate,
    evaluate_stage1_final_gate,
    extract_verbatim_token_spans,
    generate_batch_continuations_same_prompt,
    make_full_state_oracle_note,
    make_palette_only_oracle_note,
    parse_args,
    parse_state_tracking_story,
    run_cli,
    sample_mismatched_sibling_indices,
    select_best_raw_span_for_story,
)
from scripts.log_experiment import detect_metrics_schema


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"exp092_test_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Exact Full-Binding Derangement & Buried-Mid Zero-State-Vocab Invariants
# ---------------------------------------------------------------------------


def test_full_binding_derangement_and_buried_mid_invariants() -> None:
    train_der, eval_der, _ = build_exp092_dataset(n_train=30, n_eval=40, seed=8901)

    forbidden = set(
        _TRAIN_OBJECTS
        + _EVAL_OBJECTS
        + _TRAIN_COLORS
        + _EVAL_COLORS
        + _TRAIN_CONTAINERS
        + _EVAL_CONTAINERS
        + ("puts", "moves", "places", "swaps", "exchanges")
    )

    for split in (train_der, eval_der):
        for dex in split:
            assert dex.palette_identical is True
            assert dex.n_bindings_unchanged == 0
            assert dex.deranged_targets[0] != dex.orig_targets[0]
            assert dex.deranged_targets[1] != dex.orig_targets[1]
            assert set(dex.deranged_targets).issubset(set(dex.mentioned_colors))
            assert set(dex.orig_targets).issubset(set(dex.mentioned_colors))

            # Independent re-parse confirms exact bijection on every tracked object.
            obj_0, obj_1, noun = dex.metadata["obj_0"], dex.metadata["obj_1"], dex.metadata["noun"]
            p_orig = parse_state_tracking_story(dex.background, obj_0, obj_1, noun)
            p_der = parse_state_tracking_story(dex.deranged_background, obj_0, obj_1, noun)
            assert (p_orig[obj_0], p_orig[obj_1]) == dex.orig_targets
            assert (p_der[obj_0], p_der[obj_1]) == dex.deranged_targets

            # Head & tail 96-char slices must contain ZERO state vocab in BOTH orig and deranged,
            # and head/tail distractor padding must be byte-identical.
            for bg in (dex.background, dex.deranged_background):
                h96 = make_literal_head(bg, 96)
                t96 = make_literal_tail(bg, 96)
                assert set(re.findall(r"[a-z]+", h96.lower())).isdisjoint(forbidden)
                assert set(re.findall(r"[a-z]+", t96.lower())).isdisjoint(forbidden)
            assert make_literal_head(dex.background, 96) == make_literal_head(dex.deranged_background, 96)
            assert make_literal_tail(dex.background, 96) == make_literal_tail(dex.deranged_background, 96)

            # Palette-only oracle has zero object names and is identical under derangement.
            pal_note = make_palette_only_oracle_note(dex)
            assert obj_0 not in pal_note.lower() and obj_1 not in pal_note.lower()
            full_orig = make_full_state_oracle_note(dex, view="orig")
            full_der = make_full_state_oracle_note(dex, view="deranged")
            assert full_orig != full_der

    # Palette-only oracle gets EXACTLY 0.0000 nats on vs_deranged under live reader scoring.
    model, tok = build_smoke_tiny_gpt2(seed=11, prefer_hf_gpt2=False)
    model.eval()
    dex0 = eval_der[0]
    pal = make_palette_only_oracle_note(dex0)
    arms = evaluate_deranged_arms(model, tok, dex0, pal, pal, pal, device="cpu")
    for br_arms in arms.values():
        assert br_arms.note_matched.total_logprob - br_arms.note_deranged.total_logprob == pytest.approx(0.0, abs=1e-7)


# ---------------------------------------------------------------------------
# 2. Exact Sibling-Contrastive Reward Algebra & Sibling Disjointness
# ---------------------------------------------------------------------------


def test_sibling_contrastive_reward_algebra_and_disjoint_siblings() -> None:
    # Palette-only note yields identical gain (+2.25/branch = +4.50 total) on story i and
    # same-palette siblings j in S_i -> contrastive reward cancels to EXACTLY 0.0 at beta=1.0!
    pal_own = {"branch_0": 2.25, "branch_1": 2.25}
    pal_sibs = [
        {"branch_0": 2.25, "branch_1": 2.25},
        {"branch_0": 2.25, "branch_1": 2.25},
        {"branch_0": 2.25, "branch_1": 2.25},
    ]
    bd_pal = compute_sibling_contrastive_reward(pal_own, pal_sibs, beta=1.0, agg=MultiBranchAgg.SUM)
    assert bd_pal.own_gain == pytest.approx(4.50)
    assert bd_pal.mean_sibling_gain == pytest.approx(4.50)
    assert bd_pal.contrastive_reward == pytest.approx(0.0, abs=1e-12)

    # Binding-specific note scores +6.20 on story i, but only +1.20 on mismatched siblings
    # (wrong bindings for sibling objects) -> strictly positive contrastive reward (+5.00 >> 0)!
    bind_own = {"branch_0": 3.10, "branch_1": 3.10}
    bind_sibs = [
        {"branch_0": 0.80, "branch_1": 0.40},
        {"branch_0": 0.50, "branch_1": 0.70},
        {"branch_0": 0.60, "branch_1": 0.60},
    ]
    bd_bind = compute_sibling_contrastive_reward(bind_own, bind_sibs, beta=1.0, agg=MultiBranchAgg.SUM)
    assert bd_bind.own_gain == pytest.approx(6.20)
    assert bd_bind.mean_sibling_gain == pytest.approx(1.20)
    assert bd_bind.contrastive_reward == pytest.approx(5.00)
    assert bd_bind.contrastive_reward > bd_pal.contrastive_reward + 4.0

    # Even if a verbose palette dump beat a noisy binding note on raw own_gain (+4.8 vs +4.2),
    # sibling-contrastive cleanly ranks the binding-specific note ABOVE the palette dump!
    noisy_bind = compute_sibling_contrastive_reward(
        {"branch_0": 2.1, "branch_1": 2.1},
        [{"branch_0": 0.5, "branch_1": 0.5}] * 3,
        beta=1.0,
    )
    verbose_pal = compute_sibling_contrastive_reward(
        {"branch_0": 2.4, "branch_1": 2.4},
        [{"branch_0": 2.35, "branch_1": 2.35}] * 3,
        beta=1.0,
    )
    assert verbose_pal.own_gain > noisy_bind.own_gain
    assert noisy_bind.contrastive_reward > verbose_pal.contrastive_reward

    # Also check beta=0.5 exact linear interpolation & mismatched sibling index disjointness.
    bd_half = compute_sibling_contrastive_reward(bind_own, bind_sibs, beta=0.5)
    assert bd_half.contrastive_reward == pytest.approx(6.20 - 0.5 * 1.20)

    sib_map = sample_mismatched_sibling_indices(n_examples=20, k_siblings=3, seed=8901)
    assert len(sib_map) == 20
    for i, sibs in sib_map.items():
        assert len(sibs) == 3
        assert len(set(sibs)) == 3
        assert i not in sibs


# ---------------------------------------------------------------------------
# 3. Best-of-8 Raw 16-Token Spans Bounds & Verbatim Substring Invariants
# ---------------------------------------------------------------------------


def test_best_of_8_raw_16tok_spans_bounds_and_selection() -> None:
    _, eval_der, _ = build_exp092_dataset(n_train=4, n_eval=6, seed=8901)
    model, tok = build_smoke_tiny_gpt2(seed=13, prefer_hf_gpt2=False)
    model.eval()

    for dex in eval_der:
        spans = extract_verbatim_token_spans(dex.background, tok, span_tokens=16, n_spans=8)
        assert len(spans) == 8
        starts = [s for s, _, _, _ in spans]
        assert starts[0] == 0
        assert starts == sorted(starts)
        # Interior spans must cover well past the head and before the tail.
        assert any(0 < s < starts[-1] for s in starts)
        for s, e, n_tok, text in spans:
            assert 0 < n_tok <= 16
            assert e - s <= 16
            assert text in dex.background
            assert len(tok.encode(text, add_special_tokens=False)) <= 16

    # Verify selection picks exact argmax and dense oracle >= sparse best-of-8 when aligned.
    dex0 = eval_der[0]
    local_scores = {
        br.branch_id: score_continuation_nll(
            model, tok, format_reader_prompt(None, None, br.local_prefix), br.target, device="cpu"
        ).total_logprob
        for br in dex0.branches
    }
    best8, all8 = select_best_raw_span_for_story(
        model, tok, dex0.background, dex0.branches, local_scores, span_tokens=16, n_spans=8, device="cpu"
    )
    assert len(all8) == 8
    assert best8.selection_score == pytest.approx(max(c.selection_score for c in all8))
    assert best8.text in dex0.background
    assert best8.n_tokens <= 16

    # Dense stride-1 oracle covers every start position -> guaranteed >= best8.
    oracle_best, _ = select_best_raw_span_for_story(
        model, tok, dex0.background, dex0.branches, local_scores, span_tokens=16, dense_stride=1, device="cpu"
    )
    assert oracle_best.selection_score >= best8.selection_score - 1e-4


# ---------------------------------------------------------------------------
# 4. Restart-Clean <1e-4 Parity, Greedy Prefix Slicing, & DE-030 Batched KV Cache
# ---------------------------------------------------------------------------


def test_scoring_parity_and_batched_kv_cache_hygiene() -> None:
    _, eval_der, _ = build_exp092_dataset(n_train=2, n_eval=2, seed=8901)
    model, tok = build_smoke_tiny_gpt2(seed=29, prefer_hf_gpt2=False)
    model.eval()
    dex = eval_der[0]

    n_o = make_full_state_oracle_note(dex, view="orig")
    n_d = make_full_state_oracle_note(dex, view="deranged")
    n_s = make_full_state_oracle_note(dex, view="swapped")
    batched = evaluate_deranged_arms(model, tok, dex, n_o, n_d, n_s, device="cpu")

    for br in dex.branches:
        for arm_name, note_txt, bg_txt in (
            ("local_only", None, None),
            ("full_context", None, dex.background),
            ("note_matched", n_o, None),
            ("note_deranged", n_d, None),
            ("note_swapped", n_s, None),
        ):
            single = score_continuation_nll(
                model, tok, format_reader_prompt(note_txt, bg_txt, br.local_prefix), br.target, device="cpu"
            )
            got = getattr(batched[br.branch_id], arm_name)
            assert abs(single.total_logprob - got.total_logprob) < 1e-4

    # Greedy cap prefix-slicing parity: decoding 12 tokens and slicing [:4], [:8] == decoding 4, 8 directly.
    ctx = [65, 66, 67, 68, 69, 70]
    ids12, _, _ = generate_token_continuation(model, tok, ctx, 12, greedy=True)
    ids4, _, _ = generate_token_continuation(model, tok, ctx, 4, greedy=True)
    ids8, _, _ = generate_token_continuation(model, tok, ctx, 8, greedy=True)
    assert ids12[:4] == ids4
    assert ids12[:8] == ids8

    # Batched greedy parity (`n_samples=3` matches single-sequence `generate_token_continuation`).
    batch_res = generate_batch_continuations_same_prompt(model, tok, ctx, 6, n_samples=3, greedy=True)
    ids6, _, _ = generate_token_continuation(model, tok, ctx, 6, greedy=True)
    assert all(emitted == ids6 for emitted, _, _ in batch_res)

    # Verify transformers 5.x `cache` / 4.x `past_key_values` batched KV caching on Qwen2 if installed.
    try:
        import transformers
    except ImportError:
        transformers = None
    if transformers is not None:
        q_cfg = transformers.Qwen2Config(
            vocab_size=tok.vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        torch.manual_seed(92)
        q_model = transformers.Qwen2ForCausalLM(q_cfg).eval()
        widths: list[int] = []
        orig_fwd = q_model.forward

        def _spy(*a: Any, **kw: Any) -> Any:
            inp = kw.get("input_ids", a[0] if a else None)
            if inp is not None:
                widths.append(int(inp.shape[1]))
            return orig_fwd(*a, **kw)

        q_model.forward = functools.wraps(orig_fwd)(_spy)  # type: ignore[method-assign]
        b_out = generate_batch_continuations_same_prompt(q_model, tok, ctx, 4, n_samples=3, greedy=True)
        q_model.forward = orig_fwd  # type: ignore[method-assign]
        s_out, _, _ = generate_token_continuation(q_model, tok, ctx, 4, greedy=True)
        assert widths[0] == len(ctx) and all(w == 1 for w in widths[1:])
        assert all(emitted == s_out for emitted, _, _ in b_out)


# ---------------------------------------------------------------------------
# 5. Stage 0 Kill Gate Triggers, Strict Stage 1 Blocking & Stage 1 Final Gate
# ---------------------------------------------------------------------------


def _mock_arm(vs_local: float, vs_deranged: float, per_ex_der: list[float] | None = None) -> dict[str, Any]:
    return {
        "summary": {
            "vs_local": {"mean_log_gain": vs_local},
            "vs_deranged": {"mean_log_gain": vs_deranged},
            "per_example_vs_deranged": per_ex_der if per_ex_der is not None else [vs_deranged] * 10,
            "per_example_vs_local": [vs_local] * 10,
        },
        "note_diversity": {"unique_note_fraction": 0.95},
    }


def test_stage0_kill_gate_triggers_and_strict_stage1_blocking(shm_dir: Path) -> None:
    # Passing scenario: all 3 kill checks clear cleanly.
    passing_arms = {
        "palette_only_oracle": _mock_arm(4.0, 0.0),
        "full_state_oracle": _mock_arm(6.5, 2.5),
        "best_of_8_raw_16tok_spans": _mock_arm(3.0, 0.3),
        "base_writer_cap16": _mock_arm(2.4, 0.4),
        "bon_multi_cap16": _mock_arm(5.2, 0.9),
        "bon_multi_cap32": _mock_arm(5.8, 1.3),
        "bon_multi_cap64": _mock_arm(6.0, 1.6),
    }
    g_pass = evaluate_stage0_kill_gate(passing_arms, caps=(16, 32, 64))
    assert g_pass["passed"] is True
    assert g_pass["verdict"] == Stage0Verdict.PASSED.value

    # Trigger Kill (i): insufficient oracle binding headroom (< 0.50 on vs_deranged).
    k1 = dict(passing_arms, full_state_oracle=_mock_arm(6.5, 0.40))
    g_k1 = evaluate_stage0_kill_gate(k1, caps=(16, 32, 64))
    assert g_k1["passed"] is False and g_k1["kill_i_insufficient_headroom"]["triggered"] is True

    # Trigger Kill (ii): best_of_8_raw_16tok_spans within 0.25 of BoN-Multi(16) on BOTH axes.
    k2 = dict(passing_arms, best_of_8_raw_16tok_spans=_mock_arm(5.05, 0.75))
    g_k2 = evaluate_stage0_kill_gate(k2, caps=(16, 32, 64))
    assert g_k2["passed"] is False and g_k2["kill_ii_raw_spans_match_bon16"]["triggered"] is True

    # Trigger Kill (iii): BoN-Multi(32/64) fails to gain >= 0.25 on vs_deranged over base_writer(16).
    k3 = dict(
        passing_arms,
        bon_multi_cap32=_mock_arm(5.8, 0.55),
        bon_multi_cap64=_mock_arm(6.0, 0.60),
    )
    g_k3 = evaluate_stage0_kill_gate(k3, caps=(16, 32, 64))
    assert g_k3["passed"] is False and g_k3["kill_iii_long_bon_no_deranged_gain"]["triggered"] is True

    # Strict `--stage0-gate-json` blocking: failed Stage 0 JSON MUST refuse to run Stage 1!
    failed_gate_json = shm_dir / "failed_stage0.json"
    failed_gate_json.write_text(
        json.dumps({"stage0": {"stage0_gate": g_k1}}), encoding="utf-8"
    )
    s1_out = shm_dir / "blocked_stage1.json"
    blocked = run_cli(
        parse_args(
            [
                "--stage",
                "stage1_contrastive",
                "--mode",
                "synthetic_smoke",
                "--stage0-gate-json",
                str(failed_gate_json),
                "--stage1-output-json",
                str(s1_out),
                "--device",
                "cpu",
            ]
        )
    )
    assert blocked["stage1"]["held_by_stage0_gate"] is True
    assert blocked["decision"]["verdict"] == Stage1Verdict.HELD_BY_STAGE0_GATE.value
    assert blocked["stage1"]["cells"] == []
    assert detect_metrics_schema(blocked) == "diagnostic_summary"

    # Missing `--stage0-gate-json` MUST also block Stage 1 cleanly!
    missing_gate = run_cli(
        parse_args(
            [
                "--stage",
                "stage1_contrastive",
                "--mode",
                "synthetic_smoke",
                "--device",
                "cpu",
            ]
        )
    )
    assert missing_gate["stage1"]["held_by_stage0_gate"] is True
    assert missing_gate["decision"]["verdict"] == Stage1Verdict.HELD_BY_STAGE0_GATE.value

    # Stage 1 final Track 3 kill gate check (pass vs fail when trailing raw spans or total_nll).
    raw_ref_sum = _mock_arm(3.0, 0.5, [0.5] * 20)["summary"]
    good_cell = {
        "reader_integrity": {"reader_frozen_verified": True},
        "step_parity": {"steps_matched": True},
        "base_writer_eval": _mock_arm(2.4, 0.4, [0.4] * 20),
        "total_nll_exit_eval": _mock_arm(5.0, 0.45, [0.45] * 20),
        "sibling_contrastive_exit_eval": _mock_arm(4.8, 1.10, [1.10] * 20),
    }
    fg_pass = evaluate_stage1_final_gate(
        {16: [good_cell]},
        raw_span_baseline_summary=raw_ref_sum,
        thresholds=Stage1FinalGateThresholds(bootstrap_resamples=200),
    )
    assert fg_pass["passed"] is True
    assert fg_pass["passing_caps"] == [16]

    # If contrastive trails total_nll on vs_deranged -> Track 3 closes!
    bad_cell = dict(good_cell, total_nll_exit_eval=_mock_arm(5.0, 1.25, [1.25] * 20))
    fg_fail = evaluate_stage1_final_gate(
        {16: [bad_cell]},
        raw_span_baseline_summary=raw_ref_sum,
        thresholds=Stage1FinalGateThresholds(bootstrap_resamples=200),
    )
    assert fg_fail["passed"] is False
    assert fg_fail["verdict"] == Stage1Verdict.TRACK3_CLOSED_KILL_GATE.value


# ---------------------------------------------------------------------------
# 6. End-to-End Synthetic Smoke Tests (Stage 0, Both-Blocked, & Stage 1 Passed Gate)
# ---------------------------------------------------------------------------


def test_synthetic_smoke_stage0_and_stage1_end_to_end(shm_dir: Path) -> None:
    # A. Stage 0 synthetic smoke (`tiny-gpt2`, CPU, writes JSON + report in `/dev/shm`)
    s0_json = shm_dir / "exp092_stage0_smoke.json"
    s0_payload = run_cli(
        parse_args(
            [
                "--stage",
                "stage0_gate",
                "--mode",
                "synthetic_smoke",
                "--device",
                "cpu",
                "--stage0-output-json",
                str(s0_json),
            ]
        )
    )
    assert s0_json.exists()
    assert s0_json.with_name(s0_json.stem + "_report.md").exists()
    loaded_s0 = json.loads(s0_json.read_text(encoding="utf-8"))
    assert detect_metrics_schema(loaded_s0) == "diagnostic_summary"
    assert loaded_s0["exp_id"] == "EXP-092"
    assert loaded_s0["stage0"]["derangement_invariants"]["all_palette_identical"] is True
    assert loaded_s0["stage0"]["derangement_invariants"]["all_zero_bindings_unchanged"] is True
    for req_arm in (
        "palette_only_oracle",
        "full_state_oracle",
        "best_of_8_raw_16tok_spans",
        "oracle_best_raw_16tok_span",
        "base_writer_cap4",
        "bon_multi_cap4",
        "bon_multi_cap8",
        "bon_multi_cap12",
    ):
        assert req_arm in loaded_s0["stage0"]["arms"]

    # B. `--stage both` on random tiny-gpt2 naturally fails Stage 0 gate and MUST block Stage 1!
    both_json = shm_dir / "exp092_both_smoke.json"
    both_payload = run_cli(
        parse_args(
            [
                "--stage",
                "both",
                "--mode",
                "synthetic_smoke",
                "--device",
                "cpu",
                "--output-json",
                str(both_json),
            ]
        )
    )
    assert both_payload["decision"]["stage0_gate_passed"] is False
    assert both_payload["decision"]["stage1_held_by_stage0_gate"] is True
    assert both_payload["decision"]["verdict"] == Stage1Verdict.HELD_BY_STAGE0_GATE.value

    # C. Stage 1 synthetic smoke unlocked by an explicit passing Stage 0 gate JSON
    passing_gate_json = shm_dir / "passed_stage0.json"
    passing_gate_json.write_text(
        json.dumps(
            {
                "stage0": {
                    "stage0_gate": {
                        "passed": True,
                        "verdict": Stage0Verdict.PASSED.value,
                    },
                    "arms": {
                        "best_of_8_raw_16tok_spans": loaded_s0["stage0"]["arms"]["best_of_8_raw_16tok_spans"]
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    s1_json = shm_dir / "exp092_stage1_smoke.json"
    s1_payload = run_cli(
        parse_args(
            [
                "--stage",
                "stage1_contrastive",
                "--mode",
                "synthetic_smoke",
                "--stage0-gate-json",
                str(passing_gate_json),
                "--device",
                "cpu",
                "--stage1-output-json",
                str(s1_json),
            ]
        )
    )
    assert s1_json.exists()
    assert s1_json.with_name(s1_json.stem + "_report.md").exists()
    loaded_s1 = json.loads(s1_json.read_text(encoding="utf-8"))
    assert detect_metrics_schema(loaded_s1) == "diagnostic_summary"
    assert loaded_s1["stage1"]["held_by_stage0_gate"] is False
    assert loaded_s1["stage1"]["reader_integrity"]["reader_frozen_verified"] is True
    assert len(loaded_s1["stage1"]["cells"]) == 2  # caps 4 and 8
    for cell in loaded_s1["stage1"]["cells"]:
        assert cell["reader_integrity"]["reader_frozen_verified"] is True
        assert cell["step_parity"]["steps_matched"] is True
        assert cell["step_parity"]["contrastive_optimizer_steps"] > 0
        assert cell["step_parity"]["total_nll_optimizer_steps"] > 0
        assert "contrastive_minus_base_vs_deranged" in cell["paired_comparisons"]
        assert "contrastive_minus_total_nll_vs_deranged" in cell["paired_comparisons"]
