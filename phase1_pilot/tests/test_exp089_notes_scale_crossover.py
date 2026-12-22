"""L0 unit, parity, DE-030 regression, and L1 smoke tests for EXP-089."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_pilot.search_notes import (
    BranchTarget,
    ContinuationScore,
    NoteExample,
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
    FilteredNoteItem,
    FrozenLoRABaseReader,
    build_tiny_gpt2,
    freeze_model_strict,
    generate_token_continuation,
    inject_writer_lora,
    sft_writer_step,
)
from scripts.exp089_notes_scale_crossover import (
    _BURIED_EVAL_HEAD_DISTRACTORS,
    _BURIED_EVAL_TAIL_DISTRACTORS,
    _BURIED_TRAIN_HEAD_DISTRACTORS,
    _BURIED_TRAIN_TAIL_DISTRACTORS,
    ExtendedNoteArmScores,
    RegimeChoice,
    Stage1GateThresholds,
    Stage2ExItConfig,
    StaticSliceChoice,
    WriterPromptStyle,
    build_regime_a_tight,
    build_regime_b_buried_mid,
    build_smoke_tiny_gpt2,
    evaluate_crossover_gate,
    evaluate_extended_note_arms,
    evaluate_writer_extended,
    format_exp089_writer_prompt,
    make_literal_head,
    make_literal_tail,
    parse_args,
    run_cli,
    run_stage2_exit_regime,
    select_best_static_slice_on_train,
    summarize_extended_records,
)
from scripts.log_experiment import detect_metrics_schema


# ---------------------------------------------------------------------------
# Independent State-Tracking Story Parser (Verifies Story <-> Label Exactness)
# ---------------------------------------------------------------------------


def _solve_story_with_distractors(story: str, obj_0: str, obj_1: str, noun: str) -> dict[str, str]:
    sentences = [s.strip() for s in story.split(".") if s.strip()]
    loc: dict[str, str] = {}
    init_found = False
    for sent in sentences:
        if not init_found:
            init_matches = re.findall(rf"the (\w+) in the (\w+) {re.escape(noun)}", sent)
            if len(init_matches) == 2:
                for obj, color in init_matches:
                    loc[obj] = color
                init_found = True
                continue
        m_move = re.search(
            rf"(?:moves|places) the (\w+) (?:to|into) the (\w+) {re.escape(noun)}",
            sent,
        )
        if m_move:
            loc[m_move.group(1)] = m_move.group(2)
            continue
        m_swap = re.search(
            rf"(?:between the|in the) (\w+) {re.escape(noun)} "
            rf"(?:and the|with everything in the) (\w+) {re.escape(noun)}",
            sent,
        )
        if m_swap:
            ca, cb = m_swap.group(1), m_swap.group(2)
            for obj in list(loc.keys()):
                if loc[obj] == ca:
                    loc[obj] = cb
                elif loc[obj] == cb:
                    loc[obj] = ca
    assert init_found, f"Initial placement sentence missing from story: {story!r}"
    assert obj_0 in loc and obj_1 in loc
    return loc


# ---------------------------------------------------------------------------
# 1. Regime A (`tight`) & Regime B (`buried_mid`) Integrity & Anti-Shortcut Tests
# ---------------------------------------------------------------------------


def test_regimes_disjointness_counterfactual_and_buried_mid_defeats_head_and_tail() -> None:
    bundle_a = build_regime_a_tight(n_train=30, n_eval=40, seed=8901)
    bundle_b = build_regime_b_buried_mid(n_train=30, n_eval=40, seed=8901)

    # All buried_mid distractor pools must be train/eval-disjoint and contain ZERO
    # object, color, container-noun, or move/swap action terms.
    forbidden = set(
        _TRAIN_OBJECTS
        + _EVAL_OBJECTS
        + _TRAIN_COLORS
        + _EVAL_COLORS
        + _TRAIN_CONTAINERS
        + _EVAL_CONTAINERS
        + ("puts", "moves", "places", "swaps", "exchanges")
    )
    train_pads = set(_BURIED_TRAIN_HEAD_DISTRACTORS) | set(_BURIED_TRAIN_TAIL_DISTRACTORS)
    eval_pads = set(_BURIED_EVAL_HEAD_DISTRACTORS) | set(_BURIED_EVAL_TAIL_DISTRACTORS)
    assert train_pads.isdisjoint(eval_pads)
    for tmpl in train_pads | eval_pads:
        words = set(re.findall(r"[a-z]+", tmpl.lower()))
        assert words.isdisjoint(forbidden), f"Distractor leaks state vocab: {words & forbidden} in {tmpl!r}"

    # Verify both regimes: disjoint train/eval vocab, independent state parsing,
    # single-object counterfactual invariance, and zero leakage in writer prompts.
    for bundle in (bundle_a, bundle_b):
        for key in ("actor", "obj_0", "obj_1", "noun", "target_0", "target_1"):
            tr_vals = {ex.metadata[key] for ex in bundle.train_examples}
            ev_vals = {ex.metadata[key] for ex in bundle.eval_examples}
            assert tr_vals.isdisjoint(ev_vals), f"{bundle.regime.value} overlap on {key}"

        for ex in bundle.eval_examples:
            obj_0, obj_1 = ex.metadata["obj_0"], ex.metadata["obj_1"]
            noun = ex.metadata["noun"]
            parsed = _solve_story_with_distractors(ex.background, obj_0, obj_1, noun)
            cf_parsed = _solve_story_with_distractors(ex.counterfactual_background, obj_0, obj_1, noun)
            assert parsed[obj_0] == ex.metadata["target_0"] == ex.branches[0].target.strip()
            assert parsed[obj_1] == ex.metadata["target_1"] == ex.branches[1].target.strip()
            assert cf_parsed[obj_0] != parsed[obj_0]
            assert cf_parsed[obj_1] == parsed[obj_1]

            wp = format_exp089_writer_prompt(ex.background, style=WriterPromptStyle.CONCISE)
            assert ex.branches[0].local_prefix not in wp
            assert ex.branches[1].local_prefix not in wp

    # Regime B specific guarantees:
    # (1) Longer background (mean >= 900 chars -> >= 180 Qwen2.5 tokens at ~4.6 chars/tok).
    # (2) Neither a 96-char (~16-20 tok) literal_head nor literal_tail sees ANY color/object/container.
    mean_chars_b = sum(len(ex.background) for ex in bundle_b.eval_examples) / len(bundle_b.eval_examples)
    assert mean_chars_b >= 900.0
    for ex in bundle_b.eval_examples:
        head_96 = make_literal_head(ex.background, 96)
        tail_96 = make_literal_tail(ex.background, 96)
        assert len(head_96) <= 96 and ex.background.startswith(head_96)
        assert len(tail_96) <= 96 and ex.background.endswith(tail_96)
        assert set(re.findall(r"[a-z]+", head_96.lower())).isdisjoint(forbidden)
        assert set(re.findall(r"[a-z]+", tail_96.lower())).isdisjoint(forbidden)


# ---------------------------------------------------------------------------
# 2. Fair Verbatim Controls, <1e-4 Single-vs-Batch Parity, & Zero KV Leakage
# ---------------------------------------------------------------------------


def test_extended_arms_single_vs_batch_parity_and_train_static_selection() -> None:
    model, tok = build_tiny_gpt2(seed=42, prefer_hf_gpt2=False)
    model.eval()

    bg_sentinel = "SENTINEL_BG_ONLY_89"
    ex = NoteExample(
        example_id="parity_0",
        domain=RegimeChoice.STATE_TRACKING_BURIED_MID.value,
        background=f"{bg_sentinel} Asha puts gem in silver tin and token in brown tin. Finally she swaps them.",
        counterfactual_background="Asha puts gem in purple tin and token in brown tin. Finally she swaps them.",
        branches=(
            BranchTarget("branch_0", "To retrieve the gem, Asha looks inside the", " brown"),
            BranchTarget("branch_1", "To retrieve the token, Asha looks inside the", " silver"),
        ),
        metadata={"edited_branch": "branch_0", "unedited_branch": "branch_1"},
    )
    note = "gem: brown tin; token: silver tin"
    swapped = "gem: purple tin; token: silver tin"

    # Spy on forward calls to assert use_cache=False and zero background sentinel in [Z, L].
    recorded: list[dict[str, Any]] = []

    class _SpyLM(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.config = inner.config

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
            past_key_values: Any = None,
        ) -> Any:
            recorded.append(
                {
                    "input_ids": input_ids.detach().cpu(),
                    "attention_mask": None if attention_mask is None else attention_mask.detach().cpu(),
                    "use_cache": use_cache,
                    "past_key_values": past_key_values,
                }
            )
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=use_cache,
                past_key_values=past_key_values,
            )

    spy = _SpyLM(model).eval()
    arms = evaluate_extended_note_arms(
        spy,
        tok,
        ex,
        note,
        swapped,
        best_static_slice=StaticSliceChoice.LITERAL_TAIL,
        device="cpu",
    )
    assert all(c["use_cache"] is False and c["past_key_values"] is None for c in recorded)
    assert arms["branch_0"].literal_best_static == arms["branch_0"].literal_tail
    assert arms["branch_1"].literal_best_static == arms["branch_1"].literal_tail

    # Verify < 1e-4 parity against individual single-sequence `score_continuation_nll` calls.
    head_ex = make_literal_head(ex.background, len(note.strip()))
    tail_ex = make_literal_tail(ex.background, len(note.strip()))
    for br in ex.branches:
        expected_prompts = {
            "local_only": format_reader_prompt(None, None, br.local_prefix),
            "full_context": format_reader_prompt(None, ex.background, br.local_prefix),
            "literal_head": format_reader_prompt(head_ex, None, br.local_prefix),
            "literal_tail": format_reader_prompt(tail_ex, None, br.local_prefix),
            "note_matched": format_reader_prompt(note, None, br.local_prefix),
            "note_swapped": format_reader_prompt(swapped, None, br.local_prefix),
            "full_plus_note": format_reader_prompt(note, ex.background, br.local_prefix),
        }
        for arm_name, prompt in expected_prompts.items():
            single = score_continuation_nll(model, tok, prompt, br.target, device="cpu")
            batched = getattr(arms[br.branch_id], arm_name)
            assert abs(single.total_logprob - batched.total_logprob) < 1e-4
            assert abs(single.first_token_logprob - batched.first_token_logprob) < 1e-4
            if arm_name in ("local_only", "note_matched", "note_swapped"):
                assert bg_sentinel not in prompt

    # Verify train-only static slice selection chooses between head and tail cleanly.
    bundle = build_regime_a_tight(n_train=3, n_eval=2, seed=8901)
    sel = select_best_static_slice_on_train(model, tok, bundle.train_examples, max_note_chars=48)
    assert sel["selected_slice"] in (
        StaticSliceChoice.LITERAL_HEAD.value,
        StaticSliceChoice.LITERAL_TAIL.value,
    )
    expected_choice = (
        StaticSliceChoice.LITERAL_TAIL.value
        if sel["train_mean_tail_logprob"] > sel["train_mean_head_logprob"] + 1e-12
        else StaticSliceChoice.LITERAL_HEAD.value
    )
    assert sel["selected_slice"] == expected_choice


# ---------------------------------------------------------------------------
# 3. Summary Arithmetic, McNemar, & Crossover Gate Rejects Head-Only Cheating
# ---------------------------------------------------------------------------


def _cs(total: float) -> ContinuationScore:
    return ContinuationScore(total_logprob=total, mean_logprob=total, n_tokens=1, first_token_logprob=total)


def test_crossover_gate_requires_beating_both_head_and_tail_at_tight_compression() -> None:
    def _mk_records(n: int, *, tail_strong: bool) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for i in range(n):
            tail_val = -1.5 if tail_strong else -4.0
            recs.append(
                {
                    "example_id": f"ex_{i}",
                    "metadata": {"edited_branch": "branch_0", "unedited_branch": "branch_1"},
                    "arms": {
                        "branch_0": ExtendedNoteArmScores(
                            local_only=_cs(-6.0),
                            full_context=_cs(-1.0),
                            literal_head=_cs(-4.5),
                            literal_tail=_cs(tail_val),
                            literal_best_static=_cs(tail_val if tail_strong else -4.5),
                            note_matched=_cs(-2.0),
                            note_swapped=_cs(-5.5),
                            full_plus_note=_cs(-1.0),
                        ),
                        "branch_1": ExtendedNoteArmScores(
                            local_only=_cs(-6.0),
                            full_context=_cs(-1.0),
                            literal_head=_cs(-4.5),
                            literal_tail=_cs(tail_val),
                            literal_best_static=_cs(tail_val if tail_strong else -4.5),
                            note_matched=_cs(-2.0),
                            note_swapped=_cs(-2.0),
                            full_plus_note=_cs(-1.0),
                        ),
                    },
                }
            )
        return recs

    # Case A: Beats BOTH literal_head AND literal_tail cleanly (n=12 -> McNemar p=2/4096 < 0.05).
    sum_pass = summarize_extended_records(_mk_records(12, tail_strong=False))
    assert sum_pass["vs_literal_head"]["net_rescues"] == 24
    assert sum_pass["vs_literal_tail"]["net_rescues"] == 24
    assert sum_pass["both_branches_beat_both_verbatim_rate"] == pytest.approx(1.0)
    assert sum_pass["swap_delta_edited_branch"] == pytest.approx(3.5)
    assert sum_pass["swap_delta_unedited_branch"] == pytest.approx(0.0)

    gate_pass = evaluate_crossover_gate(sum_pass, compression_ratio_tokens=0.12)
    assert gate_pass["passed"] is True

    # Case B: Compression violates |Z|/|B| <= 0.15 -> MUST fail gate.
    gate_uncompressed = evaluate_crossover_gate(sum_pass, compression_ratio_tokens=0.22)
    assert gate_uncompressed["passed"] is False
    assert gate_uncompressed["compression_ok"] is False

    # Case C: Beats literal_head strongly, but loses to literal_tail -> MUST fail gate!
    sum_head_only = summarize_extended_records(
        _mk_records(12, tail_strong=True),
        best_static_slice=StaticSliceChoice.LITERAL_TAIL,
    )
    gate_head_only = evaluate_crossover_gate(sum_head_only, compression_ratio_tokens=0.12)
    assert gate_head_only["beats_literal_head"]["passed"] is True
    assert gate_head_only["beats_literal_tail"]["passed"] is False
    assert gate_head_only["passed"] is False


# ---------------------------------------------------------------------------
# 4. DE-030 Regression (`eval()` / `zero_grad` / `cache` KV Cache) & Stage 2 Integrity
# ---------------------------------------------------------------------------


def test_de030_eval_mode_kv_cache_and_stage2_frozen_reader_and_gate_hold(tmp_path: Path) -> None:
    model, tok = build_smoke_tiny_gpt2(seed=17, prefer_hf_gpt2=False)
    model.config.use_cache = True
    inject_writer_lora(model, rank=4, alpha=8.0)
    reader = FrozenLoRABaseReader(model)
    freeze_model_strict(reader)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    item = FilteredNoteItem("ex0", (65, 66, 67, 68), (69, 70, 71), 1.0, 1.0, False)
    loss_val, n_tok = sft_writer_step(model, opt, [item], pad_id=tok.pad_token_id, device="cpu")
    assert loss_val > 0.0 and n_tok > 0
    assert not model.training
    assert model.config.use_cache is True
    assert all(p.grad is None for p in model.parameters())

    # Zero per-example train()/eval() mode transitions inside `evaluate_writer_extended`.
    bundle = build_regime_a_tight(n_train=2, n_eval=2, seed=8901)
    transitions = 0
    orig_train = model.train

    def _count_train(mode: bool = True) -> Any:
        nonlocal transitions
        if model.training != mode:
            transitions += 1
        return orig_train(mode)

    model.train = _count_train  # type: ignore[method-assign]
    _ = evaluate_writer_extended(
        model,
        reader,
        tok,
        bundle.eval_examples,
        best_static_slice=StaticSliceChoice.LITERAL_HEAD,
        max_note_tokens=4,
        greedy_eval=True,
        seed=5,
    )
    assert transitions == 0
    model.train = orig_train  # type: ignore[method-assign]

    # Verify `transformers 5.x` `cache` / `4.x` `past_key_values` KV-cache parity on Qwen2 if installed.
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
        torch.manual_seed(89)
        q_model = transformers.Qwen2ForCausalLM(q_cfg).eval()
        ctx = [12, 24, 36, 48, 60]
        widths: list[int] = []
        orig_fwd = q_model.forward

        def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
            inp = kwargs.get("input_ids", args[0] if args else None)
            if inp is not None:
                widths.append(int(inp.shape[1]))
            return orig_fwd(*args, **kwargs)

        q_model.forward = functools.wraps(orig_fwd)(_spy_fwd)  # type: ignore[method-assign]
        emitted_kv, steps_kv, _ = generate_token_continuation(q_model, tok, ctx, 4, greedy=True)
        assert steps_kv >= 2 and widths[0] == len(ctx) and all(w == 1 for w in widths[1:])
        with torch.no_grad():
            cur = torch.tensor([ctx], dtype=torch.long)
            ref: list[int] = []
            for _ in range(4):
                nxt = int(
                    torch.argmax(
                        orig_fwd(input_ids=cur, attention_mask=torch.ones_like(cur), use_cache=False).logits[0, -1, :].float()
                    ).item()
                )
                if nxt == tok.eos_token_id:
                    break
                ref.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        assert emitted_kv == ref

    # Verify Stage 2 shared-LoRA ExIt maintains strict frozen reader SHA-256 & step parity.
    fresh_model, fresh_tok = build_smoke_tiny_gpt2(seed=23, prefer_hf_gpt2=False)
    s2 = run_stage2_exit_regime(
        fresh_model,
        fresh_tok,
        bundle,
        Stage2ExItConfig(
            num_rounds=1,
            budget_tokens=8,
            max_note_tokens=4,
            batch_size=2,
            max_steps_per_round=2,
            lora_rank=4,
            lora_alpha=8.0,
            margin_threshold=-1e9,  # force positive selection so SFT steps execute on random tiny model
        ),
        device="cpu",
        seed=8901,
    )
    assert s2["reader_integrity"]["reader_frozen_verified"] is True
    assert s2["step_parity"]["steps_matched"] is True
    assert s2["step_parity"]["total_exit_optimizer_steps"] > 0
    assert "copy_token_coverage" in s2["final_exit_writer_eval"]["verbatim_copy_metrics"]

    # Verify `--stage1-gate-json` enforces Stage 1 stop-loss and holds Stage 2 cleanly.
    failed_gate_path = tmp_path / "failed_stage1.json"
    failed_gate_path.write_text(
        json.dumps(
            {
                "stage1": {
                    "stage1_gate": {
                        "passed": False,
                        "hypothesis_verdict": "H0_VERBATIM_STILL_WINS_AT_7B_HOLD_STAGE2",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    hold_args = parse_args(
        [
            "--mode",
            "stage2",
            "--stage2-model",
            "tiny-gpt2",
            "--stage1-gate-json",
            str(failed_gate_path),
            "--n-train",
            "2",
            "--n-eval",
            "2",
            "--device",
            "cpu",
        ]
    )
    hold_payload = run_cli(hold_args)
    assert hold_payload["stage2"]["held_by_stage1_gate"] is True
    assert hold_payload["decision"]["verdict"] == "STAGE2_HELD_BY_STAGE1_STOP_LOSS"
    assert hold_payload["decision"]["regimes_evaluated"] == []

    # Verify partial-pass `--stage1-gate-json` filters Stage 2 strictly to passing regimes only.
    partial_gate_path = tmp_path / "partial_stage1.json"
    partial_gate_path.write_text(
        json.dumps(
            {
                "stage1": {
                    "stage1_gate": {
                        "passed": True,
                        "passed_regimes": [RegimeChoice.STATE_TRACKING_BURIED_MID.value],
                        "failed_regimes": [RegimeChoice.STATE_TRACKING_TIGHT.value],
                        "hypothesis_verdict": "H2_BURIED_MID_ONLY_CROSSOVER_PASSED",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    partial_args = parse_args(
        [
            "--mode",
            "stage2",
            "--regimes",
            f"{RegimeChoice.STATE_TRACKING_TIGHT.value},{RegimeChoice.STATE_TRACKING_BURIED_MID.value}",
            "--stage2-model",
            "tiny-gpt2",
            "--stage1-gate-json",
            str(partial_gate_path),
            "--n-train",
            "2",
            "--n-eval",
            "2",
            "--budget-tokens",
            "8",
            "--max-note-tokens",
            "4",
            "--rounds",
            "1",
            "--max-steps-per-round",
            "1",
            "--device",
            "cpu",
        ]
    )
    partial_payload = run_cli(partial_args)
    assert partial_payload["stage2"]["held_by_stage1_gate"] is False
    assert set(partial_payload["stage2"]["regimes"].keys()) == {
        RegimeChoice.STATE_TRACKING_BURIED_MID.value
    }
    assert partial_payload["stage2"]["skipped_failed_stage1_regimes"] == [
        RegimeChoice.STATE_TRACKING_TIGHT.value
    ]
    assert partial_payload["decision"]["regimes_evaluated"] == [
        RegimeChoice.STATE_TRACKING_BURIED_MID.value
    ]

    # Requesting ONLY a failed regime against a partial-pass gate must hold Stage 2 cleanly.
    mismatch_args = parse_args(
        [
            "--mode",
            "stage2",
            "--regimes",
            RegimeChoice.STATE_TRACKING_TIGHT.value,
            "--stage2-model",
            "tiny-gpt2",
            "--stage1-gate-json",
            str(partial_gate_path),
            "--n-train",
            "2",
            "--n-eval",
            "2",
            "--device",
            "cpu",
        ]
    )
    mismatch_payload = run_cli(mismatch_args)
    assert mismatch_payload["stage2"]["held_by_stage1_gate"] is True
    assert mismatch_payload["stage2"]["skipped_failed_stage1_regimes"] == [
        RegimeChoice.STATE_TRACKING_TIGHT.value
    ]
    assert mismatch_payload["decision"]["verdict"] == "STAGE2_HELD_BY_STAGE1_STOP_LOSS"
    assert mismatch_payload["decision"]["regimes_evaluated"] == []


# ---------------------------------------------------------------------------
# 5. Fast End-to-End L1 Smoke (`tiny-gpt2`, Both Regimes, Diagnostic Schema)
# ---------------------------------------------------------------------------


def test_cli_smoke_end_to_end_both_regimes_and_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "exp089_smoke.json"
    args = parse_args(
        [
            "--mode",
            "smoke",
            "--seed",
            "8901",
            "--n-train",
            "2",
            "--n-eval",
            "2",
            "--budget-tokens",
            "16",
            "--max-note-tokens",
            "4",
            "--rounds",
            "1",
            "--max-steps-per-round",
            "1",
            "--device",
            "cpu",
            "--output-json",
            str(out_json),
        ]
    )
    payload = run_cli(args)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert detect_metrics_schema(loaded) == "diagnostic_summary"
    assert loaded["exp_id"] == "EXP-089"
    assert loaded["decision"]["verdict"] == "EXP089_SMOKE_L1_PASS"

    expected_regimes = {
        RegimeChoice.STATE_TRACKING_TIGHT.value,
        RegimeChoice.STATE_TRACKING_BURIED_MID.value,
    }
    assert set(loaded["stage1"]["per_model"]["tiny-gpt2"]["regimes"].keys()) == expected_regimes
    assert set(loaded["stage1"]["per_model"]["tiny-gpt2-alt"]["regimes"].keys()) == expected_regimes
    assert set(loaded["stage2"]["regimes"].keys()) == expected_regimes
    for rk in expected_regimes:
        s2_r = loaded["stage2"]["regimes"][rk]
        assert s2_r["reader_integrity"]["reader_frozen_verified"] is True
        assert s2_r["step_parity"]["steps_matched"] is True
        s1_r = loaded["stage1"]["per_model"]["tiny-gpt2-alt"]["regimes"][rk]
        assert "vs_literal_head" in s1_r["bon_multi"]["arm_summary"]
        assert "vs_literal_tail" in s1_r["bon_multi"]["arm_summary"]
        assert "vs_literal_best_static" in s1_r["bon_multi"]["arm_summary"]
    assert len(payload["arms"]) >= 10
