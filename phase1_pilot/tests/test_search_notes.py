"""L0 unit tests for `phase1_pilot.search_notes` (EXP-079 benchmark & scoring engine)."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_pilot.config import ModelConfig
from phase1_pilot.models import LlamaLM
from phase1_pilot.search_notes import (
    BranchTarget,
    ContinuationScore,
    NoteArmScores,
    NoteExample,
    StateTrackingConfig,
    build_python_bg_dataset,
    evaluate_note_arms,
    format_reader_prompt,
    generate_state_tracking_dataset,
    make_literal_excerpt,
    score_continuation_nll,
    score_continuations_batch,
    summarize_eval_records,
)
from tests.conftest import FakeHFTokenizer


class _TinyLlamaHFAdapter(nn.Module):
    """Minimal HF-compatible CausalLM adapter for bare CPU `.venv` (no transformers needed)."""

    def __init__(self, vocab_size: int = 320, max_seq_len: int = 512) -> None:
        super().__init__()
        torch.manual_seed(79)
        self.config = ModelConfig(
            vocab_size=vocab_size,
            n_layers=2,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
            max_seq_len=max_seq_len,
            dropout=0.0,
        )
        self.lm = LlamaLM(self.config)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: Any = None,
    ):
        assert past_key_values is None
        return self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=use_cache,
        )


def _make_tiny_gpt2_and_tokenizer() -> tuple[nn.Module, FakeHFTokenizer]:
    """Randomly initialized tiny local HuggingFace GPT2LMHeadModel (zero network)."""
    transformers = pytest.importorskip("transformers")
    tok = FakeHFTokenizer(native_pad_is_eos=True)
    torch.manual_seed(79)
    cfg = transformers.GPT2Config(
        vocab_size=len(tok) + 16,
        n_positions=512,
        n_embd=32,
        n_layer=2,
        n_head=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    model = transformers.GPT2LMHeadModel(cfg).eval()
    return model, tok


def _independently_solve_story(
    story: str,
    obj_0: str,
    obj_1: str,
    noun: str,
    *,
    expected_n_objects: int = 2,
    allow_distractors: bool = False,
) -> dict[str, str]:
    """Independent text parser verifying that rendered English matches recorded state."""
    sentences = [s.strip() for s in story.split(".") if s.strip()]
    loc: dict[str, str] = {}

    init_matches = re.findall(
        rf"the (\w+) in the (\w+) {re.escape(noun)}", sentences[0]
    )
    assert len(init_matches) == expected_n_objects, (
        f"unexpected init sentence ({len(init_matches)} != {expected_n_objects}): {sentences[0]!r}"
    )
    for obj, color in init_matches:
        loc[obj] = color

    for sent in sentences[1:]:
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
        if m_swap is not None:
            ca, cb = m_swap.group(1), m_swap.group(2)
            for obj in list(loc.keys()):
                if loc[obj] == ca:
                    loc[obj] = cb
                elif loc[obj] == cb:
                    loc[obj] = ca
            continue
        assert allow_distractors, f"unrecognized event sentence: {sent!r}"

    assert obj_0 in loc and obj_1 in loc
    return loc


def _dataset_sha256(examples: list[NoteExample]) -> str:
    blob = json.dumps([asdict(ex) for ex in examples], sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def test_state_tracking_disjointness_counterfactual_and_anti_shortcut() -> None:
    # Regression fingerprint: defaults MUST reproduce EXP-079 byte-identically.
    tr_small, ev_small = generate_state_tracking_dataset(n_train=3, n_eval=3, seed=0)
    assert (
        _dataset_sha256(tr_small + ev_small)
        == "1b2df053c7b275c92145b41b382593488351085a52bce072d677f8047125af62"
    )
    tr_79, ev_79 = generate_state_tracking_dataset(n_train=100, n_eval=100, seed=7901)
    assert (
        _dataset_sha256(tr_79 + ev_79)
        == "ec447f4d8383f1402ffa94d573f2aff0a6af50ea813826bab996df8c9db9a065"
    )

    train_a, eval_a = generate_state_tracking_dataset(n_train=120, n_eval=120, seed=13)
    train_b, eval_b = generate_state_tracking_dataset(n_train=120, n_eval=120, seed=13)
    assert train_a == train_b
    assert eval_a == eval_b
    assert len(train_a) == 120 and len(eval_a) == 120

    # Strict vocabulary disjointness between train and eval splits.
    for key in ("actor", "obj_0", "obj_1", "noun", "target_0", "target_1"):
        train_vals = {ex.metadata[key] for ex in train_a}
        eval_vals = {ex.metadata[key] for ex in eval_a}
        assert train_vals.isdisjoint(eval_vals), f"train/eval overlap on {key}"

    first_hits = [0, 0]
    last_hits = [0, 0]
    last_obj_mention_hits = [0, 0]
    same_container_count = 0

    for ex in eval_a:
        assert ex.domain == "state_tracking"
        assert [b.branch_id for b in ex.branches] == ["branch_0", "branch_1"]
        assert ex.background != ex.counterfactual_background

        obj_0, obj_1 = ex.metadata["obj_0"], ex.metadata["obj_1"]
        noun = ex.metadata["noun"]
        palette = set(ex.metadata["containers"].split(","))

        # Independently parse BOTH rendered texts to catch any state/render mismatch.
        parsed = _independently_solve_story(ex.background, obj_0, obj_1, noun)
        cf_parsed = _independently_solve_story(
            ex.counterfactual_background, obj_0, obj_1, noun
        )
        parsed_0, parsed_1 = parsed[obj_0], parsed[obj_1]
        cf_0, cf_1 = cf_parsed[obj_0], cf_parsed[obj_1]
        assert parsed_0 == ex.metadata["target_0"] == ex.branches[0].target.strip()
        assert parsed_1 == ex.metadata["target_1"] == ex.branches[1].target.strip()
        assert cf_0 == ex.metadata["cf_target_0"]
        assert cf_1 == ex.metadata["cf_target_1"]
        # Counterfactual invariance: ONLY branch_0 changes; branch_1 is strictly preserved.
        assert cf_0 != parsed_0
        assert cf_1 == parsed_1

        if parsed_0 == parsed_1:
            same_container_count += 1

        # Evaluate surface shortcuts (first color, last color, last color mentioning obj).
        colors_in_bg = re.findall(rf"\b({'|'.join(palette)})\b", ex.background)
        assert len(colors_in_bg) >= 2
        if colors_in_bg[0] == parsed_0:
            first_hits[0] += 1
        if colors_in_bg[0] == parsed_1:
            first_hits[1] += 1
        if colors_in_bg[-1] == parsed_0:
            last_hits[0] += 1
        if colors_in_bg[-1] == parsed_1:
            last_hits[1] += 1

        sents = [s.strip() for s in ex.background.split(".") if s.strip()]
        for b_idx, (obj, tgt) in enumerate(((obj_0, parsed_0), (obj_1, parsed_1))):
            last_c = None
            for sent in sents:
                m = re.search(rf"the {re.escape(obj)} (?:in|to|into) the (\w+) {re.escape(noun)}", sent)
                if m:
                    last_c = m.group(1)
            if last_c == tgt:
                last_obj_mention_hits[b_idx] += 1

    n = len(eval_a)
    # Both objects can share or occupy distinct containers independently (~1/3 same).
    assert 0.15 <= same_container_count / n <= 0.55
    # Surface shortcuts must fail well below ceiling (DE-016 / DE-022).
    assert first_hits[0] / n < 0.50 and first_hits[1] / n < 0.50
    assert last_hits[0] / n < 0.50 and last_hits[1] / n < 0.50
    assert last_obj_mention_hits[0] / n < 0.60 and last_obj_mention_hits[1] / n < 0.60

    # Long tight-compression stories (EXP-081): 4-6 events, 4 containers, distractors,
    # both 2-object and 3-object modes must preserve single-object counterfactuals and
    # defeat first/last/initial-container surface shortcuts.
    with pytest.raises(ValueError):
        StateTrackingConfig(min_events=5, max_events=4)
    with pytest.raises(ValueError):
        StateTrackingConfig(n_containers=2)

    for cfg in (
        StateTrackingConfig(
            min_events=4, max_events=6, n_objects=2, n_containers=4, n_distractors=3
        ),
        StateTrackingConfig(
            min_events=4, max_events=6, n_objects=3, n_containers=4, n_distractors=2
        ),
    ):
        tr_long, ev_long = generate_state_tracking_dataset(
            n_train=40, n_eval=100, seed=8101, config=cfg
        )
        assert len(tr_long) == 40 and len(ev_long) == 100
        for key in ("actor", "obj_0", "obj_1", "noun", "target_0", "target_1"):
            assert {ex.metadata[key] for ex in tr_long}.isdisjoint(
                {ex.metadata[key] for ex in ev_long}
            )

        long_first = [0, 0]
        long_last = [0, 0]
        long_init = [0, 0]
        char_lens: list[int] = []
        for ex in ev_long:
            assert 4 <= int(ex.metadata["n_events"]) <= 6
            char_lens.append(len(ex.background))
            obj_0, obj_1 = ex.metadata["obj_0"], ex.metadata["obj_1"]
            noun = ex.metadata["noun"]
            palette = set(ex.metadata["containers"].split(","))
            assert len(palette) == cfg.n_containers

            parsed = _independently_solve_story(
                ex.background,
                obj_0,
                obj_1,
                noun,
                expected_n_objects=cfg.n_objects,
                allow_distractors=True,
            )
            cf_parsed = _independently_solve_story(
                ex.counterfactual_background,
                obj_0,
                obj_1,
                noun,
                expected_n_objects=cfg.n_objects,
                allow_distractors=True,
            )
            assert parsed[obj_0] == ex.metadata["target_0"] == ex.branches[0].target.strip()
            assert parsed[obj_1] == ex.metadata["target_1"] == ex.branches[1].target.strip()
            # Counterfactual edits ONLY obj_0; obj_1 and any extra objects are invariant.
            assert cf_parsed[obj_0] != parsed[obj_0]
            assert cf_parsed[obj_0] == ex.metadata["cf_target_0"]
            for other_obj, loc_color in parsed.items():
                if other_obj != obj_0:
                    assert cf_parsed[other_obj] == loc_color

            colors_in_bg = re.findall(rf"\b({'|'.join(palette)})\b", ex.background)
            if colors_in_bg[0] == parsed[obj_0]:
                long_first[0] += 1
            if colors_in_bg[0] == parsed[obj_1]:
                long_first[1] += 1
            if colors_in_bg[-1] == parsed[obj_0]:
                long_last[0] += 1
            if colors_in_bg[-1] == parsed[obj_1]:
                long_last[1] += 1
            if ex.metadata["init_0"] == parsed[obj_0]:
                long_init[0] += 1
            if ex.metadata["init_1"] == parsed[obj_1]:
                long_init[1] += 1

        assert sum(char_lens) / len(char_lens) >= 500.0
        for hits in (long_first, long_last, long_init):
            assert hits[0] / len(ev_long) < 0.45 and hits[1] / len(ev_long) < 0.45


def test_python_bg_dataset_offline_file_disjoint_and_symbol_dependent(
    tmp_path: Path,
) -> None:
    # 1. Default local offline repo + stdlib sources.
    train_def, eval_def = build_python_bg_dataset(max_examples=40, seed=7)
    train_def_2, eval_def_2 = build_python_bg_dataset(max_examples=40, seed=7)
    assert train_def == train_def_2
    assert eval_def == eval_def_2
    assert len(train_def) >= 10 and len(eval_def) >= 4
    assert len(train_def) + len(eval_def) <= 40

    train_files = {ex.metadata["source_file"] for ex in train_def}
    eval_files = {ex.metadata["source_file"] for ex in eval_def}
    train_hashes = {ex.metadata["file_sha256"] for ex in train_def}
    eval_hashes = {ex.metadata["file_sha256"] for ex in eval_def}
    train_cf_files = {ex.metadata["cf_source_file"] for ex in train_def}
    eval_cf_files = {ex.metadata["cf_source_file"] for ex in eval_def}
    assert train_files.isdisjoint(eval_files)
    assert train_hashes.isdisjoint(eval_hashes)
    assert eval_cf_files.isdisjoint(train_files)
    assert train_cf_files.isdisjoint(eval_files)

    # Small split edge case (eval has 1 file): counterfactual must NOT leak a train file.
    tr_small, ev_small = build_python_bg_dataset(max_examples=4, seed=0)
    assert len(ev_small) == 1
    assert ev_small[0].metadata["cf_source_file"] == "synthetic_fallback"
    assert ev_small[0].metadata["cf_source_file"] not in {
        e.metadata["source_file"] for e in tr_small
    }

    # Preregistered L2 pool capacity check: >= 100 file-disjoint eval examples offline.
    tr_l2, ev_l2 = build_python_bg_dataset(max_examples=500, seed=7901)
    assert len(ev_l2) >= 100
    tr_l2_files = {e.metadata["source_file"] for e in tr_l2}
    ev_l2_files = {e.metadata["source_file"] for e in ev_l2}
    assert tr_l2_files.isdisjoint(ev_l2_files)
    assert {e.metadata["cf_source_file"] for e in ev_l2}.isdisjoint(tr_l2_files)

    for ex in train_def + eval_def:
        assert ex.domain == "python_bg"
        assert [b.branch_id for b in ex.branches] == ["branch_0", "branch_1"]
        assert len(ex.background) >= 80
        assert ex.counterfactual_background != ex.background
        assert ex.branches[0].target != ex.branches[1].target
        # Both branches genuinely reference symbols defined in background.
        syms_0 = [s for s in ex.metadata["bg_symbols_b0"].split(",") if s]
        syms_1 = [s for s in ex.metadata["bg_symbols_b1"].split(",") if s]
        assert len(syms_0) >= 1 and any(s in ex.branches[0].target for s in syms_0)
        assert len(syms_1) >= 1 and any(s in ex.branches[1].target for s in syms_1)

    # 2. Custom isolated `source_dirs` with 4 synthetic modules verifies file-split boundary.
    for i in range(4):
        code = (
            f"BASE_OFFSET_{i} = {10 + i}\n"
            f"SCALE_FACTOR_{i} = {2 + i}\n\n"
            f"def helper_norm_{i}(val: int) -> int:\n"
            f"    return (val + BASE_OFFSET_{i}) * SCALE_FACTOR_{i}\n\n"
            f"def compute_alpha_{i}(items: list[int]) -> int:\n"
            f"    acc = 0\n"
            f"    for x in items:\n"
            f"        acc += helper_norm_{i}(x)\n"
            f"    return acc + BASE_OFFSET_{i}\n\n"
            f"def compute_beta_{i}(items: list[int]) -> int:\n"
            f"    total = 1\n"
            f"    for y in items:\n"
            f"        total += y * SCALE_FACTOR_{i}\n"
            f"    return helper_norm_{i}(total)\n"
        )
        (tmp_path / f"mod_{i}.py").write_text(code, encoding="utf-8")

    tr_custom, ev_custom = build_python_bg_dataset(
        max_examples=10, seed=3, source_dirs=[str(tmp_path)]
    )
    assert len(tr_custom) == 3 and len(ev_custom) == 1
    assert {e.metadata["source_file"] for e in tr_custom}.isdisjoint(
        {e.metadata["source_file"] for e in ev_custom}
    )
    assert ev_custom[0].metadata["cf_source_file"] == "synthetic_fallback"


def test_prompt_formatting_and_literal_excerpt_budget() -> None:
    bg = "Nia puts the key in the blue box and the coin in the red box. Next, she swaps them."
    assert make_literal_excerpt(bg, 0) == ""
    assert make_literal_excerpt(bg, -5) == ""
    assert make_literal_excerpt(bg, 500) == bg
    ex24 = make_literal_excerpt(bg, 24)
    assert 0 < len(ex24) <= 24
    assert bg.startswith(ex24)

    local = "To get the key, Nia opens the"
    p_local = format_reader_prompt(None, None, local)
    p_full = format_reader_prompt(None, bg, local)
    p_note = format_reader_prompt("key=red; coin=blue", None, local)
    p_fpn = format_reader_prompt("key=red; coin=blue", bg, local)

    assert p_local == local
    assert p_full.endswith(local) and bg in p_full and "Note:" not in p_full
    assert p_note.endswith(local) and "Note:\nkey=red; coin=blue" in p_note and bg not in p_note
    assert p_fpn.endswith(local) and p_fpn.index("Note:") < p_fpn.index("Background:")


def _assert_scoring_invariants(model: nn.Module, tok: FakeHFTokenizer) -> None:
    """Shared strict verification of first-token boundary, <1e-4 parity, and zero KV leak."""
    model.eval()
    prefix = "Note:\nkey=red; coin=blue\n\nTo get the key, Nia opens the"
    target = " red box quickly"

    # 1. Exact first_token_logprob & multi-token chain rule against manual forward pass.
    score = score_continuation_nll(model, tok, prefix, target, device="cpu")
    p_ids = tok.encode(prefix, add_special_tokens=False)
    t_ids = tok.encode(target, add_special_tokens=False)
    assert len(t_ids) >= 2
    assert score.n_tokens == len(t_ids)

    with torch.no_grad():
        seq = torch.tensor([p_ids + t_ids[:-1]], dtype=torch.long)
        logits = model(input_ids=seq, use_cache=False).logits[0].float()
        lps = F.log_softmax(logits[len(p_ids) - 1 : len(p_ids) - 1 + len(t_ids)], dim=-1)
        manual_first = float(lps[0, t_ids[0]].item())
        manual_total = float(
            sum(lps[k, tid].item() for k, tid in enumerate(t_ids))
        )

    assert abs(score.first_token_logprob - manual_first) < 1e-5
    assert abs(score.total_logprob - manual_total) < 1e-5
    assert abs(score.mean_logprob - manual_total / len(t_ids)) < 1e-5

    # 2. Single-sequence vs batched scoring parity < 1e-4 (DE-003) on variable lengths.
    pairs = [
        ("short", " red"),
        (prefix, target),
        ("Background:\nA much longer background paragraph with extra tokens.\n\nQuery:", " blue crate"),
        ("Medium length prefix text here", " green"),
    ]
    singles = [score_continuation_nll(model, tok, p, t, device="cpu") for p, t in pairs]
    batched = score_continuations_batch(model, tok, pairs, device="cpu", batch_size=4)
    assert len(batched) == len(singles)
    for s, b in zip(singles, batched):
        assert s.n_tokens == b.n_tokens
        assert abs(s.total_logprob - b.total_logprob) < 1e-4
        assert abs(s.mean_logprob - b.mean_logprob) < 1e-4
        assert abs(s.first_token_logprob - b.first_token_logprob) < 1e-4

    # 3. Zero KV-cache leakage & strict background deletion in `evaluate_note_arms`.
    sentinel = "BGONLY_SENTINEL_XYZ"
    ex = NoteExample(
        example_id="kv_check_0",
        domain="state_tracking",
        background=f"{sentinel} Nia puts key in blue box and coin in red box. She swaps them.",
        counterfactual_background="Nia puts key in green box and coin in red box. She swaps them.",
        branches=(
            BranchTarget("branch_0", "To get the key, Nia opens the", " red"),
            BranchTarget("branch_1", "To get the coin, Nia opens the", " blue"),
        ),
        metadata={"edited_branch": "branch_0", "unedited_branch": "branch_1"},
    )
    note = "key=red; coin=blue"
    swapped = "key=green; coin=blue"

    # Score note_matched cold, then run full_context, then score note_matched again.
    note_prompt = format_reader_prompt(note, None, ex.branches[0].local_prefix)
    full_prompt = format_reader_prompt(None, ex.background, ex.branches[0].local_prefix)
    cold_score = score_continuation_nll(model, tok, note_prompt, ex.branches[0].target)
    _ = score_continuation_nll(model, tok, full_prompt, ex.branches[0].target)
    after_full_score = score_continuation_nll(model, tok, note_prompt, ex.branches[0].target)
    assert cold_score == after_full_score

    # Spy on model calls inside `evaluate_note_arms` to verify use_cache=False & no sentinel in [Z, L].
    recorded_calls: list[dict[str, Any]] = []

    class _SpyModel(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.config = getattr(inner, "config", None)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
            past_key_values: Any = None,
        ):
            recorded_calls.append(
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
            )

    spy = _SpyModel(model).eval()
    arm_map = evaluate_note_arms(spy, tok, ex, note=note, swapped_note=swapped, device="cpu")
    assert set(arm_map.keys()) == {"branch_0", "branch_1"}
    assert all(call["use_cache"] is False and call["past_key_values"] is None for call in recorded_calls)

    # Rows 0 (local_only), 3 (note_matched), 4 (note_swapped) must never contain the background sentinel.
    first_batch = recorded_calls[0]["input_ids"]
    first_mask = recorded_calls[0]["attention_mask"]
    for row_idx in (0, 3, 4, 6, 9, 10):
        length = int(first_mask[row_idx].sum().item())
        decoded = tok.decode(first_batch[row_idx, :length].tolist())
        assert sentinel not in decoded

    assert abs(arm_map["branch_0"].note_matched.total_logprob - cold_score.total_logprob) < 1e-4


def test_scoring_parity_first_token_and_zero_kv_leakage_tiny_llama() -> None:
    tok = FakeHFTokenizer(native_pad_is_eos=True)
    model = _TinyLlamaHFAdapter(vocab_size=len(tok) + 16)
    _assert_scoring_invariants(model, tok)


def test_scoring_parity_first_token_and_zero_kv_leakage_tiny_gpt2() -> None:
    """Runs against a real randomly initialized local HuggingFace GPT2LMHeadModel."""
    model, tok = _make_tiny_gpt2_and_tokenizer()
    _assert_scoring_invariants(model, tok)


def _cs(total: float, first: float | None = None, n_tokens: int = 2) -> ContinuationScore:
    return ContinuationScore(
        total_logprob=total,
        mean_logprob=total / n_tokens,
        n_tokens=n_tokens,
        first_token_logprob=total if first is None else first,
    )


def test_summarize_eval_records_rescues_damage_and_targeted_swap() -> None:
    # Empty records edge case.
    empty = summarize_eval_records([])
    assert empty["n_examples"] == 0 and empty["net_rescues_vs_local"] == 0

    # 3 constructed records with exact hand-verifiable arithmetic:
    # Ex 0: rescues BOTH branches vs local (+2.0, +1.0) & vs literal (+1.5, +0.5);
    #       targeted swap: edited delta = +2.0, unedited delta = 0.0 -> specificity +2.0.
    rec0 = {
        "example_id": "ex0",
        "metadata": {"edited_branch": "branch_0", "unedited_branch": "branch_1"},
        "arms": {
            "branch_0": NoteArmScores(
                local_only=_cs(-4.0, -2.0),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-3.5, -1.8),
                note_matched=_cs(-2.0, -1.0),
                note_swapped=_cs(-4.0, -2.2),
                full_plus_note=_cs(-0.8, -0.4),
            ),
            "branch_1": NoteArmScores(
                local_only=_cs(-4.0, -2.0),
                full_context=_cs(-2.0, -1.0),
                literal_excerpt=_cs(-3.5, -1.7),
                note_matched=_cs(-3.0, -1.5),
                note_swapped=_cs(-3.0, -1.5),
                full_plus_note=_cs(-2.0, -1.0),
            ),
        },
    }
    # Ex 1: rescues branch_0 (+1.0 vs local, +0.5 vs literal) but damages branch_1
    #       (-0.5 vs local, -0.5 vs literal) -> positive mean (+0.25) yet NOT both-branch!
    rec1 = {
        "example_id": "ex1",
        "metadata": {"edited_branch": "branch_0", "unedited_branch": "branch_1"},
        "arms": {
            "branch_0": NoteArmScores(
                local_only=_cs(-3.0, -1.5),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-2.5, -1.2),
                note_matched=_cs(-2.0, -1.0),
                note_swapped=_cs(-3.0, -1.6),
                full_plus_note=_cs(-1.0, -0.5),
            ),
            "branch_1": NoteArmScores(
                local_only=_cs(-3.0, -1.5),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-3.0, -1.5),
                note_matched=_cs(-3.5, -1.8),
                note_swapped=_cs(-3.5, -1.8),
                full_plus_note=_cs(-1.2, -0.6),
            ),
        },
    }
    # Ex 2: damages BOTH branches vs local (-1.0, -0.5); tie on branch_1 vs literal (0.0).
    rec2 = {
        "example_id": "ex2",
        "metadata": {"edited_branch": "branch_0", "unedited_branch": "branch_1"},
        "arms": {
            "branch_0": NoteArmScores(
                local_only=_cs(-2.0, -1.0),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-2.0, -1.0),
                note_matched=_cs(-3.0, -1.5),
                note_swapped=_cs(-3.0, -1.5),
                full_plus_note=_cs(-1.0, -0.5),
            ),
            "branch_1": NoteArmScores(
                local_only=_cs(-2.0, -1.0),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-2.5, -1.2),
                note_matched=_cs(-2.5, -1.2),
                note_swapped=_cs(-2.5, -1.2),
                full_plus_note=_cs(-1.0, -0.5),
            ),
        },
    }

    summary = summarize_eval_records([rec0, rec1, rec2])
    # JSON serializable check.
    json.dumps(summary)

    assert summary["n_examples"] == 3
    assert summary["n_branches_total"] == 6
    # Gains vs local across 6 branches: [+2.0, +1.0, +1.0, -0.5, -1.0, -0.5] -> sum = +2.0, mean = 1/3
    assert summary["mean_log_gain_vs_local"] == pytest.approx(2.0 / 6.0)
    # Gains vs literal across 6 branches: [+1.5, +0.5, +0.5, -0.5, -1.0, 0.0] -> sum = +1.0, mean = 1/6
    assert summary["mean_log_gain_vs_literal"] == pytest.approx(1.0 / 6.0)
    # Full vs local: [+3.0, +2.0, +2.0, +2.0, +1.0, +1.0] -> sum = 11.0, mean = 11/6
    assert summary["mean_log_gain_full_vs_local"] == pytest.approx(11.0 / 6.0)
    assert summary["background_recovery_ratio"] == pytest.approx(2.0 / 11.0)

    # Simultaneous both-branch improvement: ONLY ex0 improves both branches!
    assert summary["both_branches_improve_vs_local_count"] == 1
    assert summary["both_branches_improve_vs_local_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["both_branches_improve_vs_literal_count"] == 1

    # Rescues vs damage across 6 branches:
    # vs local: 3 rescues (+2.0, +1.0, +1.0), 3 damage (-0.5, -1.0, -0.5), 0 ties -> net 0!
    assert summary["rescues_vs_local"] == 3
    assert summary["damage_vs_local"] == 3
    assert summary["ties_vs_local"] == 0
    assert summary["net_rescues_vs_local"] == 0
    assert summary["net_outcome_rate_vs_local"] == pytest.approx(0.0)

    # vs literal: 3 rescues (+1.5, +0.5, +0.5), 2 damage (-0.5, -1.0), 1 tie (0.0) -> net +1!
    assert summary["rescues_vs_literal"] == 3
    assert summary["damage_vs_literal"] == 2
    assert summary["ties_vs_literal"] == 1
    assert summary["net_rescues_vs_literal"] == 1
    assert summary["net_outcome_rate_vs_literal"] == pytest.approx(1.0 / 6.0)

    # Example-level rescues vs damage vs local: ex0 (+3.0), ex1 (+0.5), ex2 (-1.5) -> 2 rescues, 1 damage
    assert summary["example_rescues_vs_local"] == 2
    assert summary["example_damage_vs_local"] == 1
    assert summary["example_net_rescues_vs_local"] == 1

    # Targeted swap specificity: edited deltas [+2.0, +1.0, 0.0] -> mean 1.0; unedited [0.0, 0.0, 0.0] -> 0.0
    assert summary["swap_delta_edited_branch"] == pytest.approx(1.0)
    assert summary["swap_delta_unedited_branch"] == pytest.approx(0.0)
    assert summary["targeted_swap_specificity"] == pytest.approx(1.0)

    # Verify serialized JSON-dict records AND direct flat arm-map dicts produce identical summaries.
    serialized = [
        {
            "example_id": r["example_id"],
            "metadata": r["metadata"],
            "branches": {bid: asdict(arms) for bid, arms in r["arms"].items()},
        }
        for r in (rec0, rec1, rec2)
    ]
    flat = [r["arms"] for r in (rec0, rec1, rec2)]
    assert summarize_eval_records(serialized) == summary
    assert summarize_eval_records(flat) == summary

    # Tie tolerance regression (DE-023): ±5e-7 float/bf16 jitter counts as a tie under default 1e-6.
    rec_jitter = {
        "example_id": "jitter",
        "arms": {
            "branch_0": NoteArmScores(
                local_only=_cs(-2.0, -1.0),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-2.0, -1.0),
                note_matched=_cs(-2.0 + 5e-7, -1.0),
                note_swapped=_cs(-2.0, -1.0),
                full_plus_note=_cs(-1.0, -0.5),
            ),
            "branch_1": NoteArmScores(
                local_only=_cs(-2.0, -1.0),
                full_context=_cs(-1.0, -0.5),
                literal_excerpt=_cs(-2.0, -1.0),
                note_matched=_cs(-2.0 - 5e-7, -1.0),
                note_swapped=_cs(-2.0, -1.0),
                full_plus_note=_cs(-1.0, -0.5),
            ),
        },
    }
    j_default = summarize_eval_records([rec_jitter])
    assert j_default["rescues_vs_local"] == 0
    assert j_default["damage_vs_local"] == 0
    assert j_default["ties_vs_local"] == 2
    assert j_default["both_branches_improve_vs_local_count"] == 0
    j_strict = summarize_eval_records([rec_jitter], tie_tol=0.0)
    assert j_strict["rescues_vs_local"] == 1 and j_strict["damage_vs_local"] == 1
