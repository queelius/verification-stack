#!/usr/bin/env python3
"""EXP-092 (Track 3 Last-Chance Gate): Stage 0 Full-Binding Derangement / Best-of-8
Raw Spans / Cap Sweep -> Conditional Stage 1 Verifier-Free Sibling-Contrastive ExIt.

Scientific purpose:
  `EXP-089` Stage 2 (`Qwen/Qwen2.5-7B-Instruct`, `state_tracking_buried_mid`) showed
  total-NLL ExIt added `+4.986` nats vs local (`69.1%` recovery), yet net swap-sensitive
  content (`vs_swapped`) rose only `+0.009` nats (`0.293 -> 0.302`, `p=0.162`), while
  edited-branch swap fell `-28.5%` (`0.669 -> 0.479`) and `obj_1` stayed swap-invariant.
  With `InfoMem (arXiv:2606.03329)` overlapping raw answer-LL memory rewards, Track 3's
  only viable novel discovery is proving that total-NLL memory saturates on shared/palette
  content AND that a completely verifier-free batch-sibling contrastive reward recovers
  genuine derangement-sensitive state-binding compression beating best-of-8 raw spans.

Stages:
  - `--stage stage0_gate` (ZERO training, <$1 on HF `a100-large`):
      1. Deterministic all-binding derangement counterfactuals (`palette_identical=True`,
         `0` bindings unchanged) on exact `EXP-089` `state_tracking_buried_mid`.
      2. Oracle ceilings (`palette_only_oracle` vs `full_state_oracle`, <=16 tok).
      3. Missing verbatim interior baseline (`best_of_8_raw_16tok_spans` +
         `oracle_best_raw_16tok_span`).
      4. Cap sweep `{16, 32, 64}` for `base_writer` (`N=1`) and `BoN-Multi` (`N=8`)
         under BOTH `vs_local` and symmetric `vs_deranged`, plus optional rescore of
         saved `EXP-089` Stage 2 `sample_notes`.
      5. Strict programmatic Stage 0 kill gate gating Stage 1.
  - `--stage stage1_contrastive` (STRICTLY GATED on `--stage0-gate-json` passing):
      Crosses reward `{total_nll_exit, sibling_contrastive_exit}` + matched-step
      `random_notes_control` x token caps `{16, 32}` across multiple seeds with strictly
      frozen reader (`FrozenLoRABaseReader`, SHA-256 verified) and `DE-030` hygiene.
  - `--stage both`: Runs Stage 0 first and automatically blocks Stage 1 if Stage 0 fails.

Modes:
  - `--mode synthetic_smoke`: Fast (<15s) CPU L1 verification on `tiny-gpt2`.
  - `--mode real`: Full `Qwen/Qwen2.5-7B-Instruct` evaluation/training on GPU/CPU.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass
from enum import Enum
import gc
import inspect
import itertools
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_pilot.search_notes import (
    BranchTarget,
    ContinuationScore,
    NoteExample,
    format_reader_prompt,
    score_continuations_batch,
)
from scripts.exp079_search_exit_notes import (
    BudgetLedger,
    FilteredNoteItem,
    FrozenLoRABaseReader,
    MultiBranchAgg,
    _append_eos_for_sft,
    _clear_cuda_cache,
    _inference_eval_mode,
    _model_device,
    _model_max_positions,
    _run_sft_steps,
    _sample_next_token,
    assert_model_frozen,
    compute_amortized_breakeven_uses,
    compute_compression_ratio,
    compute_verbatim_copy_metrics,
    count_model_params,
    decode_note_ids,
    freeze_model_strict,
    generate_token_continuation,
    get_lora_state_dict,
    has_lora_adapters,
    inject_writer_lora,
    load_lora_state_dict,
    load_model_and_tokenizer,
    reset_all_lora,
    state_dict_sha256,
)
from scripts.exp089_notes_scale_crossover import (
    RegimeChoice,
    WriterPromptStyle,
    _aggregate_copy_metrics,
    build_regime_b_buried_mid,
    build_smoke_tiny_gpt2,
    format_exp089_writer_prompt,
)
from scripts.paired_outcomes import exact_tail


# ---------------------------------------------------------------------------
# Typed Enums & Frozen Configuration Dataclasses
# ---------------------------------------------------------------------------


class RunStage(str, Enum):
    STAGE0_GATE = "stage0_gate"
    STAGE1_CONTRASTIVE = "stage1_contrastive"
    BOTH = "both"


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class RewardType(str, Enum):
    TOTAL_NLL = "total_nll"
    SIBLING_CONTRASTIVE = "sibling_contrastive"


class Stage0Verdict(str, Enum):
    PASSED = "STAGE0_GATE_PASSED_UNLOCK_STAGE1"
    FAILED_KILL_TRACK3 = "STAGE0_GATE_FAILED_KILL_TRACK3"


class Stage1Verdict(str, Enum):
    HELD_BY_STAGE0_GATE = "STAGE1_HELD_BY_STAGE0_KILL_GATE"
    CONTRASTIVE_PASSED_TRACK3_ALIVE = "H2_SIBLING_CONTRASTIVE_BEATS_TOTAL_BASE_AND_RAW_SPANS"
    TRACK3_CLOSED_KILL_GATE = "TRACK3_CLOSED_CONTRASTIVE_FAILED_GATE"


DEFAULT_STAGE0_JSON = PILOT_DIR / "results" / "exp092_stage0_derangement_gate.json"
DEFAULT_STAGE1_JSON = PILOT_DIR / "results" / "exp092_stage1_contrastive_exit.json"


@dataclass(frozen=True)
class Stage0GateThresholds:
    """Frozen Stage 0 kill-gate thresholds (Track 3 killed if ANY triggers)."""

    min_oracle_deranged_headroom: float = 0.50
    min_oracle_local_headroom: float = 0.30
    max_raw_span_gap_to_bon16: float = 0.25
    min_long_bon_over_base16_deranged: float = 0.25


@dataclass(frozen=True)
class Stage1FinalGateThresholds:
    """Frozen Stage 1 Track 3 final kill-gate thresholds."""

    min_contrastive_over_base_deranged: float = 0.20
    min_contrastive_over_total_deranged: float = 0.0
    min_unique_note_fraction: float = 0.50
    bootstrap_resamples: int = 2000
    bootstrap_alpha: float = 0.05


@dataclass(frozen=True)
class DerangedNoteExample:
    """Exact `EXP-089` `state_tracking_buried_mid` example paired with full-binding derangement."""

    base: NoteExample
    deranged_background: str
    deranged_branches: tuple[BranchTarget, ...]
    palette: tuple[str, ...]
    mentioned_colors: tuple[str, ...]
    color_permutation: dict[str, str]
    orig_targets: tuple[str, ...]
    deranged_targets: tuple[str, ...]
    palette_identical: bool
    n_bindings_unchanged: int

    @property
    def example_id(self) -> str:
        return self.base.example_id

    @property
    def background(self) -> str:
        return self.base.background

    @property
    def counterfactual_background(self) -> str:
        return self.base.counterfactual_background

    @property
    def branches(self) -> tuple[BranchTarget, ...]:
        return self.base.branches

    @property
    def metadata(self) -> dict[str, str]:
        return self.base.metadata

    @property
    def counterfactual_branches(self) -> tuple[BranchTarget, ...]:
        cf_t0 = self.base.metadata["cf_target_0"]
        cf_t1 = self.base.metadata["cf_target_1"]
        return (
            BranchTarget(
                branch_id=self.base.branches[0].branch_id,
                local_prefix=self.base.branches[0].local_prefix,
                target=f" {cf_t0}",
            ),
            BranchTarget(
                branch_id=self.base.branches[1].branch_id,
                local_prefix=self.base.branches[1].local_prefix,
                target=f" {cf_t1}",
            ),
        )


@dataclass(frozen=True)
class RawSpanCandidate:
    span_index: int
    token_start: int
    token_end: int
    n_tokens: int
    text: str
    branch_scores: dict[str, float]
    branch_gains_vs_local: dict[str, float]
    selection_score: float


@dataclass(frozen=True)
class ContrastiveRewardBreakdown:
    """Pure algebraic decomposition of verifier-free batch-sibling contrastive reward."""

    own_gain: float
    mean_sibling_gain: float
    per_sibling_gains: tuple[float, ...]
    beta: float
    contrastive_reward: float


@dataclass(frozen=True)
class DerangedArmScores:
    local_only: ContinuationScore
    full_context: ContinuationScore
    note_matched: ContinuationScore
    note_deranged: ContinuationScore
    note_swapped: ContinuationScore


@dataclass(frozen=True)
class ContrastiveBoNCandidate:
    note: str
    note_token_ids: tuple[int, ...]
    n_tokens: int
    own_branch_gains: dict[str, float]
    own_gain: float
    mean_sibling_gain: float
    selection_score: float
    hit_eos: bool = False


@dataclass(frozen=True)
class ContrastiveBoNResult:
    example_id: str
    best_candidate: ContrastiveBoNCandidate
    all_candidates: tuple[ContrastiveBoNCandidate, ...]
    sibling_ids: tuple[str, ...]
    budget: BudgetLedger
    unique_note_fraction: float
    score_std: float


@dataclass(frozen=True)
class Stage1ExItConfig:
    max_note_tokens: int = 16
    n_candidates: int = 8
    num_rounds: int = 2
    temperature: float = 0.8
    top_p: float = 0.95
    contrastive_beta: float = 1.0
    contrastive_k_siblings: int = 3
    margin_threshold: float = 0.0
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM
    lr: float = 2e-5
    weight_decay: float = 0.01
    batch_size: int = 4
    sft_epochs: int = 1
    max_steps_per_round: int = 20
    grad_clip: float = 1.0
    lora_rank: int = 16
    lora_alpha: float = 32.0
    greedy_eval: bool = True
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE
    reader_batch_size: int = 32


# ---------------------------------------------------------------------------
# 1. All-Binding Derangement Counterfactuals & Oracle Ceilings
# ---------------------------------------------------------------------------


def parse_state_tracking_story(
    story: str, obj_0: str, obj_1: str, noun: str
) -> dict[str, str]:
    """Independent state-tracking story parser verifying exact object -> container bindings."""
    sentences = [s.strip() for s in story.split(".") if s.strip()]
    loc: dict[str, str] = {}
    init_found = False
    for sent in sentences:
        if not init_found:
            init_matches = re.findall(rf"the (\w+) in the (\w+) {re.escape(noun)}", sent)
            if len(init_matches) >= 2:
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
    if not init_found or obj_0 not in loc or obj_1 not in loc:
        raise ValueError(f"Could not parse initial/final state for ({obj_0}, {obj_1}) in story")
    return loc


def all_derangements(items: Sequence[str]) -> list[tuple[str, ...]]:
    """Return all fixed-point-free permutations (derangements) of `items`."""
    seq = tuple(items)
    n = len(seq)
    if n < 2:
        raise ValueError(f"Derangement requires >= 2 distinct items, got {n}")
    if len(set(seq)) != n:
        raise ValueError(f"Items must be distinct, got {seq}")
    return [
        perm
        for perm in itertools.permutations(seq)
        if all(p != orig for p, orig in zip(perm, seq, strict=True))
    ]


def extract_mentioned_colors(background: str, palette: Sequence[str]) -> tuple[str, ...]:
    """Return sorted unique palette colors actually mentioned as whole words in `background`."""
    words = set(re.findall(r"[a-z]+", background.lower()))
    return tuple(sorted(c for c in palette if c in words))


def build_deranged_example(ex: NoteExample, *, seed: int = 8901) -> DerangedNoteExample:
    """Construct deterministic all-binding derangement keeping active color set identical.

    Applies a fixed-point-free bijection `pi: M -> M` over the exact set `M` of colors
    mentioned in `ex.background`, guaranteeing:
      - `palette_identical == True` (exact same color palette AND exact same mentioned colors)
      - `n_bindings_unchanged == 0` (BOTH `obj_0` and `obj_1` map to different colors in `M`)
      - Identical head/mid/tail distractors, actor, objects, container noun, and structure.
    """
    palette = tuple(c.strip() for c in ex.metadata["containers"].split(",") if c.strip())
    obj_0 = ex.metadata["obj_0"]
    obj_1 = ex.metadata["obj_1"]
    noun = ex.metadata["noun"]
    target_0 = ex.metadata["target_0"]
    target_1 = ex.metadata["target_1"]

    mentioned = extract_mentioned_colors(ex.background, palette)
    if len(mentioned) < 2:
        raise ValueError(f"Example {ex.example_id} mentions fewer than 2 colors: {mentioned}")

    der_list = all_derangements(mentioned)
    rng = random.Random(f"exp092_derange:{seed}:{ex.example_id}")
    chosen_perm = rng.choice(der_list)
    perm_map = dict(zip(mentioned, chosen_perm, strict=True))

    pattern = re.compile(r"\b(" + "|".join(re.escape(c) for c in mentioned) + r")\b")
    deranged_bg = pattern.sub(lambda m: perm_map[m.group(1)], ex.background)

    orig_parsed = parse_state_tracking_story(ex.background, obj_0, obj_1, noun)
    der_parsed = parse_state_tracking_story(deranged_bg, obj_0, obj_1, noun)

    if orig_parsed[obj_0] != target_0 or orig_parsed[obj_1] != target_1:
        raise AssertionError(
            f"Original state mismatch on {ex.example_id}: parsed={orig_parsed}, meta=({target_0}, {target_1})"
        )

    der_t0 = der_parsed[obj_0]
    der_t1 = der_parsed[obj_1]
    if der_t0 != perm_map[target_0] or der_t1 != perm_map[target_1]:
        raise AssertionError(
            f"Deranged bijection mismatch on {ex.example_id}: {der_parsed} vs {perm_map}"
        )

    n_unchanged = int(der_t0 == target_0) + int(der_t1 == target_1)
    if n_unchanged != 0:
        raise AssertionError(f"Derangement left {n_unchanged} bindings unchanged on {ex.example_id}")

    der_mentioned = extract_mentioned_colors(deranged_bg, palette)
    palette_identical = bool(der_mentioned == mentioned)
    if not palette_identical:
        raise AssertionError(
            f"Derangement changed mentioned colors on {ex.example_id}: {mentioned} -> {der_mentioned}"
        )

    der_branches = (
        BranchTarget(
            branch_id=ex.branches[0].branch_id,
            local_prefix=ex.branches[0].local_prefix,
            target=f" {der_t0}",
        ),
        BranchTarget(
            branch_id=ex.branches[1].branch_id,
            local_prefix=ex.branches[1].local_prefix,
            target=f" {der_t1}",
        ),
    )

    return DerangedNoteExample(
        base=ex,
        deranged_background=deranged_bg,
        deranged_branches=der_branches,
        palette=palette,
        mentioned_colors=mentioned,
        color_permutation=perm_map,
        orig_targets=(target_0, target_1),
        deranged_targets=(der_t0, der_t1),
        palette_identical=palette_identical,
        n_bindings_unchanged=n_unchanged,
    )


def build_exp092_dataset(
    *,
    n_train: int = 100,
    n_eval: int = 100,
    seed: int = 8901,
) -> tuple[tuple[DerangedNoteExample, ...], tuple[DerangedNoteExample, ...], dict[str, Any]]:
    """Build exact `EXP-089` `state_tracking_buried_mid` split augmented with full derangements."""
    bundle = build_regime_b_buried_mid(n_train=n_train, n_eval=n_eval, seed=seed)
    train_der = tuple(build_deranged_example(ex, seed=seed) for ex in bundle.train_examples)
    eval_der = tuple(build_deranged_example(ex, seed=seed) for ex in bundle.eval_examples)
    return train_der, eval_der, dict(bundle.config_meta)


def make_palette_only_oracle_note(dex: DerangedNoteExample) -> str:
    """Exact active container colors with ZERO object bindings (<= 16 Qwen2.5 tokens).

    Identical on `orig` and `deranged` backgrounds (`vs_deranged == 0.0` exactly).
    """
    noun = dex.metadata["noun"]
    colors_str = ", ".join(dex.mentioned_colors)
    return f"Containers ({noun}): {colors_str}."


def make_full_state_oracle_note(dex: DerangedNoteExample, *, view: str = "orig") -> str:
    """Compact exact bindings for ALL tracked objects (<= 16 Qwen2.5 tokens)."""
    obj_0 = dex.metadata["obj_0"]
    obj_1 = dex.metadata["obj_1"]
    noun = dex.metadata["noun"]
    if view == "orig":
        t0, t1 = dex.orig_targets
    elif view == "deranged":
        t0, t1 = dex.deranged_targets
    elif view == "swapped":
        t0 = dex.metadata["cf_target_0"]
        t1 = dex.metadata["cf_target_1"]
    else:
        raise ValueError(f"Unknown oracle view: {view!r}")
    return f"{obj_0}: {t0} {noun}; {obj_1}: {t1} {noun}"


# ---------------------------------------------------------------------------
# 2. Best-of-8 Raw 16-Token Spans & Oracle Best Raw 16-Token Span
# ---------------------------------------------------------------------------


def _slice_verbatim_token_window(
    background: str,
    tokenizer: Any,
    token_ids: Sequence[int],
    offsets: Sequence[tuple[int, int]] | None,
    start_tok: int,
    span_tokens: int,
) -> tuple[int, int, int, str]:
    """Extract a verbatim substring of `background` bounded by `<= span_tokens`."""
    total_toks = len(token_ids)
    if total_toks == 0 or span_tokens <= 0:
        return 0, 0, 0, ""
    s = max(0, min(start_tok, total_toks - 1))
    e = min(total_toks, s + span_tokens)

    if offsets is not None and len(offsets) == total_toks:
        while e > s:
            c0 = offsets[s][0]
            c1 = offsets[e - 1][1]
            text = background[c0:c1]
            re_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(re_ids) <= span_tokens:
                return s, e, len(re_ids), text
            e -= 1
        # Fallback to single token char span
        c0, c1 = offsets[s]
        text = background[c0:c1]
        return s, s + 1, len(tokenizer.encode(text, add_special_tokens=False)), text

    # Fallback path (e.g., ByteLevelLocalTokenizer): decode slice & verify verbatim substring.
    while e > s:
        raw_slice = token_ids[s:e]
        text = tokenizer.decode(raw_slice, skip_special_tokens=True)
        if text in background:
            re_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(re_ids) <= span_tokens:
                return s, e, len(re_ids), text
        e -= 1
    return s, s, 0, ""


def _tokenize_with_optional_offsets(
    background: str, tokenizer: Any
) -> tuple[list[int], list[tuple[int, int]] | None]:
    """Encode `background` and capture char offsets when supported by HF fast tokenizers."""
    if getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(
                background,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            ids = [int(x) for x in enc["input_ids"]]
            offs = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
            if len(ids) == len(offs):
                return ids, offs
        except Exception:
            pass
    ids = [int(x) for x in tokenizer.encode(background, add_special_tokens=False)]
    return ids, None


def extract_verbatim_token_spans(
    background: str,
    tokenizer: Any,
    *,
    span_tokens: int = 16,
    n_spans: int = 8,
    dense_stride: int | None = None,
) -> list[tuple[int, int, int, str]]:
    """Extract uniform (or dense sliding) verbatim `<= span_tokens` substrings of `background`.

    Every returned tuple `(tok_start, tok_end, n_tokens, text)` satisfies:
      - `text in background` (strictly verbatim substring)
      - `n_tokens == len(tokenizer.encode(text, add_special_tokens=False)) <= span_tokens`
    """
    if span_tokens <= 0:
        raise ValueError(f"span_tokens must be > 0, got {span_tokens}")
    if n_spans <= 0 and dense_stride is None:
        raise ValueError(f"n_spans must be > 0, got {n_spans}")

    ids, offsets = _tokenize_with_optional_offsets(background, tokenizer)
    total_toks = len(ids)
    if total_toks == 0:
        return [(0, 0, 0, "")]

    win = min(span_tokens, total_toks)
    max_start = max(0, total_toks - win)

    if dense_stride is not None:
        stride = max(1, int(dense_stride))
        starts = list(range(0, max_start + 1, stride))
        if not starts or starts[-1] != max_start:
            starts.append(max_start)
    elif n_spans == 1 or max_start == 0:
        starts = [0]
    else:
        starts = [int(round(k * max_start / float(n_spans - 1))) for k in range(n_spans)]

    spans: list[tuple[int, int, int, str]] = []
    seen_ranges: set[tuple[int, int]] = set()
    for st in starts:
        s, e, n_tok, text = _slice_verbatim_token_window(
            background, tokenizer, ids, offsets, st, span_tokens
        )
        if (s, e) in seen_ranges and dense_stride is not None:
            continue
        seen_ranges.add((s, e))
        if text not in background:
            raise AssertionError(f"Extracted span is not a verbatim substring of background: {text!r}")
        if n_tok > span_tokens:
            raise AssertionError(f"Extracted span exceeds {span_tokens} tokens: {n_tok}")
        spans.append((s, e, n_tok, text))
    return spans


def select_best_raw_span_for_story(
    reader_model: nn.Module,
    tokenizer: Any,
    background: str,
    branches: Sequence[BranchTarget],
    local_branch_scores: Mapping[str, float],
    *,
    span_tokens: int = 16,
    n_spans: int = 8,
    dense_stride: int | None = None,
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
) -> tuple[RawSpanCandidate, tuple[RawSpanCandidate, ...]]:
    """Select the highest-scoring verbatim raw span under exact multi-branch reader NLL reward."""
    raw_spans = extract_verbatim_token_spans(
        background,
        tokenizer,
        span_tokens=span_tokens,
        n_spans=n_spans,
        dense_stride=dense_stride,
    )
    pairs: list[tuple[str, str]] = []
    for _, _, _, text in raw_spans:
        for br in branches:
            pairs.append((format_reader_prompt(text, None, br.local_prefix), br.target))

    scores = score_continuations_batch(
        reader_model, tokenizer, pairs, device=str(device), batch_size=reader_batch_size
    )
    n_br = len(branches)
    cands: list[RawSpanCandidate] = []
    for idx, (s, e, n_tok, text) in enumerate(raw_spans):
        b_scores: dict[str, float] = {}
        b_gains: dict[str, float] = {}
        for j, br in enumerate(branches):
            lp = float(scores[idx * n_br + j].total_logprob)
            b_scores[br.branch_id] = lp
            b_gains[br.branch_id] = lp - float(local_branch_scores[br.branch_id])
        sel = (
            float(min(b_gains.values()))
            if multi_branch_agg is MultiBranchAgg.MIN
            else float(sum(b_gains.values()))
        )
        cands.append(
            RawSpanCandidate(
                span_index=idx,
                token_start=s,
                token_end=e,
                n_tokens=n_tok,
                text=text,
                branch_scores=b_scores,
                branch_gains_vs_local=b_gains,
                selection_score=sel,
            )
        )
    best = max(cands, key=lambda c: c.selection_score)
    return best, tuple(cands)


# ---------------------------------------------------------------------------
# 3. Verifier-Free Batch-Sibling Contrastive Reward Algebra
# ---------------------------------------------------------------------------


def sample_mismatched_sibling_indices(
    n_examples: int,
    k_siblings: int,
    *,
    seed: int,
) -> dict[int, tuple[int, ...]]:
    """Deterministically sample `K` distinct mismatched sibling indices `j != i` per example."""
    if n_examples < 2:
        return {i: () for i in range(n_examples)}
    k_eff = max(0, min(int(k_siblings), n_examples - 1))
    rng = random.Random(seed)
    out: dict[int, tuple[int, ...]] = {}
    all_idxs = list(range(n_examples))
    for i in range(n_examples):
        pool = [j for j in all_idxs if j != i]
        out[i] = tuple(rng.sample(pool, k=k_eff))
    return out


def compute_sibling_contrastive_reward(
    own_branch_gains: Mapping[str, float] | Sequence[float],
    sibling_branch_gains_list: Sequence[Mapping[str, float] | Sequence[float]],
    *,
    beta: float = 1.0,
    agg: MultiBranchAgg = MultiBranchAgg.SUM,
) -> ContrastiveRewardBreakdown:
    """Compute exact verifier-free batch-sibling contrastive reward:

        R_cont(z_{i,m}) = DeltaLL(z_{i,m}; x_i) - beta * (1/K) * sum_{j in S_i} DeltaLL(z_{i,m}; x_j)

    where DeltaLL(z; x) aggregates branch log-prob gains over local_only.
    Palette-only notes that help mismatched siblings equally score ~0 at beta=1.0,
    while binding-specific notes score strictly positive.
    """
    if beta < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")

    def _agg(gains: Mapping[str, float] | Sequence[float]) -> float:
        vals = list(gains.values()) if isinstance(gains, Mapping) else list(gains)
        if not vals:
            return 0.0
        return float(min(vals)) if agg is MultiBranchAgg.MIN else float(sum(vals))

    own_gain = _agg(own_branch_gains)
    per_sib = tuple(_agg(g) for g in sibling_branch_gains_list)
    mean_sib = float(np.mean(per_sib)) if per_sib else 0.0
    r_cont = float(own_gain - float(beta) * mean_sib)
    return ContrastiveRewardBreakdown(
        own_gain=own_gain,
        mean_sibling_gain=mean_sib,
        per_sibling_gains=per_sib,
        beta=float(beta),
        contrastive_reward=r_cont,
    )


# ---------------------------------------------------------------------------
# 4. Fast DE-030-Safe Batched Same-Prompt Generation (`cache` / `past_key_values`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_batch_continuations_same_prompt(
    model: nn.Module,
    tokenizer: Any,
    context_ids: Sequence[int],
    max_new_tokens: int,
    *,
    n_samples: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    greedy: bool = False,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
    stop_token_ids: set[int] | None = None,
) -> list[tuple[list[int], int, bool]]:
    """Generate `n_samples` continuations in ONE zero-padding batched KV-cache pass.

    Handles both `transformers >= 5.x` (`cache` kwarg) and `4.x` (`past_key_values`)
    cleanly without per-step `train()`/`eval()` mode toggles (`DE-030`).
    """
    if n_samples <= 0:
        return []
    if max_new_tokens <= 0:
        return [([], 0, False) for _ in range(n_samples)]
    if n_samples == 1:
        return [
            generate_token_continuation(
                model,
                tokenizer,
                context_ids,
                max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                greedy=greedy,
                device=device,
                generator=generator,
                stop_token_ids=stop_token_ids,
            )
        ]

    was_training = model.training
    if was_training:
        model.eval()
    dev = torch.device(device)
    max_pos = _model_max_positions(model)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_fb = int(eos_id) if eos_id is not None else int(getattr(tokenizer, "pad_token_id", 0) or 0)
    stops: set[int] = set(stop_token_ids or set())
    if eos_id is not None:
        stops.add(int(eos_id))

    ctx = list(context_ids)
    max_ctx = max(1, max_pos - max_new_tokens)
    if len(ctx) > max_ctx:
        ctx = ctx[-max_ctx:]
    if not ctx:
        ctx = [pad_fb]

    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    kv_param = (
        "cache"
        if "cache" in fwd_params
        else ("past_key_values" if "past_key_values" in fwd_params else None)
    )
    supports_kv = "use_cache" in fwd_params and kv_param is not None
    supports_mask = "attention_mask" in fwd_params

    cur_ids = torch.tensor([ctx] * n_samples, dtype=torch.long, device=dev)
    emitted: list[list[int]] = [[] for _ in range(n_samples)]
    steps: list[int] = [0 for _ in range(n_samples)]
    done: list[bool] = [False for _ in range(n_samples)]
    past_kv: Any = None

    try:
        for _ in range(max_new_tokens):
            if all(done):
                break
            attn_mask = (
                torch.ones((n_samples, cur_ids.shape[1]), dtype=torch.long, device=dev)
                if supports_mask
                else None
            )
            if supports_kv and past_kv is not None:
                assert kv_param is not None
                kw: dict[str, Any] = {
                    "input_ids": cur_ids[:, -1:],
                    kv_param: past_kv,
                    "use_cache": True,
                }
                if supports_mask:
                    kw["attention_mask"] = attn_mask
                out = model(**kw)
            elif supports_kv:
                kw = {"input_ids": cur_ids, "use_cache": True}
                if supports_mask:
                    kw["attention_mask"] = attn_mask
                out = model(**kw)
            elif "use_cache" in fwd_params:
                kw = {"input_ids": cur_ids, "use_cache": False}
                if supports_mask:
                    kw["attention_mask"] = attn_mask
                out = model(**kw)
            else:
                out = model(cur_ids)

            logits = out.logits if hasattr(out, "logits") else out[0]
            if supports_kv:
                past_kv = getattr(out, "past_key_values", None)
                if past_kv is None:
                    past_kv = getattr(out, "cache", None)

            next_tokens: list[int] = []
            for i in range(n_samples):
                if done[i]:
                    next_tokens.append(pad_fb)
                    continue
                nxt = _sample_next_token(
                    logits[i, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    greedy=greedy,
                    generator=generator,
                )
                steps[i] += 1
                if nxt in stops:
                    done[i] = True
                    next_tokens.append(pad_fb)
                else:
                    emitted[i].append(nxt)
                    next_tokens.append(nxt)

            next_col = torch.tensor(next_tokens, dtype=torch.long, device=dev).unsqueeze(1)
            cur_ids = torch.cat([cur_ids, next_col], dim=1)
    finally:
        if was_training:
            model.train()

    return [(emitted[i], steps[i], done[i]) for i in range(n_samples)]


# ---------------------------------------------------------------------------
# 5. Restart-Clean Scoring, Paired Bootstrap CIs & Summary Aggregation
# ---------------------------------------------------------------------------


def precompute_local_and_full_baselines(
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[DerangedNoteExample],
    *,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
) -> dict[str, dict[str, dict[str, ContinuationScore]]]:
    """Precompute `local_only`, `full_context`, and `deranged_local_only` once per split."""
    pairs: list[tuple[str, str]] = []
    index_map: list[tuple[str, str, str]] = []
    for dex in examples:
        for br in dex.branches:
            pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
            index_map.append((dex.example_id, "local_only", br.branch_id))
            pairs.append((format_reader_prompt(None, dex.background, br.local_prefix), br.target))
            index_map.append((dex.example_id, "full_context", br.branch_id))
        for br in dex.deranged_branches:
            pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
            index_map.append((dex.example_id, "deranged_local_only", br.branch_id))
        for br in dex.counterfactual_branches:
            pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
            index_map.append((dex.example_id, "cf_local_only", br.branch_id))

    with _inference_eval_mode(reader_model):
        scores = score_continuations_batch(
            reader_model, tokenizer, pairs, device=str(device), batch_size=reader_batch_size
        )

    out: dict[str, dict[str, dict[str, ContinuationScore]]] = {
        dex.example_id: {
            "local_only": {},
            "full_context": {},
            "deranged_local_only": {},
            "cf_local_only": {},
        }
        for dex in examples
    }
    for (eid, key, bid), sc in zip(index_map, scores, strict=True):
        out[eid][key][bid] = sc
    return out


def evaluate_deranged_arms(
    reader_model: nn.Module,
    tokenizer: Any,
    dex: DerangedNoteExample,
    note_matched: str,
    note_deranged: str,
    note_swapped: str,
    *,
    precomputed: Mapping[str, Mapping[str, ContinuationScore]] | None = None,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
) -> dict[str, DerangedArmScores]:
    """Restart-clean (`use_cache=False`) scoring of `note_matched`, `note_deranged`, `note_swapped`."""
    pairs: list[tuple[str, str]] = []
    need_base = precomputed is None
    for br in dex.branches:
        if need_base:
            pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
            pairs.append((format_reader_prompt(None, dex.background, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(note_matched, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(note_deranged, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(note_swapped, None, br.local_prefix), br.target))

    scores = score_continuations_batch(
        reader_model, tokenizer, pairs, device=str(device), batch_size=reader_batch_size
    )
    stride = 5 if need_base else 3
    out: dict[str, DerangedArmScores] = {}
    for idx, br in enumerate(dex.branches):
        base = idx * stride
        if need_base:
            loc = scores[base + 0]
            full = scores[base + 1]
            nm = scores[base + 2]
            nd = scores[base + 3]
            ns = scores[base + 4]
        else:
            assert precomputed is not None
            loc = precomputed["local_only"][br.branch_id]
            full = precomputed["full_context"][br.branch_id]
            nm = scores[base + 0]
            nd = scores[base + 1]
            ns = scores[base + 2]
        out[br.branch_id] = DerangedArmScores(
            local_only=loc,
            full_context=full,
            note_matched=nm,
            note_deranged=nd,
            note_swapped=ns,
        )
    return out


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 92001,
) -> dict[str, float]:
    """Deterministic paired bootstrap CI over example-level deltas."""
    arr = np.asarray(list(deltas), dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0.0}
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n == 1:
        return {"mean": mean_val, "std": 0.0, "ci_low": mean_val, "ci_high": mean_val, "n": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean": mean_val, "std": std_val, "ci_low": lo, "ci_high": hi, "n": float(n)}


def _pairwise_branch_stats(
    note_lps: Sequence[Sequence[float]],
    ref_lps: Sequence[Sequence[float]],
    *,
    tie_tol: float = 1e-6,
    bootstrap_seed: int = 92001,
    bootstrap_resamples: int = 2000,
) -> tuple[dict[str, Any], list[float]]:
    """Compute branch/example rescues, McNemar p-values, and example-level bootstrap 95% CI."""
    n_ex = len(note_lps)
    if n_ex == 0:
        return (
            {
                "mean_log_gain": 0.0,
                "rescues": 0,
                "damage": 0,
                "ties": 0,
                "net_rescues": 0,
                "net_outcome_rate": 0.0,
                "mcnemar_branch_p": 1.0,
                "example_rescues": 0,
                "example_damage": 0,
                "example_ties": 0,
                "example_net_rescues": 0,
                "mcnemar_example_p": 1.0,
                "both_branches_improve_count": 0,
                "both_branches_improve_rate": 0.0,
                "both_branches_lose_count": 0,
                "both_branches_lose_rate": 0.0,
                "both_branch_margin": 0.0,
                "bootstrap_ci_95": {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0.0},
            },
            [],
        )

    br_deltas: list[float] = []
    ex_mean_deltas: list[float] = []
    rescues = damage = ties = 0
    ex_rescues = ex_damage = ex_ties = 0
    both_win = both_lose = 0

    for n_b, r_b in zip(note_lps, ref_lps, strict=True):
        ds = [nv - rv for nv, rv in zip(n_b, r_b, strict=True)]
        br_deltas.extend(ds)
        ex_mean = float(np.mean(ds))
        ex_mean_deltas.append(ex_mean)
        for d in ds:
            if d > tie_tol:
                rescues += 1
            elif d < -tie_tol:
                damage += 1
            else:
                ties += 1
        if all(d > tie_tol for d in ds):
            both_win += 1
        elif all(d < -tie_tol for d in ds):
            both_lose += 1
        if ex_mean > tie_tol:
            ex_rescues += 1
        elif ex_mean < -tie_tol:
            ex_damage += 1
        else:
            ex_ties += 1

    n_br = max(1, len(br_deltas))
    ci = paired_bootstrap_ci(
        ex_mean_deltas, n_resamples=bootstrap_resamples, seed=bootstrap_seed
    )
    return (
        {
            "mean_log_gain": float(np.mean(br_deltas)),
            "rescues": int(rescues),
            "damage": int(damage),
            "ties": int(ties),
            "net_rescues": int(rescues - damage),
            "net_outcome_rate": float((rescues - damage) / n_br),
            "mcnemar_branch_p": float(exact_tail(rescues, damage)),
            "example_rescues": int(ex_rescues),
            "example_damage": int(ex_damage),
            "example_ties": int(ex_ties),
            "example_net_rescues": int(ex_rescues - ex_damage),
            "mcnemar_example_p": float(exact_tail(ex_rescues, ex_damage)),
            "both_branches_improve_count": int(both_win),
            "both_branches_improve_rate": float(both_win / n_ex),
            "both_branches_lose_count": int(both_lose),
            "both_branches_lose_rate": float(both_lose / n_ex),
            "both_branch_margin": float((both_win - both_lose) / n_ex),
            "bootstrap_ci_95": ci,
        },
        ex_mean_deltas,
    )


def summarize_deranged_records(
    records: Sequence[Mapping[str, Any]],
    *,
    tie_tol: float = 1e-6,
    bootstrap_seed: int = 92001,
    bootstrap_resamples: int = 2000,
) -> dict[str, Any]:
    """Summarize multi-branch records under `vs_local`, `vs_deranged`, and `vs_swapped`."""
    n_ex = len(records)
    arm_names = ("local_only", "full_context", "note_matched", "note_deranged", "note_swapped")
    arm_totals: dict[str, list[float]] = {a: [] for a in arm_names}
    note_lps: list[list[float]] = []
    loc_lps: list[list[float]] = []
    der_lps: list[list[float]] = []
    sw_lps: list[list[float]] = []
    full_vs_loc: list[float] = []
    der_b0: list[float] = []
    der_b1: list[float] = []
    swap_ed: list[float] = []
    swap_un: list[float] = []

    for rec in records:
        arms_map: Mapping[str, DerangedArmScores] = rec["arms"]
        meta = rec.get("metadata", {})
        bids = list(arms_map.keys())
        e_n, e_l, e_d, e_s = [], [], [], []
        for bid in bids:
            a = arms_map[bid]
            for nm in arm_names:
                arm_totals[nm].append(getattr(a, nm).total_logprob)
            e_n.append(a.note_matched.total_logprob)
            e_l.append(a.local_only.total_logprob)
            e_d.append(a.note_deranged.total_logprob)
            e_s.append(a.note_swapped.total_logprob)
            full_vs_loc.append(a.full_context.total_logprob - a.local_only.total_logprob)
        note_lps.append(e_n)
        loc_lps.append(e_l)
        der_lps.append(e_d)
        sw_lps.append(e_s)

        if "branch_0" in arms_map:
            a0 = arms_map["branch_0"]
            der_b0.append(a0.note_matched.total_logprob - a0.note_deranged.total_logprob)
        if "branch_1" in arms_map:
            a1 = arms_map["branch_1"]
            der_b1.append(a1.note_matched.total_logprob - a1.note_deranged.total_logprob)

        ed_id = str(meta.get("edited_branch", "branch_0"))
        un_id = str(meta.get("unedited_branch", "branch_1"))
        if ed_id in arms_map:
            ae = arms_map[ed_id]
            swap_ed.append(ae.note_matched.total_logprob - ae.note_swapped.total_logprob)
        if un_id in arms_map and un_id != ed_id:
            au = arms_map[un_id]
            swap_un.append(au.note_matched.total_logprob - au.note_swapped.total_logprob)

    vs_local, per_ex_local = _pairwise_branch_stats(
        note_lps, loc_lps, tie_tol=tie_tol, bootstrap_seed=bootstrap_seed, bootstrap_resamples=bootstrap_resamples
    )
    vs_deranged, per_ex_deranged = _pairwise_branch_stats(
        note_lps, der_lps, tie_tol=tie_tol, bootstrap_seed=bootstrap_seed + 1, bootstrap_resamples=bootstrap_resamples
    )
    vs_swapped, per_ex_swapped = _pairwise_branch_stats(
        note_lps, sw_lps, tie_tol=tie_tol, bootstrap_seed=bootstrap_seed + 2, bootstrap_resamples=bootstrap_resamples
    )

    mean_full_vs_loc = float(np.mean(full_vs_loc)) if full_vs_loc else 0.0
    bg_rec = float(vs_local["mean_log_gain"] / mean_full_vs_loc) if abs(mean_full_vs_loc) > 1e-12 else 0.0
    sw_ed_m = float(np.mean(swap_ed)) if swap_ed else 0.0
    sw_un_m = float(np.mean(swap_un)) if swap_un else 0.0

    return {
        "n_examples": int(n_ex),
        "n_branches_total": int(sum(len(x) for x in note_lps)),
        "mean_total_logprob": {
            nm: (float(np.mean(arm_totals[nm])) if arm_totals[nm] else 0.0) for nm in arm_names
        },
        "mean_log_gain_full_vs_local": mean_full_vs_loc,
        "background_recovery_ratio": bg_rec,
        "vs_local": vs_local,
        "vs_deranged": vs_deranged,
        "vs_swapped": vs_swapped,
        "deranged_delta_branch_0": float(np.mean(der_b0)) if der_b0 else 0.0,
        "deranged_delta_branch_1": float(np.mean(der_b1)) if der_b1 else 0.0,
        "swap_delta_edited_branch": sw_ed_m,
        "swap_delta_unedited_branch": sw_un_m,
        "targeted_swap_specificity": float(sw_ed_m - sw_un_m),
        "swap_specificity_ratio": float(abs(sw_ed_m) / max(abs(sw_un_m), 1e-9)) if swap_ed else 0.0,
        "per_example_vs_local": per_ex_local,
        "per_example_vs_deranged": per_ex_deranged,
        "per_example_vs_swapped": per_ex_swapped,
    }


def _evaluate_note_triples(
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[DerangedNoteExample],
    triples: Sequence[tuple[str, str, str]],
    *,
    precomputed_baselines: Mapping[str, Mapping[str, Mapping[str, ContinuationScore]]],
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
    bootstrap_resamples: int = 2000,
) -> dict[str, Any]:
    """Score `(note_orig, note_deranged, note_swapped)` triples with full diversity & copy stats."""
    records: list[dict[str, Any]] = []
    orig_notes: list[str] = []
    note_lens: list[int] = []
    bg_lens: list[int] = []
    copy_metrics: list[dict[str, Any]] = []

    with _inference_eval_mode(reader_model):
        for dex, (n_orig, n_der, n_sw) in zip(examples, triples, strict=True):
            arms = evaluate_deranged_arms(
                reader_model,
                tokenizer,
                dex,
                n_orig,
                n_der,
                n_sw,
                precomputed=precomputed_baselines[dex.example_id],
                device=device,
                reader_batch_size=reader_batch_size,
            )
            records.append({"example_id": dex.example_id, "arms": arms, "metadata": dict(dex.metadata)})
            orig_notes.append(n_orig)
            n_ids = tokenizer.encode(n_orig, add_special_tokens=False)
            bg_ids = tokenizer.encode(dex.background, add_special_tokens=False)
            note_lens.append(len(n_ids))
            bg_lens.append(len(bg_ids))
            copy_metrics.append(compute_verbatim_copy_metrics(n_ids, bg_ids))

    summary = summarize_deranged_records(records, bootstrap_resamples=bootstrap_resamples)
    counts = Counter(orig_notes)
    mean_note_tok = float(np.mean(note_lens)) if note_lens else 0.0
    mean_bg_tok = float(np.mean(bg_lens)) if bg_lens else 0.0
    return {
        "n_examples": len(examples),
        "summary": summary,
        "note_diversity": {
            "unique_note_fraction": float(len(counts) / max(1, len(orig_notes))),
            "top_note_fraction": float(counts.most_common(1)[0][1] / max(1, len(orig_notes))) if counts else 0.0,
            "mean_note_tokens": mean_note_tok,
            "max_note_tokens_observed": int(max(note_lens)) if note_lens else 0,
            "mean_note_chars": float(np.mean([len(n) for n in orig_notes])) if orig_notes else 0.0,
            "mean_background_tokens": mean_bg_tok,
            "compression_ratio_tokens": compute_compression_ratio(mean_note_tok, mean_bg_tok),
        },
        "verbatim_copy_metrics": _aggregate_copy_metrics(copy_metrics),
        "sample_notes": orig_notes[:5],
    }


# ---------------------------------------------------------------------------
# 6. Batched BoN-Multi Search (Total NLL & Verifier-Free Sibling-Contrastive)
# ---------------------------------------------------------------------------


def run_bon_search_exp092(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    dex: DerangedNoteExample,
    *,
    background_override: str | None = None,
    branches_override: Sequence[BranchTarget] | None = None,
    local_branch_scores: Mapping[str, float],
    reward_type: RewardType = RewardType.TOTAL_NLL,
    sibling_examples: Sequence[DerangedNoteExample] = (),
    sibling_local_scores: Mapping[str, Mapping[str, float]] | None = None,
    contrastive_beta: float = 1.0,
    n_candidates: int = 8,
    max_note_tokens: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
    seed: int = 0,
) -> ContrastiveBoNResult:
    """Batched flat `BoN-Multi` (`N` candidates) supporting `total_nll` and `sibling_contrastive`."""
    bg_text = background_override if background_override is not None else dex.background
    branches = tuple(branches_override) if branches_override is not None else dex.branches
    if not branches:
        raise ValueError(f"Example {dex.example_id} has no branches")

    prompt_str = format_exp089_writer_prompt(bg_text, style=prompt_style, tokenizer=tokenizer)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    w_dev = _model_device(writer_model, device)
    gen = torch.Generator(device=w_dev)
    gen.manual_seed(seed)

    budget = BudgetLedger()
    with _inference_eval_mode(writer_model, reader_model):
        raw_gens = generate_batch_continuations_same_prompt(
            writer_model,
            tokenizer,
            prompt_ids,
            max_note_tokens,
            n_samples=n_candidates,
            temperature=temperature,
            top_p=top_p,
            greedy=False,
            device=device,
            generator=gen,
        )

        notes_decoded: list[str] = []
        for gen_ids, steps_used, _ in raw_gens:
            budget.writer_prompt_tokens += len(prompt_ids)
            budget.generated_tokens += steps_used
            notes_decoded.append(decode_note_ids(tokenizer, gen_ids))

        # Build ONE flat list of (prompt, target) scoring pairs across all N candidates
        # x (own story + K mismatched training siblings).
        use_sibs = reward_type is RewardType.SIBLING_CONTRASTIVE and len(sibling_examples) > 0
        sibs = tuple(sibling_examples) if use_sibs else ()
        pairs: list[tuple[str, str]] = []
        layout: list[tuple[int, int, str]] = []  # (cand_idx, story_slot [-1=own, >=0=sib], branch_id)

        for c_idx, note_text in enumerate(notes_decoded):
            for br in branches:
                pairs.append((format_reader_prompt(note_text, None, br.local_prefix), br.target))
                layout.append((c_idx, -1, br.branch_id))
            for s_idx, s_dex in enumerate(sibs):
                for s_br in s_dex.branches:
                    pairs.append((format_reader_prompt(note_text, None, s_br.local_prefix), s_br.target))
                    layout.append((c_idx, s_idx, s_br.branch_id))

        scores = score_continuations_batch(
            reader_model, tokenizer, pairs, device=str(device), batch_size=reader_batch_size
        )
        budget.reader_scoring_calls += len(pairs)
        for p_str, tgt_str in pairs:
            budget.reader_input_tokens += len(
                tokenizer.encode(p_str, add_special_tokens=False)
            ) + len(tokenizer.encode(tgt_str, add_special_tokens=False))

    own_gains_by_c: list[dict[str, float]] = [{} for _ in range(n_candidates)]
    sib_gains_by_c: list[list[dict[str, float]]] = [
        [{} for _ in range(len(sibs))] for _ in range(n_candidates)
    ]
    for (c_idx, slot, bid), cs in zip(layout, scores, strict=True):
        lp = float(cs.total_logprob)
        if slot == -1:
            own_gains_by_c[c_idx][bid] = lp - float(local_branch_scores[bid])
        else:
            assert sibling_local_scores is not None
            s_eid = sibs[slot].example_id
            sib_gains_by_c[c_idx][slot][bid] = lp - float(sibling_local_scores[s_eid][bid])

    candidates: list[ContrastiveBoNCandidate] = []
    for c_idx, (gen_ids, _, hit_eos) in enumerate(raw_gens):
        if use_sibs:
            bd = compute_sibling_contrastive_reward(
                own_gains_by_c[c_idx],
                sib_gains_by_c[c_idx],
                beta=contrastive_beta,
                agg=multi_branch_agg,
            )
            own_g = bd.own_gain
            mean_sib_g = bd.mean_sibling_gain
            sel_score = bd.contrastive_reward
        else:
            bd = compute_sibling_contrastive_reward(
                own_gains_by_c[c_idx], (), beta=0.0, agg=multi_branch_agg
            )
            own_g = bd.own_gain
            mean_sib_g = 0.0
            sel_score = bd.own_gain

        candidates.append(
            ContrastiveBoNCandidate(
                note=notes_decoded[c_idx],
                note_token_ids=tuple(int(t) for t in gen_ids),
                n_tokens=len(gen_ids),
                own_branch_gains=own_gains_by_c[c_idx],
                own_gain=own_g,
                mean_sibling_gain=mean_sib_g,
                selection_score=sel_score,
                hit_eos=hit_eos,
            )
        )

    # Anti-sabotage guard for contrastive selection: among candidates with own_gain > 0
    # (if any exist), maximize contrastive selection_score; else fall back to overall max.
    if reward_type is RewardType.SIBLING_CONTRASTIVE:
        pos_own = [c for c in candidates if c.own_gain > 0.0]
        pool = pos_own if pos_own else candidates
        best = max(pool, key=lambda c: c.selection_score)
    else:
        best = max(candidates, key=lambda c: c.selection_score)

    unique_frac = float(len({c.note for c in candidates}) / max(1, len(candidates)))
    arr = np.array([c.selection_score for c in candidates], dtype=np.float64)
    score_std = float(arr.std(ddof=0)) if arr.size > 1 else 0.0

    return ContrastiveBoNResult(
        example_id=dex.example_id,
        best_candidate=best,
        all_candidates=tuple(candidates),
        sibling_ids=tuple(s.example_id for s in sibs),
        budget=budget,
        unique_note_fraction=unique_frac,
        score_std=score_std,
    )


# ---------------------------------------------------------------------------
# 7. Stage 0: Full-Binding Derangement / Oracles / Raw Spans / Cap Sweep + Gate
# ---------------------------------------------------------------------------


def evaluate_stage0_kill_gate(
    stage0_arms: Mapping[str, Any],
    *,
    caps: Sequence[int],
    thresholds: Stage0GateThresholds = Stage0GateThresholds(),
) -> dict[str, Any]:
    """Programmatically evaluate the 3 strict Stage 0 kill conditions.

    KILL Track 3 if ANY of:
      (i)   full_state_oracle - palette_only_oracle < 0.50 nats on vs_deranged
            OR < 0.30 nats on vs_local;
      (ii)  best_of_8_raw_16tok_spans is within 0.25 nats of (or beats)
            BoN-Multi (cap=16) on BOTH vs_local AND vs_deranged;
      (iii) BoN-Multi (cap=32 or 64) fails to gain >= +0.25 nats on vs_deranged
            over base_writer (cap=16).
    """
    pal_s = stage0_arms["palette_only_oracle"]["summary"]
    full_s = stage0_arms["full_state_oracle"]["summary"]
    raw_s = stage0_arms["best_of_8_raw_16tok_spans"]["summary"]

    headroom_der = float(full_s["vs_deranged"]["mean_log_gain"] - pal_s["vs_deranged"]["mean_log_gain"])
    headroom_loc = float(full_s["vs_local"]["mean_log_gain"] - pal_s["vs_local"]["mean_log_gain"])
    kill_i = bool(
        headroom_der < thresholds.min_oracle_deranged_headroom
        or headroom_loc < thresholds.min_oracle_local_headroom
    )

    # Identify base cap (16 in real mode, or min cap in synthetic smoke)
    base_cap = 16 if 16 in caps else min(caps)
    bon_base_key = f"bon_multi_cap{base_cap}"
    base_w_key = f"base_writer_cap{base_cap}"
    bon_base_s = stage0_arms[bon_base_key]["summary"]
    base_w_s = stage0_arms[base_w_key]["summary"]

    bon_minus_raw_loc = float(bon_base_s["vs_local"]["mean_log_gain"] - raw_s["vs_local"]["mean_log_gain"])
    bon_minus_raw_der = float(
        bon_base_s["vs_deranged"]["mean_log_gain"] - raw_s["vs_deranged"]["mean_log_gain"]
    )
    kill_ii = bool(
        bon_minus_raw_loc <= thresholds.max_raw_span_gap_to_bon16
        and bon_minus_raw_der <= thresholds.max_raw_span_gap_to_bon16
    )

    long_caps = [c for c in caps if c in (32, 64)] or [c for c in caps if c > base_cap]
    long_gains: dict[str, float] = {}
    base_w_der = float(base_w_s["vs_deranged"]["mean_log_gain"])
    for c in long_caps:
        ckey = f"bon_multi_cap{c}"
        if ckey in stage0_arms:
            long_gains[ckey] = float(stage0_arms[ckey]["summary"]["vs_deranged"]["mean_log_gain"] - base_w_der)
    best_long_gain = max(long_gains.values()) if long_gains else float("-inf")
    kill_iii = bool(best_long_gain < thresholds.min_long_bon_over_base16_deranged)

    passed = not (kill_i or kill_ii or kill_iii)
    reasons: list[str] = []
    if kill_i:
        reasons.append(
            f"Kill (i) insufficient binding headroom: deranged={headroom_der:.4f} (<{thresholds.min_oracle_deranged_headroom}) "
            f"or local={headroom_loc:.4f} (<{thresholds.min_oracle_local_headroom})"
        )
    if kill_ii:
        reasons.append(
            f"Kill (ii) best_of_8_raw_16tok_spans within {thresholds.max_raw_span_gap_to_bon16} nats of "
            f"{bon_base_key} on BOTH vs_local ({bon_minus_raw_loc:+.4f}) and vs_deranged ({bon_minus_raw_der:+.4f})"
        )
    if kill_iii:
        reasons.append(
            f"Kill (iii) longer-cap BoN-Multi max vs_deranged gain over {base_w_key} is "
            f"{best_long_gain:+.4f} (<{thresholds.min_long_bon_over_base16_deranged})"
        )

    return {
        "passed": passed,
        "verdict": Stage0Verdict.PASSED.value if passed else Stage0Verdict.FAILED_KILL_TRACK3.value,
        "kill_i_insufficient_headroom": {
            "triggered": kill_i,
            "oracle_deranged_headroom": headroom_der,
            "oracle_local_headroom": headroom_loc,
            "palette_only_vs_deranged": float(pal_s["vs_deranged"]["mean_log_gain"]),
        },
        "kill_ii_raw_spans_match_bon16": {
            "triggered": kill_ii,
            "bon_cap_compared": base_cap,
            "bon_minus_raw_vs_local": bon_minus_raw_loc,
            "bon_minus_raw_vs_deranged": bon_minus_raw_der,
        },
        "kill_iii_long_bon_no_deranged_gain": {
            "triggered": kill_iii,
            "base_cap_compared": base_cap,
            "long_cap_gains_vs_base_deranged": long_gains,
            "max_long_cap_gain_vs_base_deranged": (
                best_long_gain if math.isfinite(best_long_gain) else None
            ),
        },
        "kill_reasons": reasons,
        "thresholds": asdict(thresholds),
    }


def _count_exact_bindings_in_note(note: str, dex: DerangedNoteExample) -> int:
    """Heuristic diagnostic counting how many `(obj, final_color)` pairs co-occur cleanly in `note`."""
    low = note.lower()
    obj_0, obj_1 = dex.metadata["obj_0"].lower(), dex.metadata["obj_1"].lower()
    t0, t1 = dex.orig_targets[0].lower(), dex.orig_targets[1].lower()
    hits = 0
    for obj, col in ((obj_0, t0), (obj_1, t1)):
        # Match either "obj: col" / "obj is in ... col" / "col noun: obj" within 25 chars
        p1 = re.search(rf"\b{re.escape(obj)}\b.{{0,25}}\b{re.escape(col)}\b", low)
        p2 = re.search(rf"\b{re.escape(col)}\b.{{0,25}}\b{re.escape(obj)}\b", low)
        if p1 or p2:
            hits += 1
    return hits


def audit_exp089_sample_notes(
    reader_model: nn.Module,
    tokenizer: Any,
    eval_examples: Sequence[DerangedNoteExample],
    exp089_json_path: str | Path,
    *,
    precomputed_baselines: Mapping[str, Mapping[str, Mapping[str, ContinuationScore]]],
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
) -> dict[str, Any] | None:
    """Rescore saved `sample_notes` from `EXP-089` Stage 2 on matching `eval_examples[:k]`."""
    p = Path(exp089_json_path)
    if not p.exists():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    reg = doc.get("stage2", {}).get("regimes", {}).get(RegimeChoice.STATE_TRACKING_BURIED_MID.value)
    if not isinstance(reg, dict):
        return None

    out: dict[str, Any] = {
        "source_json": str(p),
        "full_split_count": len(eval_examples),
        "sample_only_note": (
            "EXP-089 Stage 2 saved only the first 5 eval notes (`sample_notes`) without "
            "per-example deranged notes; rescored strictly on matching `eval[0:5]` as a sanity audit."
        ),
        "writers": {},
    }

    for label, key in (
        ("exp089_base_writer_samples", "base_writer_eval"),
        ("exp089_exit_writer_samples", "final_exit_writer_eval"),
        ("exp089_control_writer_samples", "final_control_writer_eval"),
    ):
        notes = reg.get(key, {}).get("sample_notes", [])
        k = min(len(notes), len(eval_examples))
        if k == 0:
            continue
        sub_ex = eval_examples[:k]
        pairs: list[tuple[str, str]] = []
        for dex, note in zip(sub_ex, notes[:k], strict=True):
            for br in dex.branches:
                pairs.append((format_reader_prompt(note, None, br.local_prefix), br.target))
        with _inference_eval_mode(reader_model):
            scores = score_continuations_batch(
                reader_model, tokenizer, pairs, device=str(device), batch_size=reader_batch_size
            )
        gains: list[float] = []
        binding_hits: list[int] = []
        per_item: list[dict[str, Any]] = []
        for idx, (dex, note) in enumerate(zip(sub_ex, notes[:k], strict=True)):
            ex_g = []
            for j, br in enumerate(dex.branches):
                lp = float(scores[idx * len(dex.branches) + j].total_logprob)
                loc = float(precomputed_baselines[dex.example_id]["local_only"][br.branch_id].total_logprob)
                ex_g.append(lp - loc)
            gains.extend(ex_g)
            bh = _count_exact_bindings_in_note(note, dex)
            binding_hits.append(bh)
            per_item.append(
                {
                    "example_id": dex.example_id,
                    "note": note,
                    "mean_gain_vs_local": float(np.mean(ex_g)),
                    "exact_bindings_matched": int(bh),
                    "true_bindings": f"{dex.metadata['obj_0']}->{dex.orig_targets[0]}, {dex.metadata['obj_1']}->{dex.orig_targets[1]}",
                }
            )
        out["writers"][label] = {
            "sample_only_count": int(k),
            "mean_log_gain_vs_local": float(np.mean(gains)) if gains else 0.0,
            "mean_exact_bindings_of_2": float(np.mean(binding_hits)) if binding_hits else 0.0,
            "items": per_item,
        }
    return out


def run_stage0_derangement_gate(
    model: nn.Module,
    tokenizer: Any,
    eval_examples: Sequence[DerangedNoteExample],
    *,
    caps: Sequence[int] = (16, 32, 64),
    n_candidates: int = 8,
    raw_span_tokens: int = 16,
    raw_span_count: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    exp089_stage2_json: str | Path | None = None,
    thresholds: Stage0GateThresholds = Stage0GateThresholds(),
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
    bootstrap_resamples: int = 2000,
    seed: int = 8901,
) -> dict[str, Any]:
    """Run full Stage 0 diagnostic gate (ZERO training) and evaluate the 3 kill triggers."""
    dev = torch.device(device)
    freeze_model_strict(model)
    caps_sorted = tuple(sorted({int(c) for c in caps}))
    if not caps_sorted:
        raise ValueError("caps must be non-empty")

    precomputed = precompute_local_and_full_baselines(
        model, tokenizer, eval_examples, device=dev, reader_batch_size=reader_batch_size
    )

    arms_out: dict[str, Any] = {}

    # 1. Oracle ceilings: palette_only_oracle vs full_state_oracle (<= 16 tokens)
    pal_triples = [
        (
            make_palette_only_oracle_note(dex),
            make_palette_only_oracle_note(dex),
            make_palette_only_oracle_note(dex),
        )
        for dex in eval_examples
    ]
    arms_out["palette_only_oracle"] = _evaluate_note_triples(
        model,
        tokenizer,
        eval_examples,
        pal_triples,
        precomputed_baselines=precomputed,
        device=dev,
        reader_batch_size=reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
    )

    full_triples = [
        (
            make_full_state_oracle_note(dex, view="orig"),
            make_full_state_oracle_note(dex, view="deranged"),
            make_full_state_oracle_note(dex, view="swapped"),
        )
        for dex in eval_examples
    ]
    arms_out["full_state_oracle"] = _evaluate_note_triples(
        model,
        tokenizer,
        eval_examples,
        full_triples,
        precomputed_baselines=precomputed,
        device=dev,
        reader_batch_size=reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
    )

    # 2. Missing raw-span baselines: best_of_8_raw_16tok_spans + oracle_best_raw_16tok_span
    raw8_triples: list[tuple[str, str, str]] = []
    raw_oracle_triples: list[tuple[str, str, str]] = []
    dense_stride = max(1, raw_span_tokens // 4)

    with _inference_eval_mode(model):
        for dex in eval_examples:
            loc_orig = {
                bid: sc.total_logprob
                for bid, sc in precomputed[dex.example_id]["local_only"].items()
            }
            loc_der = {
                bid: sc.total_logprob
                for bid, sc in precomputed[dex.example_id]["deranged_local_only"].items()
            }
            loc_cf = {
                bid: sc.total_logprob
                for bid, sc in precomputed[dex.example_id]["cf_local_only"].items()
            }

            best_orig, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.background,
                dex.branches,
                loc_orig,
                span_tokens=raw_span_tokens,
                n_spans=raw_span_count,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            best_der, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.deranged_background,
                dex.deranged_branches,
                loc_der,
                span_tokens=raw_span_tokens,
                n_spans=raw_span_count,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            best_cf, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.counterfactual_background,
                dex.counterfactual_branches,
                loc_cf,
                span_tokens=raw_span_tokens,
                n_spans=raw_span_count,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            raw8_triples.append((best_orig.text, best_der.text, best_cf.text))

            ora_orig, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.background,
                dex.branches,
                loc_orig,
                span_tokens=raw_span_tokens,
                dense_stride=dense_stride,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            ora_der, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.deranged_background,
                dex.deranged_branches,
                loc_der,
                span_tokens=raw_span_tokens,
                dense_stride=dense_stride,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            ora_cf, _ = select_best_raw_span_for_story(
                model,
                tokenizer,
                dex.counterfactual_background,
                dex.counterfactual_branches,
                loc_cf,
                span_tokens=raw_span_tokens,
                dense_stride=dense_stride,
                device=dev,
                reader_batch_size=reader_batch_size,
            )
            raw_oracle_triples.append((ora_orig.text, ora_der.text, ora_cf.text))

    arms_out["best_of_8_raw_16tok_spans"] = _evaluate_note_triples(
        model,
        tokenizer,
        eval_examples,
        raw8_triples,
        precomputed_baselines=precomputed,
        device=dev,
        reader_batch_size=reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
    )
    arms_out["oracle_best_raw_16tok_span"] = _evaluate_note_triples(
        model,
        tokenizer,
        eval_examples,
        raw_oracle_triples,
        precomputed_baselines=precomputed,
        device=dev,
        reader_batch_size=reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
    )

    # 3. Base writer greedy cap sweep (single greedy decode at max_cap, exact prefix slice per cap)
    max_cap = max(caps_sorted)
    greedy_ids_per_ex: list[tuple[list[int], list[int], list[int]]] = []
    with _inference_eval_mode(model):
        for dex in eval_examples:
            p_o = tokenizer.encode(
                format_exp089_writer_prompt(dex.background, style=prompt_style, tokenizer=tokenizer),
                add_special_tokens=False,
            )
            p_d = tokenizer.encode(
                format_exp089_writer_prompt(
                    dex.deranged_background, style=prompt_style, tokenizer=tokenizer
                ),
                add_special_tokens=False,
            )
            p_c = tokenizer.encode(
                format_exp089_writer_prompt(
                    dex.counterfactual_background, style=prompt_style, tokenizer=tokenizer
                ),
                add_special_tokens=False,
            )
            id_o, _, _ = generate_token_continuation(model, tokenizer, p_o, max_cap, greedy=True, device=dev)
            id_d, _, _ = generate_token_continuation(model, tokenizer, p_d, max_cap, greedy=True, device=dev)
            id_c, _, _ = generate_token_continuation(model, tokenizer, p_c, max_cap, greedy=True, device=dev)
            greedy_ids_per_ex.append((id_o, id_d, id_c))

    for cap in caps_sorted:
        cap_triples = [
            (
                decode_note_ids(tokenizer, io[:cap]),
                decode_note_ids(tokenizer, id_[:cap]),
                decode_note_ids(tokenizer, ic[:cap]),
            )
            for io, id_, ic in greedy_ids_per_ex
        ]
        arms_out[f"base_writer_cap{cap}"] = _evaluate_note_triples(
            model,
            tokenizer,
            eval_examples,
            cap_triples,
            precomputed_baselines=precomputed,
            device=dev,
            reader_batch_size=reader_batch_size,
            bootstrap_resamples=bootstrap_resamples,
        )

    # 4. Symmetric BoN-Multi (N=8) cap sweep across {16, 32, 64}
    for cap in caps_sorted:
        bon_triples: list[tuple[str, str, str]] = []
        agg_budget = BudgetLedger()
        with _inference_eval_mode(model):
            for e_idx, dex in enumerate(eval_examples):
                loc_orig = {
                    bid: sc.total_logprob
                    for bid, sc in precomputed[dex.example_id]["local_only"].items()
                }
                loc_der = {
                    bid: sc.total_logprob
                    for bid, sc in precomputed[dex.example_id]["deranged_local_only"].items()
                }
                loc_cf = {
                    bid: sc.total_logprob
                    for bid, sc in precomputed[dex.example_id]["cf_local_only"].items()
                }
                res_o = run_bon_search_exp092(
                    model,
                    model,
                    tokenizer,
                    dex,
                    local_branch_scores=loc_orig,
                    reward_type=RewardType.TOTAL_NLL,
                    n_candidates=n_candidates,
                    max_note_tokens=cap,
                    temperature=temperature,
                    top_p=top_p,
                    prompt_style=prompt_style,
                    device=dev,
                    reader_batch_size=reader_batch_size,
                    seed=seed + 1000 * cap + e_idx,
                )
                res_d = run_bon_search_exp092(
                    model,
                    model,
                    tokenizer,
                    dex,
                    background_override=dex.deranged_background,
                    branches_override=dex.deranged_branches,
                    local_branch_scores=loc_der,
                    reward_type=RewardType.TOTAL_NLL,
                    n_candidates=n_candidates,
                    max_note_tokens=cap,
                    temperature=temperature,
                    top_p=top_p,
                    prompt_style=prompt_style,
                    device=dev,
                    reader_batch_size=reader_batch_size,
                    seed=seed + 1000 * cap + 50000 + e_idx,
                )
                res_c = run_bon_search_exp092(
                    model,
                    model,
                    tokenizer,
                    dex,
                    background_override=dex.counterfactual_background,
                    branches_override=dex.counterfactual_branches,
                    local_branch_scores=loc_cf,
                    reward_type=RewardType.TOTAL_NLL,
                    n_candidates=n_candidates,
                    max_note_tokens=cap,
                    temperature=temperature,
                    top_p=top_p,
                    prompt_style=prompt_style,
                    device=dev,
                    reader_batch_size=reader_batch_size,
                    seed=seed + 1000 * cap + 90000 + e_idx,
                )
                agg_budget.add(res_o.budget)
                agg_budget.add(res_d.budget)
                agg_budget.add(res_c.budget)
                bon_triples.append(
                    (
                        res_o.best_candidate.note,
                        res_d.best_candidate.note,
                        res_c.best_candidate.note,
                    )
                )

        bon_eval = _evaluate_note_triples(
            model,
            tokenizer,
            eval_examples,
            bon_triples,
            precomputed_baselines=precomputed,
            device=dev,
            reader_batch_size=reader_batch_size,
            bootstrap_resamples=bootstrap_resamples,
        )
        bon_eval["search_budget"] = agg_budget.to_dict(count_model_params(model))
        arms_out[f"bon_multi_cap{cap}"] = bon_eval

    # 5. Optional EXP-089 Stage 2 saved sample_notes audit
    exp089_audit = (
        audit_exp089_sample_notes(
            model,
            tokenizer,
            eval_examples,
            exp089_stage2_json,
            precomputed_baselines=precomputed,
            device=dev,
            reader_batch_size=reader_batch_size,
        )
        if exp089_stage2_json
        else None
    )

    gate = evaluate_stage0_kill_gate(arms_out, caps=caps_sorted, thresholds=thresholds)
    return {
        "n_eval": len(eval_examples),
        "caps_evaluated": list(caps_sorted),
        "n_candidates": int(n_candidates),
        "raw_span_tokens": int(raw_span_tokens),
        "raw_span_count": int(raw_span_count),
        "derangement_invariants": {
            "all_palette_identical": all(d.palette_identical for d in eval_examples),
            "all_zero_bindings_unchanged": all(d.n_bindings_unchanged == 0 for d in eval_examples),
            "mentioned_color_counts": dict(Counter(len(d.mentioned_colors) for d in eval_examples)),
        },
        "arms": arms_out,
        "exp089_sample_notes_audit": exp089_audit,
        "stage0_gate": gate,
    }


# ---------------------------------------------------------------------------
# 8. Conditional Stage 1: Sibling-Contrastive ExIt vs Total-NLL ExIt
# ---------------------------------------------------------------------------


def check_stage0_gate_json(
    stage0_gate_json: str | Path,
) -> tuple[bool, dict[str, Any], dict[str, Any] | None]:
    """Read Stage 0 gate JSON and return `(passed, stage0_gate_dict, raw_span_ref_or_none)`."""
    doc = json.loads(Path(stage0_gate_json).read_text(encoding="utf-8"))
    s0 = doc.get("stage0", {})
    gate = s0.get("stage0_gate", {})
    passed = bool(gate.get("passed", False))
    raw_ref = s0.get("arms", {}).get("best_of_8_raw_16tok_spans")
    return passed, gate, raw_ref


def _evaluate_writer_deranged(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    eval_examples: Sequence[DerangedNoteExample],
    *,
    precomputed_baselines: Mapping[str, Mapping[str, Mapping[str, ContinuationScore]]],
    max_note_tokens: int,
    greedy_eval: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-search single-sample writer evaluation across `orig`, `deranged`, and `swapped`."""
    dev = _model_device(writer_model, device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    triples: list[tuple[str, str, str]] = []
    eval_gen_tokens = 0
    prompt_lens: list[int] = []

    with _inference_eval_mode(writer_model, reader_model):
        for dex in eval_examples:
            p_o = tokenizer.encode(
                format_exp089_writer_prompt(dex.background, style=prompt_style, tokenizer=tokenizer),
                add_special_tokens=False,
            )
            p_d = tokenizer.encode(
                format_exp089_writer_prompt(
                    dex.deranged_background, style=prompt_style, tokenizer=tokenizer
                ),
                add_special_tokens=False,
            )
            p_c = tokenizer.encode(
                format_exp089_writer_prompt(
                    dex.counterfactual_background, style=prompt_style, tokenizer=tokenizer
                ),
                add_special_tokens=False,
            )
            prompt_lens.append(len(p_o))
            id_o, s_o, _ = generate_token_continuation(
                writer_model, tokenizer, p_o, max_note_tokens,
                temperature=temperature, top_p=top_p, greedy=greedy_eval, device=dev, generator=gen,
            )
            id_d, s_d, _ = generate_token_continuation(
                writer_model, tokenizer, p_d, max_note_tokens,
                temperature=temperature, top_p=top_p, greedy=greedy_eval, device=dev, generator=gen,
            )
            id_c, s_c, _ = generate_token_continuation(
                writer_model, tokenizer, p_c, max_note_tokens,
                temperature=temperature, top_p=top_p, greedy=greedy_eval, device=dev, generator=gen,
            )
            eval_gen_tokens += s_o + s_d + s_c
            triples.append(
                (
                    decode_note_ids(tokenizer, id_o),
                    decode_note_ids(tokenizer, id_d),
                    decode_note_ids(tokenizer, id_c),
                )
            )

    res = _evaluate_note_triples(
        reader_model,
        tokenizer,
        eval_examples,
        triples,
        precomputed_baselines=precomputed_baselines,
        device=dev,
        reader_batch_size=reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
    )
    mean_bg = res["note_diversity"]["mean_background_tokens"]
    mean_note = res["note_diversity"]["mean_note_tokens"]
    mean_prompt = float(np.mean(prompt_lens)) if prompt_lens else 0.0
    res["note_diversity"]["amortized_breakeven_uses"] = compute_amortized_breakeven_uses(
        mean_bg, mean_note, mean_prompt
    )
    res["eval_generated_tokens"] = int(eval_gen_tokens)
    return res


def _filter_winners_exp092(
    results: Sequence[ContrastiveBoNResult],
    examples_by_id: Mapping[str, DerangedNoteExample],
    tokenizer: Any,
    *,
    cfg: Stage1ExItConfig,
    require_positive_own_gain: bool = True,
) -> list[FilteredNoteItem]:
    """Filter BoN winners requiring `selection_score > margin` (and `own_gain > 0` for contrastive)."""
    items: list[FilteredNoteItem] = []
    for res in results:
        best = res.best_candidate
        if best.selection_score <= cfg.margin_threshold:
            continue
        if require_positive_own_gain and best.own_gain <= 0.0:
            continue
        note_ids = _append_eos_for_sft(
            list(best.note_token_ids),
            tokenizer,
            hit_eos=bool(best.hit_eos),
            max_note_tokens=cfg.max_note_tokens,
        )
        if not note_ids:
            continue
        dex = examples_by_id[res.example_id]
        p_ids = tokenizer.encode(
            format_exp089_writer_prompt(dex.background, style=cfg.prompt_style, tokenizer=tokenizer),
            add_special_tokens=False,
        )
        items.append(
            FilteredNoteItem(
                example_id=res.example_id,
                prompt_ids=tuple(p_ids),
                note_ids=tuple(note_ids),
                advantage=float(best.selection_score),
                weight=1.0,
                hit_eos=bool(best.hit_eos),
            )
        )
    return items


def _sample_random_control_pool(
    control_writer: nn.Module,
    tokenizer: Any,
    train_examples: Sequence[DerangedNoteExample],
    *,
    cfg: Stage1ExItConfig,
    device: torch.device,
    seed: int,
) -> tuple[list[FilteredNoteItem], int]:
    gen = torch.Generator(device=_model_device(control_writer, device))
    gen.manual_seed(seed)
    pool: list[FilteredNoteItem] = []
    gen_tokens = 0
    with _inference_eval_mode(control_writer):
        for dex in train_examples:
            p_ids = tokenizer.encode(
                format_exp089_writer_prompt(
                    dex.background, style=cfg.prompt_style, tokenizer=tokenizer
                ),
                add_special_tokens=False,
            )
            note_ids, steps_used, hit_eos = generate_token_continuation(
                control_writer,
                tokenizer,
                p_ids,
                cfg.max_note_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                greedy=False,
                device=device,
                generator=gen,
            )
            gen_tokens += steps_used
            sft_ids = _append_eos_for_sft(
                note_ids, tokenizer, hit_eos=hit_eos, max_note_tokens=cfg.max_note_tokens
            )
            if not sft_ids:
                sft_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
            pool.append(
                FilteredNoteItem(
                    example_id=dex.example_id,
                    prompt_ids=tuple(p_ids),
                    note_ids=tuple(sft_ids),
                    advantage=0.0,
                    weight=1.0,
                    hit_eos=hit_eos,
                )
            )
    return pool, gen_tokens


def run_stage1_single_cell(
    shared_model: nn.Module,
    active_reader: FrozenLoRABaseReader,
    reader_sha_before: str,
    tokenizer: Any,
    train_examples: Sequence[DerangedNoteExample],
    eval_examples: Sequence[DerangedNoteExample],
    *,
    train_baselines: Mapping[str, Mapping[str, Mapping[str, ContinuationScore]]],
    eval_baselines: Mapping[str, Mapping[str, Mapping[str, ContinuationScore]]],
    cfg: Stage1ExItConfig,
    device: torch.device,
    seed: int,
    bootstrap_resamples: int = 2000,
    force_min_selection_in_smoke: bool = False,
) -> dict[str, Any]:
    """Run one `(cap, seed)` cell comparing `total_nll_exit`, `sibling_contrastive_exit`, and `random_notes_control`."""
    pad_id = int(getattr(tokenizer, "pad_token_id", getattr(tokenizer, "eos_token_id", 0)) or 0)
    examples_by_id = {d.example_id: d for d in train_examples}
    train_local_map = {
        d.example_id: {bid: sc.total_logprob for bid, sc in train_baselines[d.example_id]["local_only"].items()}
        for d in train_examples
    }
    n_params = count_model_params(active_reader)

    torch.manual_seed(seed)
    reset_all_lora(shared_model)
    init_lora = get_lora_state_dict(shared_model)

    arm_loras: dict[str, dict[str, torch.Tensor]] = {
        "total_nll_exit": copy.deepcopy(init_lora),
        "sibling_contrastive_exit": copy.deepcopy(init_lora),
        "random_notes_control": copy.deepcopy(init_lora),
    }
    arm_budgets: dict[str, BudgetLedger] = {k: BudgetLedger() for k in arm_loras}
    arm_steps: dict[str, int] = {k: 0 for k in arm_loras}

    # Round 0 base writer evaluation (exact `B=0` LoRA identity).
    load_lora_state_dict(shared_model, init_lora)
    base_eval = _evaluate_writer_deranged(
        shared_model,
        active_reader,
        tokenizer,
        eval_examples,
        precomputed_baselines=eval_baselines,
        max_note_tokens=cfg.max_note_tokens,
        greedy_eval=cfg.greedy_eval,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        prompt_style=cfg.prompt_style,
        device=device,
        reader_batch_size=cfg.reader_batch_size,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed + 5000,
    )
    _clear_cuda_cache(device)

    rounds_history: list[dict[str, Any]] = []

    for round_idx in range(cfg.num_rounds):
        round_rec: dict[str, Any] = {"round_idx": round_idx, "arms": {}}
        sib_map = sample_mismatched_sibling_indices(
            len(train_examples), cfg.contrastive_k_siblings, seed=seed + 77000 + round_idx
        )

        # Run search + filtering for BOTH `total_nll_exit` and `sibling_contrastive_exit` first
        # so we can compute exact matched step counts across all three arms.
        selected_by_arm: dict[str, list[FilteredNoteItem]] = {}
        search_stats_by_arm: dict[str, dict[str, Any]] = {}

        for arm_name, rtype, seed_off in (
            ("total_nll_exit", RewardType.TOTAL_NLL, 10000),
            ("sibling_contrastive_exit", RewardType.SIBLING_CONTRASTIVE, 20000),
        ):
            load_lora_state_dict(shared_model, arm_loras[arm_name])
            results: list[ContrastiveBoNResult] = []
            for e_idx, dex in enumerate(train_examples):
                sibs = tuple(train_examples[j] for j in sib_map[e_idx]) if rtype is RewardType.SIBLING_CONTRASTIVE else ()
                res = run_bon_search_exp092(
                    shared_model,
                    active_reader,
                    tokenizer,
                    dex,
                    local_branch_scores=train_local_map[dex.example_id],
                    reward_type=rtype,
                    sibling_examples=sibs,
                    sibling_local_scores=train_local_map if sibs else None,
                    contrastive_beta=cfg.contrastive_beta,
                    n_candidates=cfg.n_candidates,
                    max_note_tokens=cfg.max_note_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    multi_branch_agg=cfg.multi_branch_agg,
                    prompt_style=cfg.prompt_style,
                    device=device,
                    reader_batch_size=cfg.reader_batch_size,
                    seed=seed + seed_off * (round_idx + 1) + e_idx,
                )
                results.append(res)
                arm_budgets[arm_name].add(res.budget)

            eff_cfg = (
                Stage1ExItConfig(**{**asdict(cfg), "margin_threshold": -1e9})
                if force_min_selection_in_smoke
                else cfg
            )
            sel = _filter_winners_exp092(
                results,
                examples_by_id,
                tokenizer,
                cfg=eff_cfg,
                require_positive_own_gain=(
                    (rtype is RewardType.SIBLING_CONTRASTIVE) and not force_min_selection_in_smoke
                ),
            )
            selected_by_arm[arm_name] = sel
            zvf = float(np.mean([r.score_std <= 1e-8 for r in results])) if results else 1.0
            search_stats_by_arm[arm_name] = {
                "n_train": len(train_examples),
                "n_selected": len(sel),
                "selected_fraction": float(len(sel) / max(1, len(train_examples))),
                "mean_best_selection_score": float(
                    np.mean([r.best_candidate.selection_score for r in results])
                ),
                "mean_best_own_gain": float(np.mean([r.best_candidate.own_gain for r in results])),
                "mean_best_sibling_gain": float(
                    np.mean([r.best_candidate.mean_sibling_gain for r in results])
                ),
                "zero_var_frac": zvf,
                "mean_candidate_unique_fraction": float(
                    np.mean([r.unique_note_fraction for r in results])
                ),
            }

        # Determine exact matched step count for this round.
        # If both ExIt arms have selected items, run `cfg.max_steps_per_round` (exact step parity);
        # otherwise match the minimum positive count cleanly.
        cand_steps = [
            (cfg.max_steps_per_round if len(selected_by_arm[k]) > 0 else 0)
            for k in ("total_nll_exit", "sibling_contrastive_exit")
        ]
        round_n_steps = min(cand_steps) if all(s > 0 for s in cand_steps) else max(cand_steps)

        # Sample random unfiltered control pool.
        load_lora_state_dict(shared_model, arm_loras["random_notes_control"])
        ctrl_pool, ctrl_gen_tok = _sample_random_control_pool(
            shared_model,
            tokenizer,
            train_examples,
            cfg=cfg,
            device=device,
            seed=seed + 30000 + round_idx,
        )
        arm_budgets["random_notes_control"].generated_tokens += ctrl_gen_tok
        selected_by_arm["random_notes_control"] = ctrl_pool

        # Run SFT updates for all 3 arms with `DE-030` clean eval()/zero_grad restoration.
        for arm_idx, arm_name in enumerate(
            ("total_nll_exit", "sibling_contrastive_exit", "random_notes_control")
        ):
            pool = selected_by_arm[arm_name]
            n_steps_arm = round_n_steps if len(pool) > 0 else 0
            load_lora_state_dict(shared_model, arm_loras[arm_name])
            opt = torch.optim.AdamW(
                [p for p in shared_model.parameters() if p.requires_grad],
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
            losses, tr_tok = _run_sft_steps(
                shared_model,
                opt,
                pool,
                n_steps=n_steps_arm,
                batch_size=cfg.batch_size,
                pad_id=pad_id,
                device=device,
                grad_clip=cfg.grad_clip,
                rng=random.Random(seed + 40000 + 100 * round_idx + arm_idx),
            )
            arm_budgets[arm_name].train_tokens += tr_tok
            arm_steps[arm_name] += len(losses)
            arm_loras[arm_name] = get_lora_state_dict(shared_model)
            del opt
            _clear_cuda_cache(device)

            round_rec["arms"][arm_name] = {
                "search_stats": search_stats_by_arm.get(arm_name),
                "optimizer_steps": len(losses),
                "mean_sft_loss": float(np.mean(losses)) if losses else None,
            }

        assert_model_frozen(active_reader, reader_sha_before)
        rounds_history.append(round_rec)

    # Final held-out zero-search evaluation of all 3 trained arms.
    final_evals: dict[str, dict[str, Any]] = {}
    for arm_name in ("total_nll_exit", "sibling_contrastive_exit", "random_notes_control"):
        load_lora_state_dict(shared_model, arm_loras[arm_name])
        final_evals[arm_name] = _evaluate_writer_deranged(
            shared_model,
            active_reader,
            tokenizer,
            eval_examples,
            precomputed_baselines=eval_baselines,
            max_note_tokens=cfg.max_note_tokens,
            greedy_eval=cfg.greedy_eval,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            prompt_style=cfg.prompt_style,
            device=device,
            reader_batch_size=cfg.reader_batch_size,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed + 5000,
        )
        _clear_cuda_cache(device)

    assert_model_frozen(active_reader, reader_sha_before)
    reader_sha_after = state_dict_sha256(active_reader)

    steps_matched = bool(
        arm_steps["total_nll_exit"] == arm_steps["sibling_contrastive_exit"] == arm_steps["random_notes_control"]
    )

    # Paired bootstrap CIs for contrastive vs base and contrastive vs total_nll on vs_deranged.
    c_der = np.asarray(
        final_evals["sibling_contrastive_exit"]["summary"]["per_example_vs_deranged"], dtype=np.float64
    )
    b_der = np.asarray(base_eval["summary"]["per_example_vs_deranged"], dtype=np.float64)
    t_der = np.asarray(
        final_evals["total_nll_exit"]["summary"]["per_example_vs_deranged"], dtype=np.float64
    )

    return {
        "cap": int(cfg.max_note_tokens),
        "seed": int(seed),
        "reader_integrity": {
            "reader_sha_before": reader_sha_before,
            "reader_sha_after": reader_sha_after,
            "reader_frozen_verified": bool(reader_sha_before == reader_sha_after),
        },
        "step_parity": {
            "total_nll_optimizer_steps": int(arm_steps["total_nll_exit"]),
            "contrastive_optimizer_steps": int(arm_steps["sibling_contrastive_exit"]),
            "control_optimizer_steps": int(arm_steps["random_notes_control"]),
            "steps_matched": steps_matched,
        },
        "base_writer_eval": base_eval,
        "total_nll_exit_eval": final_evals["total_nll_exit"],
        "sibling_contrastive_exit_eval": final_evals["sibling_contrastive_exit"],
        "random_notes_control_eval": final_evals["random_notes_control"],
        "paired_comparisons": {
            "contrastive_minus_base_vs_deranged": paired_bootstrap_ci(
                (c_der - b_der).tolist(), n_resamples=bootstrap_resamples, seed=seed + 9101
            ),
            "contrastive_minus_total_nll_vs_deranged": paired_bootstrap_ci(
                (c_der - t_der).tolist(), n_resamples=bootstrap_resamples, seed=seed + 9102
            ),
            "total_nll_minus_base_vs_deranged": paired_bootstrap_ci(
                (t_der - b_der).tolist(), n_resamples=bootstrap_resamples, seed=seed + 9103
            ),
        },
        "rounds": rounds_history,
        "budgets": {k: v.to_dict(n_params) for k, v in arm_budgets.items()},
    }


def evaluate_stage1_final_gate(
    cells_by_cap: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    raw_span_baseline_summary: Mapping[str, Any],
    thresholds: Stage1FinalGateThresholds = Stage1FinalGateThresholds(),
) -> dict[str, Any]:
    """Evaluate Track 3 Final Kill Gate aggregated across seeds per cap."""
    raw_der = float(raw_span_baseline_summary["vs_deranged"]["mean_log_gain"])
    raw_loc = float(raw_span_baseline_summary["vs_local"]["mean_log_gain"])
    raw_per_ex_der = raw_span_baseline_summary.get("per_example_vs_deranged")

    per_cap_gate: dict[str, Any] = {}
    passing_caps: list[int] = []

    for cap, cells in sorted(cells_by_cap.items()):
        if not cells:
            continue
        # Average per-example arrays across seeds for exact paired bootstrap over the N_eval stories.
        c_der_mat = np.asarray(
            [c["sibling_contrastive_exit_eval"]["summary"]["per_example_vs_deranged"] for c in cells],
            dtype=np.float64,
        )
        b_der_mat = np.asarray(
            [c["base_writer_eval"]["summary"]["per_example_vs_deranged"] for c in cells],
            dtype=np.float64,
        )
        t_der_mat = np.asarray(
            [c["total_nll_exit_eval"]["summary"]["per_example_vs_deranged"] for c in cells],
            dtype=np.float64,
        )
        c_loc_mat = np.asarray(
            [c["sibling_contrastive_exit_eval"]["summary"]["per_example_vs_local"] for c in cells],
            dtype=np.float64,
        )

        c_der_mean_ex = c_der_mat.mean(axis=0)
        b_der_mean_ex = b_der_mat.mean(axis=0)
        t_der_mean_ex = t_der_mat.mean(axis=0)
        c_loc_mean = float(c_loc_mat.mean())
        c_der_mean = float(c_der_mean_ex.mean())
        b_der_mean = float(b_der_mean_ex.mean())
        t_der_mean = float(t_der_mean_ex.mean())

        ci_vs_base = paired_bootstrap_ci(
            (c_der_mean_ex - b_der_mean_ex).tolist(),
            n_resamples=thresholds.bootstrap_resamples,
            alpha=thresholds.bootstrap_alpha,
            seed=92500 + cap,
        )
        ci_vs_total = paired_bootstrap_ci(
            (c_der_mean_ex - t_der_mean_ex).tolist(),
            n_resamples=thresholds.bootstrap_resamples,
            alpha=thresholds.bootstrap_alpha,
            seed=92600 + cap,
        )
        ci_vs_raw = (
            paired_bootstrap_ci(
                (c_der_mean_ex - np.asarray(raw_per_ex_der, dtype=np.float64)).tolist(),
                n_resamples=thresholds.bootstrap_resamples,
                alpha=thresholds.bootstrap_alpha,
                seed=92700 + cap,
            )
            if raw_per_ex_der is not None and len(raw_per_ex_der) == len(c_der_mean_ex)
            else None
        )

        beats_base_margin = bool(
            ci_vs_base["mean"] >= thresholds.min_contrastive_over_base_deranged
            and ci_vs_base["ci_low"] > 0.0
        )
        beats_total_nll = bool(ci_vs_total["mean"] > thresholds.min_contrastive_over_total_deranged)
        beats_raw_spans = bool(c_der_mean > raw_der and c_loc_mean > raw_loc)
        all_frozen = all(bool(c["reader_integrity"]["reader_frozen_verified"]) for c in cells)
        all_steps = all(bool(c["step_parity"]["steps_matched"]) for c in cells)
        min_uniq = min(
            float(c["sibling_contrastive_exit_eval"]["note_diversity"]["unique_note_fraction"])
            for c in cells
        )
        diversity_ok = bool(min_uniq >= thresholds.min_unique_note_fraction)
        positive_local = bool(c_loc_mean > 0.0)

        cap_passed = bool(
            beats_base_margin
            and beats_total_nll
            and beats_raw_spans
            and all_frozen
            and all_steps
            and diversity_ok
            and positive_local
        )
        if cap_passed:
            passing_caps.append(int(cap))

        per_cap_gate[f"cap_{cap}"] = {
            "cap": int(cap),
            "n_seeds": len(cells),
            "passed": cap_passed,
            "mean_vs_deranged": {
                "base_writer": b_der_mean,
                "total_nll_exit": t_der_mean,
                "sibling_contrastive_exit": c_der_mean,
                "best_of_8_raw_16tok_spans": raw_der,
            },
            "mean_vs_local": {
                "sibling_contrastive_exit": c_loc_mean,
                "best_of_8_raw_16tok_spans": raw_loc,
            },
            "contrastive_minus_base_deranged_ci95": ci_vs_base,
            "contrastive_minus_total_nll_deranged_ci95": ci_vs_total,
            "contrastive_minus_raw_span_deranged_ci95": ci_vs_raw,
            "checks": {
                "beats_base_by_0_20_and_ci_gt_0": beats_base_margin,
                "beats_total_nll_on_vs_deranged": beats_total_nll,
                "beats_best_of_8_raw_16tok_spans": beats_raw_spans,
                "reader_frozen_verified": all_frozen,
                "steps_matched": all_steps,
                "diversity_ok": diversity_ok,
                "positive_local_gain": positive_local,
            },
        }

    overall_pass = len(passing_caps) > 0
    return {
        "passed": overall_pass,
        "verdict": (
            Stage1Verdict.CONTRASTIVE_PASSED_TRACK3_ALIVE.value
            if overall_pass
            else Stage1Verdict.TRACK3_CLOSED_KILL_GATE.value
        ),
        "passing_caps": passing_caps,
        "per_cap": per_cap_gate,
        "thresholds": asdict(thresholds),
    }


def run_stage1_contrastive_exit(
    base_model: nn.Module,
    tokenizer: Any,
    train_examples: Sequence[DerangedNoteExample],
    eval_examples: Sequence[DerangedNoteExample],
    *,
    caps: Sequence[int] = (16, 32),
    seeds: Sequence[int] = (8901, 8902),
    n_candidates: int = 8,
    num_rounds: int = 2,
    contrastive_beta: float = 1.0,
    contrastive_k_siblings: int = 3,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lr: float = 2e-5,
    batch_size: int = 4,
    max_steps_per_round: int = 20,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    raw_span_reference: Mapping[str, Any] | None = None,
    raw_span_tokens: int = 16,
    raw_span_count: int = 8,
    device: str | torch.device = "cpu",
    reader_batch_size: int = 32,
    bootstrap_resamples: int = 2000,
    mutate_in_place: bool = False,
    force_min_selection_in_smoke: bool = False,
) -> dict[str, Any]:
    """Run conditional Stage 1 matrix `{total_nll, sibling_contrastive, random_ctrl} x caps x seeds`."""
    dev = torch.device(device)
    shared_model = base_model.to(dev) if mutate_in_place else copy.deepcopy(base_model).to(dev)
    if has_lora_adapters(shared_model):
        reset_all_lora(shared_model)
    else:
        inject_writer_lora(shared_model, rank=lora_rank, alpha=lora_alpha)
    active_reader = FrozenLoRABaseReader(shared_model)
    reader_sha_before = freeze_model_strict(active_reader)

    train_baselines = precompute_local_and_full_baselines(
        active_reader, tokenizer, train_examples, device=dev, reader_batch_size=reader_batch_size
    )
    eval_baselines = precompute_local_and_full_baselines(
        active_reader, tokenizer, eval_examples, device=dev, reader_batch_size=reader_batch_size
    )

    # Ensure we have `best_of_8_raw_16tok_spans` on the exact same eval split for final kill gate.
    if (
        raw_span_reference is not None
        and "summary" in raw_span_reference
        and int(raw_span_reference.get("n_examples", -1)) == len(eval_examples)
    ):
        raw_span_summary = dict(raw_span_reference["summary"])
        raw_span_source = "stage0_gate_json"
    else:
        raw_triples: list[tuple[str, str, str]] = []
        with _inference_eval_mode(active_reader):
            for dex in eval_examples:
                loc_o = {b: s.total_logprob for b, s in eval_baselines[dex.example_id]["local_only"].items()}
                loc_d = {
                    b: s.total_logprob for b, s in eval_baselines[dex.example_id]["deranged_local_only"].items()
                }
                loc_c = {b: s.total_logprob for b, s in eval_baselines[dex.example_id]["cf_local_only"].items()}
                bo, _ = select_best_raw_span_for_story(
                    active_reader, tokenizer, dex.background, dex.branches, loc_o,
                    span_tokens=raw_span_tokens, n_spans=raw_span_count, device=dev, reader_batch_size=reader_batch_size,
                )
                bd, _ = select_best_raw_span_for_story(
                    active_reader, tokenizer, dex.deranged_background, dex.deranged_branches, loc_d,
                    span_tokens=raw_span_tokens, n_spans=raw_span_count, device=dev, reader_batch_size=reader_batch_size,
                )
                bc, _ = select_best_raw_span_for_story(
                    active_reader, tokenizer, dex.counterfactual_background, dex.counterfactual_branches, loc_c,
                    span_tokens=raw_span_tokens, n_spans=raw_span_count, device=dev, reader_batch_size=reader_batch_size,
                )
                raw_triples.append((bo.text, bd.text, bc.text))
        raw_span_eval = _evaluate_note_triples(
            active_reader,
            tokenizer,
            eval_examples,
            raw_triples,
            precomputed_baselines=eval_baselines,
            device=dev,
            reader_batch_size=reader_batch_size,
            bootstrap_resamples=bootstrap_resamples,
        )
        raw_span_summary = raw_span_eval["summary"]
        raw_span_source = "computed_in_stage1"

    cells_by_cap: dict[int, list[dict[str, Any]]] = {}
    all_cells: list[dict[str, Any]] = []
    for cap in sorted({int(c) for c in caps}):
        cap_cells: list[dict[str, Any]] = []
        for s in seeds:
            cfg = Stage1ExItConfig(
                max_note_tokens=cap,
                n_candidates=n_candidates,
                num_rounds=num_rounds,
                temperature=temperature,
                top_p=top_p,
                contrastive_beta=contrastive_beta,
                contrastive_k_siblings=contrastive_k_siblings,
                lr=lr,
                batch_size=batch_size,
                max_steps_per_round=max_steps_per_round,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                prompt_style=prompt_style,
                reader_batch_size=reader_batch_size,
            )
            cell = run_stage1_single_cell(
                shared_model,
                active_reader,
                reader_sha_before,
                tokenizer,
                train_examples,
                eval_examples,
                train_baselines=train_baselines,
                eval_baselines=eval_baselines,
                cfg=cfg,
                device=dev,
                seed=int(s),
                bootstrap_resamples=bootstrap_resamples,
                force_min_selection_in_smoke=force_min_selection_in_smoke,
            )
            cap_cells.append(cell)
            all_cells.append(cell)
        cells_by_cap[cap] = cap_cells

    assert_model_frozen(active_reader, reader_sha_before)
    reader_sha_after = state_dict_sha256(active_reader)

    final_gate = evaluate_stage1_final_gate(
        cells_by_cap,
        raw_span_baseline_summary=raw_span_summary,
        thresholds=Stage1FinalGateThresholds(bootstrap_resamples=bootstrap_resamples),
    )

    return {
        "held_by_stage0_gate": False,
        "caps": [int(c) for c in sorted({int(c) for c in caps})],
        "seeds": [int(s) for s in seeds],
        "contrastive_beta": float(contrastive_beta),
        "contrastive_k_siblings": int(contrastive_k_siblings),
        "raw_span_baseline_source": raw_span_source,
        "raw_span_baseline_summary": {
            "vs_local_mean_log_gain": float(raw_span_summary["vs_local"]["mean_log_gain"]),
            "vs_deranged_mean_log_gain": float(raw_span_summary["vs_deranged"]["mean_log_gain"]),
        },
        "reader_integrity": {
            "reader_sha_before": reader_sha_before,
            "reader_sha_after": reader_sha_after,
            "reader_frozen_verified": bool(reader_sha_before == reader_sha_after),
        },
        "cells": all_cells,
        "final_gate": final_gate,
    }


# ---------------------------------------------------------------------------
# 9. Schema Flattening, Finite Validation, Reports & CLI
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _flatten_stage0_arm_rows(stage0: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm_name, data in stage0["arms"].items():
        s = data["summary"]
        nd = data["note_diversity"]
        rows.append(
            {
                "arm": f"stage0:{arm_name}",
                "stage": "stage0",
                "mean_note_tokens": nd["mean_note_tokens"],
                "compression_ratio_tokens": nd["compression_ratio_tokens"],
                "vs_local_mean_log_gain": s["vs_local"]["mean_log_gain"],
                "background_recovery_ratio": s["background_recovery_ratio"],
                "vs_deranged_mean_log_gain": s["vs_deranged"]["mean_log_gain"],
                "vs_deranged_ci95_low": s["vs_deranged"]["bootstrap_ci_95"]["ci_low"],
                "vs_deranged_ci95_high": s["vs_deranged"]["bootstrap_ci_95"]["ci_high"],
                "deranged_delta_branch_0": s["deranged_delta_branch_0"],
                "deranged_delta_branch_1": s["deranged_delta_branch_1"],
                "vs_swapped_mean_log_gain": s["vs_swapped"]["mean_log_gain"],
                "swap_delta_edited_branch": s["swap_delta_edited_branch"],
                "unique_note_fraction": nd["unique_note_fraction"],
            }
        )
    return rows


def _flatten_stage1_arm_rows(stage1: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if stage1.get("held_by_stage0_gate", False):
        return rows
    for cell in stage1.get("cells", []):
        cap = cell["cap"]
        seed = cell["seed"]
        for label, key in (
            ("base_writer", "base_writer_eval"),
            ("total_nll_exit", "total_nll_exit_eval"),
            ("sibling_contrastive_exit", "sibling_contrastive_exit_eval"),
            ("random_notes_control", "random_notes_control_eval"),
        ):
            ev = cell[key]
            s = ev["summary"]
            nd = ev["note_diversity"]
            rows.append(
                {
                    "arm": f"stage1:cap{cap}:s{seed}:{label}",
                    "stage": "stage1",
                    "cap": cap,
                    "seed": seed,
                    "method": label,
                    "mean_note_tokens": nd["mean_note_tokens"],
                    "vs_local_mean_log_gain": s["vs_local"]["mean_log_gain"],
                    "background_recovery_ratio": s["background_recovery_ratio"],
                    "vs_deranged_mean_log_gain": s["vs_deranged"]["mean_log_gain"],
                    "vs_deranged_ci95_low": s["vs_deranged"]["bootstrap_ci_95"]["ci_low"],
                    "vs_deranged_ci95_high": s["vs_deranged"]["bootstrap_ci_95"]["ci_high"],
                    "swap_delta_edited_branch": s["swap_delta_edited_branch"],
                    "unique_note_fraction": nd["unique_note_fraction"],
                    "reader_frozen_verified": cell["reader_integrity"]["reader_frozen_verified"],
                    "steps_matched": cell["step_parity"]["steps_matched"],
                }
            )
    return rows


def render_stage0_report(payload: Mapping[str, Any]) -> str:
    s0 = payload["stage0"]
    g = s0["stage0_gate"]
    lines = [
        f"# EXP-092 Stage 0 Report — {g['verdict']}",
        "",
        f"- **Model:** `{payload['config']['model']}` (`mode={payload['config']['mode']}`, `N_eval={s0['n_eval']}`)",
        f"- **Stage 0 Gate Passed:** `{g['passed']}`",
        f"- **Derangement Invariants:** `palette_identical={s0['derangement_invariants']['all_palette_identical']}`, `zero_bindings_unchanged={s0['derangement_invariants']['all_zero_bindings_unchanged']}`",
        f"- **Elapsed:** `{payload['elapsed_seconds']:.2f}s` (`{payload['compute_hours']:.4f}` hrs)",
        "",
        "## Stage 0 Diagnostic Table (`state_tracking_buried_mid`)",
        "",
        "| Arm | Mean Tok | `vs_local` (nats) | Rec% | `vs_deranged` (nats, 95% CI) | `der_b0` / `der_b1` | `swap_ed` | Uniq |",
        "| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |",
    ]
    for arm_name, data in s0["arms"].items():
        s = data["summary"]
        nd = data["note_diversity"]
        ci = s["vs_deranged"]["bootstrap_ci_95"]
        lines.append(
            f"| `{arm_name}` | {nd['mean_note_tokens']:.1f} | {s['vs_local']['mean_log_gain']:+.3f} "
            f"| {100.0 * s['background_recovery_ratio']:.1f}% "
            f"| {s['vs_deranged']['mean_log_gain']:+.3f} [{ci['ci_low']:+.3f}, {ci['ci_high']:+.3f}] "
            f"| {s['deranged_delta_branch_0']:+.3f} / {s['deranged_delta_branch_1']:+.3f} "
            f"| {s['swap_delta_edited_branch']:+.3f} | {nd['unique_note_fraction']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Kill Gate Breakdown",
            "",
            f"- **Kill (i) Binding Headroom:** triggered=`{g['kill_i_insufficient_headroom']['triggered']}` "
            f"(deranged=`{g['kill_i_insufficient_headroom']['oracle_deranged_headroom']:+.4f}`, "
            f"local=`{g['kill_i_insufficient_headroom']['oracle_local_headroom']:+.4f}`)",
            f"- **Kill (ii) Raw-Span Match:** triggered=`{g['kill_ii_raw_spans_match_bon16']['triggered']}` "
            f"(BoN-Raw local=`{g['kill_ii_raw_spans_match_bon16']['bon_minus_raw_vs_local']:+.4f}`, "
            f"deranged=`{g['kill_ii_raw_spans_match_bon16']['bon_minus_raw_vs_deranged']:+.4f}`)",
            f"- **Kill (iii) Long-Cap BoN Gain:** triggered=`{g['kill_iii_long_bon_no_deranged_gain']['triggered']}` "
            f"(max gain=`{g['kill_iii_long_bon_no_deranged_gain']['max_long_cap_gain_vs_base_deranged']}`)",
        ]
    )
    if g["kill_reasons"]:
        lines.append("")
        lines.append("### Triggered Kill Reasons")
        for r in g["kill_reasons"]:
            lines.append(f"- {r}")
    return "\n".join(lines) + "\n"


def render_stage1_report(payload: Mapping[str, Any]) -> str:
    s1 = payload["stage1"]
    if s1.get("held_by_stage0_gate", False):
        return (
            f"# EXP-092 Stage 1 Report — {payload['decision']['verdict']}\n\n"
            f"Stage 1 was **blocked by Stage 0 kill gate**: {s1.get('hold_reason')}\n"
        )
    fg = s1["final_gate"]
    lines = [
        f"# EXP-092 Stage 1 Report — {fg['verdict']}",
        "",
        f"- **Model:** `{payload['config']['model']}` (`beta={s1['contrastive_beta']}`, `K={s1['contrastive_k_siblings']}`)",
        f"- **Track 3 Final Gate Passed:** `{fg['passed']}` (`passing_caps={fg['passing_caps']}`)",
        f"- **Reader Frozen Verified:** `{s1['reader_integrity']['reader_frozen_verified']}`",
        f"- **Elapsed:** `{payload['elapsed_seconds']:.2f}s` (`{payload['compute_hours']:.4f}` hrs)",
        "",
        "## Per-Cap Aggregated Gate Results",
        "",
        "| Cap | Seeds | `base` `vs_der` | `total_nll` `vs_der` | `contrastive` `vs_der` | `raw_8` `vs_der` | `cont - base` 95% CI | `cont - total` 95% CI | Pass? |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ]
    for cap_key, info in fg["per_cap"].items():
        md = info["mean_vs_deranged"]
        cb = info["contrastive_minus_base_deranged_ci95"]
        ct = info["contrastive_minus_total_nll_deranged_ci95"]
        lines.append(
            f"| {info['cap']} | {info['n_seeds']} | {md['base_writer']:+.3f} | {md['total_nll_exit']:+.3f} "
            f"| {md['sibling_contrastive_exit']:+.3f} | {md['best_of_8_raw_16tok_spans']:+.3f} "
            f"| {cb['mean']:+.3f} [{cb['ci_low']:+.3f}, {cb['ci_high']:+.3f}] "
            f"| {ct['mean']:+.3f} [{ct['ci_low']:+.3f}, {ct['ci_high']:+.3f}] | `{info['passed']}` |"
        )
    return "\n".join(lines) + "\n"


def _parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated integers, got {raw!r}")
    return vals


def _load_model_exp092(model_name: str, *, seed: int, device: torch.device) -> tuple[nn.Module, Any]:
    if model_name == "tiny-gpt2":
        return build_smoke_tiny_gpt2(seed=seed, device=device)
    return load_model_and_tokenizer(model_name, seed=seed, device=device)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-092: Track 3 Last-Chance Gate (Stage 0 Derangement/Raw-Span Gate -> Conditional Stage 1 Sibling-Contrastive ExIt)"
    )
    ap.add_argument("--stage", type=RunStage, choices=list(RunStage), default=RunStage.STAGE0_GATE)
    ap.add_argument("--mode", type=RunMode, choices=list(RunMode), default=RunMode.SYNTHETIC_SMOKE)
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument(
        "--stage0-gate-json",
        type=str,
        default="",
        help="Path to Stage 0 gate JSON; strictly required for Stage 1 in --mode real unless --stage both",
    )
    ap.add_argument(
        "--exp089-stage2-json",
        type=str,
        default=str(PILOT_DIR / "results" / "exp089_stage2_qwen7b_exit.json"),
        help="Optional path to EXP-089 Stage 2 JSON for rescoring saved sample_notes",
    )
    ap.add_argument("--caps", type=str, default="16,32,64", help="Stage 0 cap sweep")
    ap.add_argument("--stage1-caps", type=str, default="16,32", help="Stage 1 token caps")
    ap.add_argument("--stage1-seeds", type=str, default="8901,8902", help="Stage 1 training seeds")
    ap.add_argument("--data-seed", type=int, default=8901)
    ap.add_argument("--seed", type=int, default=8901)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-candidates", type=int, default=8)
    ap.add_argument("--raw-span-tokens", type=int, default=16)
    ap.add_argument("--raw-span-count", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--contrastive-beta", type=float, default=1.0)
    ap.add_argument("--contrastive-k-siblings", type=int, default=3)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-steps-per-round", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reader-batch-size", type=int, default=32)
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    ap.add_argument(
        "--writer-prompt-style",
        type=WriterPromptStyle,
        choices=list(WriterPromptStyle),
        default=WriterPromptStyle.CONCISE,
    )
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-json", type=str, default="", help="Convenience single-stage output JSON path")
    ap.add_argument("--stage0-output-json", type=str, default="")
    ap.add_argument("--stage1-output-json", type=str, default="")
    ap.add_argument("--exp-id", type=str, default="EXP-092")
    return ap.parse_args(argv)


def _write_json_and_report(json_path: Path, payload: dict[str, Any], report_md: str) -> None:
    _assert_all_finite(payload)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    rep_path = json_path.with_name(json_path.stem + "_report.md")
    rep_path.write_text(report_md, encoding="utf-8")


def run_cli(
    args: argparse.Namespace,
    *,
    model_loader: Any = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    is_smoke = args.mode is RunMode.SYNTHETIC_SMOKE
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_name = "tiny-gpt2" if is_smoke else args.model
    n_train = min(args.n_train, 4) if is_smoke else args.n_train
    n_eval = min(args.n_eval, 4) if is_smoke else args.n_eval
    caps = [4, 8, 12] if is_smoke else _parse_int_csv(args.caps)
    s1_caps = [4, 8] if is_smoke else _parse_int_csv(args.stage1_caps)
    s1_seeds = [args.seed] if is_smoke else _parse_int_csv(args.stage1_seeds)
    n_cands = min(args.n_candidates, 2) if is_smoke else args.n_candidates
    raw_span_tok = min(args.raw_span_tokens, 8) if is_smoke else args.raw_span_tokens
    raw_span_cnt = min(args.raw_span_count, 4) if is_smoke else args.raw_span_count
    rounds = min(args.rounds, 1) if is_smoke else args.rounds
    max_steps = min(args.max_steps_per_round, 2) if is_smoke else args.max_steps_per_round
    boot_n = min(args.bootstrap_resamples, 100) if is_smoke else args.bootstrap_resamples
    lora_rank = min(args.lora_rank, 4) if is_smoke else args.lora_rank

    train_examples, eval_examples, ds_meta = build_exp092_dataset(
        n_train=n_train, n_eval=n_eval, seed=args.data_seed
    )

    loader = model_loader or _load_model_exp092
    stage0_payload: dict[str, Any] | None = None
    stage1_payload: dict[str, Any] | None = None
    loaded_model: nn.Module | None = None
    loaded_tok: Any = None

    def _ensure_model() -> tuple[nn.Module, Any]:
        nonlocal loaded_model, loaded_tok
        if loaded_model is None:
            loaded_model, loaded_tok = loader(model_name, seed=args.seed, device=device)
        return loaded_model, loaded_tok

    # Resolve output paths cleanly
    s0_out = Path(args.stage0_output_json) if args.stage0_output_json else (
        Path(args.output_json)
        if (args.output_json and args.stage is RunStage.STAGE0_GATE)
        else (None if is_smoke else DEFAULT_STAGE0_JSON)
    )
    s1_out = Path(args.stage1_output_json) if args.stage1_output_json else (
        Path(args.output_json)
        if (args.output_json and args.stage is RunStage.STAGE1_CONTRASTIVE)
        else (None if is_smoke else DEFAULT_STAGE1_JSON)
    )

    # ---- STAGE 0 ----
    if args.stage in (RunStage.STAGE0_GATE, RunStage.BOTH):
        t_s0 = time.perf_counter()
        model, tok = _ensure_model()
        s0_res = run_stage0_derangement_gate(
            model,
            tok,
            eval_examples,
            caps=caps,
            n_candidates=n_cands,
            raw_span_tokens=raw_span_tok,
            raw_span_count=raw_span_cnt,
            temperature=args.temperature,
            top_p=args.top_p,
            prompt_style=args.writer_prompt_style,
            exp089_stage2_json=(None if is_smoke else args.exp089_stage2_json),
            device=device,
            reader_batch_size=args.reader_batch_size,
            bootstrap_resamples=boot_n,
            seed=args.seed,
        )
        el_s0 = time.perf_counter() - t_s0
        s0_verdict = str(s0_res["stage0_gate"]["verdict"])
        stage0_payload = {
            "schema_type": "exp092_stage0_derangement_gate",
            "exp_id": str(args.exp_id),
            "scope": f"exp092_stage0_{args.mode.value}",
            "verdict": s0_verdict,
            "hardware": device.type.upper(),
            "elapsed_seconds": round(el_s0, 4),
            "compute_hours": round(el_s0 / 3600.0, 6),
            "config": {
                "stage": RunStage.STAGE0_GATE.value,
                "mode": args.mode.value,
                "model": model_name,
                "regime": RegimeChoice.STATE_TRACKING_BURIED_MID.value,
                "data_seed": args.data_seed,
                "seed": args.seed,
                "n_eval": n_eval,
                "caps": caps,
                "n_candidates": n_cands,
                "raw_span_tokens": raw_span_tok,
                "raw_span_count": raw_span_cnt,
                "dataset_meta": ds_meta,
            },
            "arms": _flatten_stage0_arm_rows(s0_res),
            "decision": {
                "verdict": s0_verdict,
                "stage": RunStage.STAGE0_GATE.value,
                "stage0_gate_passed": bool(s0_res["stage0_gate"]["passed"]),
                "kill_reasons": list(s0_res["stage0_gate"]["kill_reasons"]),
            },
            "stage0": s0_res,
        }
        if s0_out is not None:
            _write_json_and_report(s0_out, stage0_payload, render_stage0_report(stage0_payload))

    # ---- STAGE 1 (STRICTLY GATED ON STAGE 0 PASSING!) ----
    if args.stage in (RunStage.STAGE1_CONTRASTIVE, RunStage.BOTH):
        t_s1 = time.perf_counter()
        gate_passed = False
        gate_info: dict[str, Any] = {}
        raw_ref: dict[str, Any] | None = None
        hold_reason: str | None = None

        if stage0_payload is not None:
            gate_info = stage0_payload["stage0"]["stage0_gate"]
            gate_passed = bool(gate_info["passed"])
            raw_ref = stage0_payload["stage0"]["arms"]["best_of_8_raw_16tok_spans"]
            if not gate_passed:
                hold_reason = (
                    f"Stage 0 kill gate failed (verdict={gate_info.get('verdict')}, "
                    f"reasons={gate_info.get('kill_reasons')}); Stage 1 blocked."
                )
        elif args.stage0_gate_json:
            gate_passed, gate_info, raw_ref = check_stage0_gate_json(args.stage0_gate_json)
            if not gate_passed:
                hold_reason = (
                    f"Stage 0 kill gate did not pass in {args.stage0_gate_json} "
                    f"(verdict={gate_info.get('verdict')}); Stage 1 blocked."
                )
        else:
            hold_reason = (
                "Stage 1 requires `--stage0-gate-json` (or `--stage both`) confirming Stage 0 PASS; "
                "refusing to launch Stage 1 without a verified passing Stage 0 gate."
            )

        if hold_reason is not None:
            el_s1 = time.perf_counter() - t_s1
            s1_res: dict[str, Any] = {
                "held_by_stage0_gate": True,
                "hold_reason": hold_reason,
                "stage0_gate_json": args.stage0_gate_json or None,
                "stage0_gate_summary": gate_info,
                "cells": [],
            }
            s1_verdict = Stage1Verdict.HELD_BY_STAGE0_GATE.value
        else:
            model, tok = _ensure_model()
            s1_res = run_stage1_contrastive_exit(
                model,
                tok,
                train_examples,
                eval_examples,
                caps=s1_caps,
                seeds=s1_seeds,
                n_candidates=n_cands,
                num_rounds=rounds,
                contrastive_beta=args.contrastive_beta,
                contrastive_k_siblings=args.contrastive_k_siblings,
                lora_rank=lora_rank,
                lora_alpha=args.lora_alpha,
                lr=args.lr,
                batch_size=args.batch_size,
                max_steps_per_round=max_steps,
                temperature=args.temperature,
                top_p=args.top_p,
                prompt_style=args.writer_prompt_style,
                raw_span_reference=raw_ref,
                raw_span_tokens=raw_span_tok,
                raw_span_count=raw_span_cnt,
                device=device,
                reader_batch_size=args.reader_batch_size,
                bootstrap_resamples=boot_n,
                mutate_in_place=True,
                force_min_selection_in_smoke=is_smoke,
            )
            s1_res["stage0_gate_json"] = args.stage0_gate_json or None
            el_s1 = time.perf_counter() - t_s1
            s1_verdict = str(s1_res["final_gate"]["verdict"])

        stage1_payload = {
            "schema_type": "exp092_stage1_contrastive_exit",
            "exp_id": str(args.exp_id),
            "scope": f"exp092_stage1_{args.mode.value}",
            "verdict": s1_verdict,
            "hardware": device.type.upper(),
            "elapsed_seconds": round(el_s1, 4),
            "compute_hours": round(el_s1 / 3600.0, 6),
            "config": {
                "stage": RunStage.STAGE1_CONTRASTIVE.value,
                "mode": args.mode.value,
                "model": model_name,
                "regime": RegimeChoice.STATE_TRACKING_BURIED_MID.value,
                "data_seed": args.data_seed,
                "stage1_caps": s1_caps,
                "stage1_seeds": s1_seeds,
                "n_train": n_train,
                "n_eval": n_eval,
                "n_candidates": n_cands,
                "rounds": rounds,
                "contrastive_beta": args.contrastive_beta,
                "contrastive_k_siblings": args.contrastive_k_siblings,
                "lora_rank": lora_rank,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "max_steps_per_round": max_steps,
                "dataset_meta": ds_meta,
            },
            "arms": _flatten_stage1_arm_rows(s1_res),
            "decision": {
                "verdict": s1_verdict,
                "stage": RunStage.STAGE1_CONTRASTIVE.value,
                "held_by_stage0_gate": bool(s1_res["held_by_stage0_gate"]),
                "track3_passed": (
                    False if s1_res["held_by_stage0_gate"] else bool(s1_res["final_gate"]["passed"])
                ),
            },
            "stage1": s1_res,
        }
        if s1_out is not None:
            _write_json_and_report(s1_out, stage1_payload, render_stage1_report(stage1_payload))

    if loaded_model is not None:
        del loaded_model
        gc.collect()
        _clear_cuda_cache(device)

    total_elapsed = time.perf_counter() - t0
    if args.stage is RunStage.STAGE0_GATE:
        assert stage0_payload is not None
        return stage0_payload
    if args.stage is RunStage.STAGE1_CONTRASTIVE:
        assert stage1_payload is not None
        return stage1_payload

    assert stage0_payload is not None and stage1_payload is not None
    combined = {
        "schema_type": "exp092_both_stages",
        "exp_id": str(args.exp_id),
        "scope": f"exp092_both_{args.mode.value}",
        "verdict": stage1_payload["verdict"],
        "hardware": device.type.upper(),
        "elapsed_seconds": round(total_elapsed, 4),
        "compute_hours": round(total_elapsed / 3600.0, 6),
        "config": {
            "stage": RunStage.BOTH.value,
            "mode": args.mode.value,
            "model": model_name,
        },
        "arms": stage0_payload["arms"] + stage1_payload["arms"],
        "decision": {
            "verdict": stage1_payload["verdict"],
            "stage0_gate_passed": stage0_payload["decision"]["stage0_gate_passed"],
            "stage1_held_by_stage0_gate": stage1_payload["decision"]["held_by_stage0_gate"],
            "track3_passed": stage1_payload["decision"]["track3_passed"],
        },
        "stage0": stage0_payload["stage0"],
        "stage1": stage1_payload["stage1"],
    }
    if args.output_json:
        out_p = Path(args.output_json)
        _assert_all_finite(combined)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return combined


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_cli(args)
    print(
        f"[EXP-092] {payload['decision']['verdict']} | arms={len(payload['arms'])} "
        f"| elapsed={payload['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
