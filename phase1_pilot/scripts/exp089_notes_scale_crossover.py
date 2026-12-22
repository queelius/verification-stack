#!/usr/bin/env python3
"""EXP-089: Scaling & Late-Update Crossover Test for Verifier-Free Background-Deletion
Discrete Notes (`Qwen2.5-7B-Instruct` vs. `1.5B` against BOTH `literal_head` and `literal_tail`).

Tests whether scaling frozen writer/reader capacity from `1.5B` to `7B` pushes
tight-compression (`|Z|/|B| <= 0.15`, `max_note_tokens=16`, `N=8` `BoN-Multi`)
discrete background-deleted notes (`[Z, L]`) cleanly above BOTH equal-length
`literal_head` AND equal-length `literal_tail` (plus train-selected `literal_best_static`)
across two regimes:
  - Regime A (`state_tracking_tight`): Exact EXP-081 tight-compression config
    (4-6 events, 2 objects, 4 containers, 3 distractors, mean |B| ~ 130 tok).
  - Regime B (`state_tracking_buried_mid`): Longer story (mean |B| >= 180 tok)
    with benign distractor padding at BOTH head and tail and 4-6 state-changing
    moves/swaps in the middle, so neither a 16-token head nor tail slice sees
    the final state.

Modes:
  - `--mode stage1`: Compare frozen writer/reader models under `BoN-Multi` (N=8)
    and single-sample zero-search baseline; evaluate exact Stage 1 crossover gate.
  - `--mode stage2`: Conditional 2-round shared-LoRA `BoN-Multi` ExIt with strictly
    frozen reader (`FrozenLoRABaseReader`), matched-step `random_notes` SFT control,
    symmetric single-sample counterfactual swap test, and `verbatim_copy_metrics`.
  - `--mode smoke`: Fast (<15s) CPU L1 verification on `tiny-gpt2` exercising
    both regimes, all verbatim controls, Stage 1 gate, and Stage 2 ExIt.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass, field
from enum import Enum
import gc
import json
import math
from pathlib import Path
import random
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
    StateTrackingConfig,
    format_reader_prompt,
    generate_state_tracking_dataset,
    make_literal_excerpt,
    score_continuation_nll,
    score_continuations_batch,
)
from scripts.exp079_search_exit_notes import (
    BudgetLedger,
    ByteLevelLocalTokenizer,
    FilterMode,
    FilteredNoteItem,
    FrozenLoRABaseReader,
    MultiBranchAgg,
    PlacementMode,
    PureTorchTinyGPT2,
    SearchMethod,
    SelectionObjective,
    _append_eos_for_sft,
    _clear_cuda_cache,
    _inference_eval_mode,
    _model_device,
    _run_sft_steps,
    assert_model_frozen,
    build_tiny_gpt2,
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
    lora_disabled,
    reset_all_lora,
    sft_writer_step,
    state_dict_sha256,
)
from scripts.paired_outcomes import exact_tail, mcnemar_exact_bits


# ---------------------------------------------------------------------------
# Typed Enums & Configuration Dataclasses
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    STAGE1 = "stage1"
    STAGE2 = "stage2"
    SMOKE = "smoke"


class RegimeChoice(str, Enum):
    STATE_TRACKING_TIGHT = "state_tracking_tight"
    STATE_TRACKING_BURIED_MID = "state_tracking_buried_mid"


class WriterPromptStyle(str, Enum):
    CONCISE = "concise"
    EXP079 = "exp079"
    CHAT = "chat"


class StaticSliceChoice(str, Enum):
    LITERAL_HEAD = "literal_head"
    LITERAL_TAIL = "literal_tail"


EXTENDED_ARM_NAMES: tuple[str, ...] = (
    "local_only",
    "full_context",
    "literal_head",
    "literal_tail",
    "literal_best_static",
    "note_matched",
    "note_swapped",
    "full_plus_note",
)


@dataclass(frozen=True)
class ExtendedNoteArmScores:
    """All required reader arms including BOTH `literal_head`, `literal_tail`, and `literal_best_static`."""

    local_only: ContinuationScore
    full_context: ContinuationScore
    literal_head: ContinuationScore
    literal_tail: ContinuationScore
    literal_best_static: ContinuationScore
    note_matched: ContinuationScore
    note_swapped: ContinuationScore
    full_plus_note: ContinuationScore


@dataclass(frozen=True)
class Stage1GateThresholds:
    """Frozen Stage 1 stop-loss thresholds required before unlocking Stage 2."""

    max_compression_ratio: float = 0.15
    min_bg_dependence: float = 0.20
    min_both_branch_margin: float = 0.05
    min_net_outcome_rate: float = 0.05
    alpha_mcnemar: float = 0.05


@dataclass(frozen=True)
class RegimeBundle:
    """Train/eval split and immutable metadata for one EXP-089 regime."""

    regime: RegimeChoice
    train_examples: tuple[NoteExample, ...]
    eval_examples: tuple[NoteExample, ...]
    config_meta: dict[str, Any]


@dataclass(frozen=True)
class BoNCandidate:
    note: str
    note_token_ids: tuple[int, ...]
    n_tokens: int
    branch_scores: dict[str, float]
    branch_gains_vs_local: dict[str, float]
    selection_score: float
    hit_eos: bool = False


@dataclass(frozen=True)
class BoNSearchResult:
    example_id: str
    best_candidate: BoNCandidate
    all_candidates: tuple[BoNCandidate, ...]
    best_advantage_vs_local: float
    budget: BudgetLedger
    unique_note_fraction: float
    score_std: float


@dataclass(frozen=True)
class Stage2ExItConfig:
    num_rounds: int = 2
    budget_tokens: int = 128
    max_note_tokens: int = 16
    temperature: float = 0.8
    top_p: float = 0.95
    filter_mode: FilterMode = FilterMode.POSITIVE_MARGIN
    margin_threshold: float = 0.0
    top_fraction: float = 0.5
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM
    lr: float = 2e-5
    weight_decay: float = 0.01
    batch_size: int = 4
    sft_epochs: int = 1
    max_steps_per_round: int = 20
    grad_clip: float = 1.0
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: float = 32.0
    share_frozen_reader_base: bool = True
    greedy_eval: bool = True
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE


# ---------------------------------------------------------------------------
# Regime A (`state_tracking_tight`) & Regime B (`state_tracking_buried_mid`)
# ---------------------------------------------------------------------------

# Strictly train/eval-disjoint benign narrative padding for Regime B.
# Verified by unit test to contain ZERO overlap with ANY train or eval object,
# color, container noun, or move/swap action verb in `phase1_pilot.search_notes`.
_BURIED_TRAIN_HEAD_DISTRACTORS: tuple[str, ...] = (
    "{actor} arrives at the quiet workshop early in the morning and hangs a coat by the doorway.",
    "Along the north corridor, a radiator ticks softly while footsteps echo past the stairwell.",
    "{actor} brews a pot of roasted coffee, pours a warm mug, and scans a calendar on the wall.",
    "Through the frosted skylight, pale clouds drift steadily above the brick courtyard roof.",
    "{actor} opens a spiral ledger, clicks a fountain pen twice, and jots down the morning date.",
    "Outside the loading dock, a delivery van idles briefly before turning onto the main avenue.",
)
_BURIED_TRAIN_TAIL_DISTRACTORS: tuple[str, ...] = (
    "Before leaving the studio, {actor} checks the brass thermostat mounted beside the doorway.",
    "A breeze rustles the folded blueprints stacked neatly across the corner drafting table.",
    "{actor} rinses the ceramic cup at the utility sink and dries both hands on a linen towel.",
    "Farther down the avenue, a commuter bus slows at the crosswalk and pulls away smoothly.",
    "{actor} switches off the overhead fluorescent tube, checks the latch, and steps outside.",
    "Quiet afternoon shadows lengthen across the concrete entryway as the hallway settles down.",
)

_BURIED_EVAL_HEAD_DISTRACTORS: tuple[str, ...] = (
    "{actor} enters the silent archive shortly after dusk and rests a satchel beside the railing.",
    "Beyond the stone terrace, faint harbor sirens hum while mist curls over the narrow canal.",
    "{actor} steeps a kettle of herbal tea, fills a clay cup, and glances at an antique barometer.",
    "Under the vaulted ceiling, a pendulum metronome clicks steadily above the carved bookcase.",
    "{actor} unfolds a printed timetable, sharpens a graphite pencil, and underlines a departure.",
    "Across the cobbled square, a streetcar glides past the archway and fades into the evening.",
)
_BURIED_EVAL_TAIL_DISTRACTORS: tuple[str, ...] = (
    "Prior to departing the library, {actor} inspects the iron bolt fastened along the balcony.",
    "Cool twilight air drifts across the open atlas resting atop the walnut reading lectern.",
    "{actor} sets the empty saucer near the kettle and straightens a wool scarf around the collar.",
    "Beneath the courtyard pergola, a stray sparrow hops along the ledge and flutters upward.",
    "{actor} dims the shaded desk sconce, fastens the timber shutter, and strolls down the lane.",
    "Soft lantern light flickers across the damp flagstones as the quiet neighborhood winds down.",
)


def make_literal_head(background: str, max_chars: int) -> str:
    """Return an equal-budget prefix slice of `background` (delegates to `make_literal_excerpt`)."""
    return make_literal_excerpt(background, max_chars)


def make_literal_tail(background: str, max_chars: int) -> str:
    """Return an equal-budget suffix slice of `background` truncated cleanly at a word boundary."""
    if max_chars <= 0:
        return ""
    text = background.strip()
    if len(text) <= max_chars:
        return text

    window = text[-max_chars:]
    max_trim = max(0, max_chars // 2)
    for sep in ("\n", " "):
        pos = window.find(sep)
        if 0 <= pos <= max_trim:
            candidate = window[pos + 1 :].lstrip()
            if candidate:
                return candidate
    return window.lstrip()


def build_regime_a_tight(
    n_train: int,
    n_eval: int,
    seed: int = 8901,
) -> RegimeBundle:
    """Build Regime A (`state_tracking_tight`): exact EXP-081 tight-compression config."""
    cfg = StateTrackingConfig(
        min_events=4,
        max_events=6,
        n_objects=2,
        n_containers=4,
        n_distractors=3,
    )
    train_raw, eval_raw = generate_state_tracking_dataset(
        n_train=n_train,
        n_eval=n_eval,
        seed=seed,
        config=cfg,
    )
    train = tuple(
        NoteExample(
            example_id=ex.example_id.replace("state_", "tight_", 1),
            domain=RegimeChoice.STATE_TRACKING_TIGHT.value,
            background=ex.background,
            counterfactual_background=ex.counterfactual_background,
            branches=ex.branches,
            metadata={**ex.metadata, "regime": RegimeChoice.STATE_TRACKING_TIGHT.value},
        )
        for ex in train_raw
    )
    ev = tuple(
        NoteExample(
            example_id=ex.example_id.replace("state_", "tight_", 1),
            domain=RegimeChoice.STATE_TRACKING_TIGHT.value,
            background=ex.background,
            counterfactual_background=ex.counterfactual_background,
            branches=ex.branches,
            metadata={**ex.metadata, "regime": RegimeChoice.STATE_TRACKING_TIGHT.value},
        )
        for ex in eval_raw
    )
    return RegimeBundle(
        regime=RegimeChoice.STATE_TRACKING_TIGHT,
        train_examples=train,
        eval_examples=ev,
        config_meta={
            "seed": seed,
            "min_events": cfg.min_events,
            "max_events": cfg.max_events,
            "n_objects": cfg.n_objects,
            "n_containers": cfg.n_containers,
            "n_distractors": cfg.n_distractors,
        },
    )


def build_regime_b_buried_mid(
    n_train: int,
    n_eval: int,
    seed: int = 8901,
    *,
    n_head_distractors: int = 3,
    n_tail_distractors: int = 3,
    n_mid_distractors: int = 2,
) -> RegimeBundle:
    """Build Regime B (`state_tracking_buried_mid`): defeats BOTH `literal_head` and `literal_tail`.

    Places benign narrative distractor sentences at BOTH the head and tail around a
    4-6-event two-object state-tracking core (so `mean |B| >= 180` Qwen2.5 tokens and
    neither a 16-token prefix nor a 16-token suffix contains any object/color state).
    Identical head/tail padding is applied to `background` and `counterfactual_background`
    so single-object counterfactual invariance (`branch_0` edited, `branch_1` invariant) holds.
    """
    if n_head_distractors < 1 or n_tail_distractors < 1:
        raise ValueError("n_head_distractors and n_tail_distractors must both be >= 1")
    cfg = StateTrackingConfig(
        min_events=4,
        max_events=6,
        n_objects=2,
        n_containers=4,
        n_distractors=n_mid_distractors,
    )
    train_raw, eval_raw = generate_state_tracking_dataset(
        n_train=n_train,
        n_eval=n_eval,
        seed=seed + 101,
        config=cfg,
    )

    def _wrap_split(
        raw_items: Sequence[NoteExample],
        head_pool: Sequence[str],
        tail_pool: Sequence[str],
        split_seed: int,
    ) -> tuple[NoteExample, ...]:
        rng = random.Random(split_seed)
        out: list[NoteExample] = []
        for ex in raw_items:
            actor = ex.metadata["actor"]
            if n_head_distractors <= len(head_pool):
                head_tmpls = rng.sample(list(head_pool), k=n_head_distractors)
            else:
                head_tmpls = rng.choices(list(head_pool), k=n_head_distractors)
            if n_tail_distractors <= len(tail_pool):
                tail_tmpls = rng.sample(list(tail_pool), k=n_tail_distractors)
            else:
                tail_tmpls = rng.choices(list(tail_pool), k=n_tail_distractors)

            head_text = " ".join(t.format(actor=actor) for t in head_tmpls)
            tail_text = " ".join(t.format(actor=actor) for t in tail_tmpls)
            bg = f"{head_text} {ex.background} {tail_text}"
            cf_bg = f"{head_text} {ex.counterfactual_background} {tail_text}"
            meta = {
                **ex.metadata,
                "regime": RegimeChoice.STATE_TRACKING_BURIED_MID.value,
                "n_head_distractors": str(n_head_distractors),
                "n_tail_distractors": str(n_tail_distractors),
                "n_mid_distractors": str(n_mid_distractors),
                "head_pad_chars": str(len(head_text)),
                "tail_pad_chars": str(len(tail_text)),
            }
            out.append(
                NoteExample(
                    example_id=ex.example_id.replace("state_", "buried_", 1),
                    domain=RegimeChoice.STATE_TRACKING_BURIED_MID.value,
                    background=bg,
                    counterfactual_background=cf_bg,
                    branches=ex.branches,
                    metadata=meta,
                )
            )
        return tuple(out)

    train = _wrap_split(
        train_raw,
        _BURIED_TRAIN_HEAD_DISTRACTORS,
        _BURIED_TRAIN_TAIL_DISTRACTORS,
        seed * 313 + 19,
    )
    ev = _wrap_split(
        eval_raw,
        _BURIED_EVAL_HEAD_DISTRACTORS,
        _BURIED_EVAL_TAIL_DISTRACTORS,
        seed * 313 + 73,
    )
    return RegimeBundle(
        regime=RegimeChoice.STATE_TRACKING_BURIED_MID,
        train_examples=train,
        eval_examples=ev,
        config_meta={
            "seed": seed,
            "base_seed": seed + 101,
            "min_events": cfg.min_events,
            "max_events": cfg.max_events,
            "n_objects": cfg.n_objects,
            "n_containers": cfg.n_containers,
            "n_mid_distractors": n_mid_distractors,
            "n_head_distractors": n_head_distractors,
            "n_tail_distractors": n_tail_distractors,
        },
    )


def load_regime_bundle(
    regime: RegimeChoice,
    *,
    n_train: int,
    n_eval: int,
    seed: int,
) -> RegimeBundle:
    if regime is RegimeChoice.STATE_TRACKING_TIGHT:
        return build_regime_a_tight(n_train=n_train, n_eval=n_eval, seed=seed)
    return build_regime_b_buried_mid(n_train=n_train, n_eval=n_eval, seed=seed)


# ---------------------------------------------------------------------------
# Writer Prompting (Identical Format Across 1.5B-Instruct, 7B-Instruct & Base)
# ---------------------------------------------------------------------------


def format_exp089_writer_prompt(
    background: str,
    *,
    style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    tokenizer: Any = None,
) -> str:
    """Format writer prompt seeing ONLY `background` (zero leakage of local_prefix or target).

    Default `CONCISE` uses identical format across `1.5B-Instruct`, `7B-Instruct`, and
    base anchors, with zero train/eval vocabulary overlap and explicit <=12-word budget
    so instruct models do not burn the 16-token note budget on conversational preamble.
    """
    if style is WriterPromptStyle.EXP079:
        return (
            f"Background:\n{background}\n\n"
            "Write a brief note recording the final state of every object:\nNote:"
        )
    concise_instruction = (
        "State ONLY each object's final container color in under 12 words "
        '(format: "item1: color1 container; item2: color2 container").'
    )
    if style is WriterPromptStyle.CHAT and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        if getattr(tokenizer, "chat_template", None):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You track object locations through moves and swaps. "
                        "Reply ONLY with each object's final container in under 12 words."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Background:\n{background}\n\n{concise_instruction}",
                },
            ]
            return str(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
    return f"Background:\n{background}\n\n{concise_instruction}\nNote:"


# ---------------------------------------------------------------------------
# Train-Only Selection of `literal_best_static` & 8-Arm Restart-Clean Eval
# ---------------------------------------------------------------------------


def select_best_static_slice_on_train(
    reader_model: nn.Module,
    tokenizer: Any,
    train_examples: Sequence[NoteExample],
    *,
    max_note_chars: int,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Select `literal_best_static` (`literal_head` vs `literal_tail`) strictly on TRAIN split.

    Never touches eval examples, preventing post-hoc oracle leakage.
    """
    if not train_examples:
        return {
            "selected_slice": StaticSliceChoice.LITERAL_HEAD.value,
            "train_mean_head_logprob": 0.0,
            "train_mean_tail_logprob": 0.0,
            "n_train_examples": 0,
            "max_note_chars": int(max_note_chars),
        }

    pairs: list[tuple[str, str]] = []
    for ex in train_examples:
        head = make_literal_head(ex.background, max_note_chars)
        tail = make_literal_tail(ex.background, max_note_chars)
        for br in ex.branches:
            pairs.append((format_reader_prompt(head, None, br.local_prefix), br.target))
            pairs.append((format_reader_prompt(tail, None, br.local_prefix), br.target))

    dev_s = str(device)
    with _inference_eval_mode(reader_model):
        scores = score_continuations_batch(
            reader_model, tokenizer, pairs, device=dev_s, batch_size=batch_size
        )

    head_lps = [scores[i].total_logprob for i in range(0, len(scores), 2)]
    tail_lps = [scores[i].total_logprob for i in range(1, len(scores), 2)]
    mean_head = float(np.mean(head_lps)) if head_lps else 0.0
    mean_tail = float(np.mean(tail_lps)) if tail_lps else 0.0
    chosen = (
        StaticSliceChoice.LITERAL_TAIL
        if mean_tail > mean_head + 1e-12
        else StaticSliceChoice.LITERAL_HEAD
    )
    return {
        "selected_slice": chosen.value,
        "train_mean_head_logprob": mean_head,
        "train_mean_tail_logprob": mean_tail,
        "n_train_examples": len(train_examples),
        "max_note_chars": int(max_note_chars),
    }


def evaluate_extended_note_arms(
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExample,
    note: str,
    swapped_note: str,
    *,
    best_static_slice: StaticSliceChoice = StaticSliceChoice.LITERAL_HEAD,
    device: str | torch.device = "cpu",
) -> dict[str, ExtendedNoteArmScores]:
    """Evaluate all 7 unique reader arms + `literal_best_static` on every branch (restart-clean `[Z, L]`)."""
    char_budget = len(note.strip())
    head_excerpt = make_literal_head(ex.background, max_chars=char_budget)
    tail_excerpt = make_literal_tail(ex.background, max_chars=char_budget)

    pairs: list[tuple[str, str]] = []
    for br in ex.branches:
        pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(None, ex.background, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(head_excerpt, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(tail_excerpt, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(note, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(swapped_note, None, br.local_prefix), br.target))
        pairs.append((format_reader_prompt(note, ex.background, br.local_prefix), br.target))

    scores = score_continuations_batch(
        model=reader_model,
        tokenizer=tokenizer,
        pairs=pairs,
        device=str(device),
        batch_size=14,
    )

    out: dict[str, ExtendedNoteArmScores] = {}
    for idx, br in enumerate(ex.branches):
        base = idx * 7
        lit_head = scores[base + 2]
        lit_tail = scores[base + 3]
        lit_best = lit_tail if best_static_slice is StaticSliceChoice.LITERAL_TAIL else lit_head
        out[br.branch_id] = ExtendedNoteArmScores(
            local_only=scores[base + 0],
            full_context=scores[base + 1],
            literal_head=lit_head,
            literal_tail=lit_tail,
            literal_best_static=lit_best,
            note_matched=scores[base + 4],
            note_swapped=scores[base + 5],
            full_plus_note=scores[base + 6],
        )
    return out


# ---------------------------------------------------------------------------
# Decision-Ready Aggregation & Exact McNemar Statistics
# ---------------------------------------------------------------------------


def _pairwise_stats(
    note_lps_per_ex: Sequence[Sequence[float]],
    ref_lps_per_ex: Sequence[Sequence[float]],
    note_first_per_ex: Sequence[Sequence[float]],
    ref_first_per_ex: Sequence[Sequence[float]],
    tie_tol: float,
) -> dict[str, Any]:
    """Compute branch-level, example-level, and simultaneous both-branch stats vs a reference arm."""
    n_ex = len(note_lps_per_ex)
    if n_ex == 0:
        return {
            "mean_log_gain": 0.0,
            "mean_first_token_gain": 0.0,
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
            "example_net_outcome_rate": 0.0,
            "mcnemar_example_p": 1.0,
            "both_branches_improve_count": 0,
            "both_branches_improve_rate": 0.0,
            "both_branches_lose_count": 0,
            "both_branches_lose_rate": 0.0,
            "both_branch_margin": 0.0,
            "mcnemar_both_branch_p": 1.0,
        }

    branch_deltas: list[float] = []
    first_deltas: list[float] = []
    rescues = 0
    damage = 0
    ties = 0
    ex_rescues = 0
    ex_damage = 0
    ex_ties = 0
    both_win = 0
    both_lose = 0

    for n_b, r_b, nf_b, rf_b in zip(
        note_lps_per_ex, ref_lps_per_ex, note_first_per_ex, ref_first_per_ex, strict=True
    ):
        ex_ds = [nv - rv for nv, rv in zip(n_b, r_b, strict=True)]
        ex_fds = [nv - rv for nv, rv in zip(nf_b, rf_b, strict=True)]
        branch_deltas.extend(ex_ds)
        first_deltas.extend(ex_fds)
        for d in ex_ds:
            if d > tie_tol:
                rescues += 1
            elif d < -tie_tol:
                damage += 1
            else:
                ties += 1
        if all(d > tie_tol for d in ex_ds):
            both_win += 1
        elif all(d < -tie_tol for d in ex_ds):
            both_lose += 1

        s = sum(ex_ds)
        if s > tie_tol:
            ex_rescues += 1
        elif s < -tie_tol:
            ex_damage += 1
        else:
            ex_ties += 1

    n_br = max(1, len(branch_deltas))
    return {
        "mean_log_gain": float(np.mean(branch_deltas)),
        "mean_first_token_gain": float(np.mean(first_deltas)),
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
        "example_net_outcome_rate": float((ex_rescues - ex_damage) / n_ex),
        "mcnemar_example_p": float(exact_tail(ex_rescues, ex_damage)),
        "both_branches_improve_count": int(both_win),
        "both_branches_improve_rate": float(both_win / n_ex),
        "both_branches_lose_count": int(both_lose),
        "both_branches_lose_rate": float(both_lose / n_ex),
        "both_branch_margin": float((both_win - both_lose) / n_ex),
        "mcnemar_both_branch_p": float(exact_tail(both_win, both_lose)),
    }


def summarize_extended_records(
    records: Sequence[Mapping[str, Any]],
    *,
    best_static_slice: StaticSliceChoice = StaticSliceChoice.LITERAL_HEAD,
    tie_tol: float = 1e-6,
) -> dict[str, Any]:
    """Aggregate 8-arm multi-branch evaluation records with exact McNemar & swap specificity."""
    if tie_tol < 0.0:
        raise ValueError(f"tie_tol must be >= 0, got {tie_tol}")

    n_ex = len(records)
    if n_ex == 0:
        empty_pw = _pairwise_stats([], [], [], [], tie_tol)
        return {
            "n_examples": 0,
            "n_branches_total": 0,
            "best_static_slice": best_static_slice.value,
            "mean_total_logprob": {arm: 0.0 for arm in EXTENDED_ARM_NAMES},
            "mean_first_token_logprob": {arm: 0.0 for arm in EXTENDED_ARM_NAMES},
            "mean_log_gain_full_vs_local": 0.0,
            "mean_log_gain_full_plus_note_vs_full": 0.0,
            "background_recovery_ratio": 0.0,
            "literal_head_recovery_ratio": 0.0,
            "literal_tail_recovery_ratio": 0.0,
            "vs_local": empty_pw,
            "vs_literal_head": empty_pw,
            "vs_literal_tail": empty_pw,
            "vs_literal_best_static": empty_pw,
            "vs_swapped": empty_pw,
            "both_branches_beat_both_verbatim_count": 0,
            "both_branches_beat_both_verbatim_rate": 0.0,
            "swap_delta_edited_branch": 0.0,
            "swap_delta_unedited_branch": 0.0,
            "targeted_swap_specificity": 0.0,
            "swap_specificity_ratio": 0.0,
            "bits": {
                "both_branches_beat_local": "",
                "both_branches_beat_literal_head": "",
                "both_branches_beat_literal_tail": "",
                "both_branches_beat_both_verbatim": "",
            },
        }

    arm_totals: dict[str, list[float]] = {arm: [] for arm in EXTENDED_ARM_NAMES}
    arm_firsts: dict[str, list[float]] = {arm: [] for arm in EXTENDED_ARM_NAMES}

    note_lps: list[list[float]] = []
    note_firsts: list[list[float]] = []
    ref_lps: dict[str, list[list[float]]] = {
        "local_only": [],
        "literal_head": [],
        "literal_tail": [],
        "literal_best_static": [],
        "note_swapped": [],
    }
    ref_firsts: dict[str, list[list[float]]] = {k: [] for k in ref_lps}

    full_vs_local: list[float] = []
    fpn_vs_full: list[float] = []
    head_vs_local: list[float] = []
    tail_vs_local: list[float] = []
    swap_edited: list[float] = []
    swap_unedited: list[float] = []

    bits_local: list[str] = []
    bits_head: list[str] = []
    bits_tail: list[str] = []
    bits_both_verb: list[str] = []
    both_beat_both_verb_count = 0
    n_branches_total = 0

    for rec in records:
        arms_map: Mapping[str, ExtendedNoteArmScores] = rec["arms"]
        meta = rec.get("metadata", {})
        branch_ids = list(arms_map.keys())
        n_branches_total += len(branch_ids)

        ex_note: list[float] = []
        ex_note_f: list[float] = []
        ex_refs: dict[str, list[float]] = {k: [] for k in ref_lps}
        ex_refs_f: dict[str, list[float]] = {k: [] for k in ref_lps}

        for bid in branch_ids:
            a = arms_map[bid]
            for arm_name in EXTENDED_ARM_NAMES:
                sc: ContinuationScore = getattr(a, arm_name)
                arm_totals[arm_name].append(sc.total_logprob)
                arm_firsts[arm_name].append(sc.first_token_logprob)

            ex_note.append(a.note_matched.total_logprob)
            ex_note_f.append(a.note_matched.first_token_logprob)
            for ref_name in ref_lps:
                rsc: ContinuationScore = getattr(a, ref_name)
                ex_refs[ref_name].append(rsc.total_logprob)
                ex_refs_f[ref_name].append(rsc.first_token_logprob)

            full_vs_local.append(a.full_context.total_logprob - a.local_only.total_logprob)
            fpn_vs_full.append(a.full_plus_note.total_logprob - a.full_context.total_logprob)
            head_vs_local.append(a.literal_head.total_logprob - a.local_only.total_logprob)
            tail_vs_local.append(a.literal_tail.total_logprob - a.local_only.total_logprob)

        note_lps.append(ex_note)
        note_firsts.append(ex_note_f)
        for ref_name in ref_lps:
            ref_lps[ref_name].append(ex_refs[ref_name])
            ref_firsts[ref_name].append(ex_refs_f[ref_name])

        ok_loc = all(nv - rv > tie_tol for nv, rv in zip(ex_note, ex_refs["local_only"]))
        ok_head = all(nv - rv > tie_tol for nv, rv in zip(ex_note, ex_refs["literal_head"]))
        ok_tail = all(nv - rv > tie_tol for nv, rv in zip(ex_note, ex_refs["literal_tail"]))
        ok_both_verb = ok_head and ok_tail
        bits_local.append("1" if ok_loc else "0")
        bits_head.append("1" if ok_head else "0")
        bits_tail.append("1" if ok_tail else "0")
        bits_both_verb.append("1" if ok_both_verb else "0")
        if ok_both_verb:
            both_beat_both_verb_count += 1

        edited_id = str(meta.get("edited_branch", "branch_0"))
        unedited_id = str(meta.get("unedited_branch", "branch_1"))
        if edited_id in arms_map:
            ed = arms_map[edited_id]
            swap_edited.append(ed.note_matched.total_logprob - ed.note_swapped.total_logprob)
        if unedited_id in arms_map and unedited_id != edited_id:
            un = arms_map[unedited_id]
            swap_unedited.append(un.note_matched.total_logprob - un.note_swapped.total_logprob)

    vs_local = _pairwise_stats(note_lps, ref_lps["local_only"], note_firsts, ref_firsts["local_only"], tie_tol)
    vs_head = _pairwise_stats(note_lps, ref_lps["literal_head"], note_firsts, ref_firsts["literal_head"], tie_tol)
    vs_tail = _pairwise_stats(note_lps, ref_lps["literal_tail"], note_firsts, ref_firsts["literal_tail"], tie_tol)
    vs_best = _pairwise_stats(
        note_lps,
        ref_lps["literal_best_static"],
        note_firsts,
        ref_firsts["literal_best_static"],
        tie_tol,
    )
    vs_swapped = _pairwise_stats(
        note_lps, ref_lps["note_swapped"], note_firsts, ref_firsts["note_swapped"], tie_tol
    )

    mean_full_vs_loc = float(np.mean(full_vs_local))
    denom = mean_full_vs_loc if abs(mean_full_vs_loc) > 1e-12 else 0.0
    bg_rec = float(vs_local["mean_log_gain"] / denom) if denom else 0.0
    head_rec = float(np.mean(head_vs_local) / denom) if denom else 0.0
    tail_rec = float(np.mean(tail_vs_local) / denom) if denom else 0.0

    sw_ed = float(np.mean(swap_edited)) if swap_edited else 0.0
    sw_un = float(np.mean(swap_unedited)) if swap_unedited else 0.0
    sw_ratio = float(abs(sw_ed) / max(abs(sw_un), 1e-9)) if swap_edited else 0.0

    return {
        "n_examples": int(n_ex),
        "n_branches_total": int(n_branches_total),
        "best_static_slice": best_static_slice.value,
        "mean_total_logprob": {arm: float(np.mean(arm_totals[arm])) for arm in EXTENDED_ARM_NAMES},
        "mean_first_token_logprob": {arm: float(np.mean(arm_firsts[arm])) for arm in EXTENDED_ARM_NAMES},
        "mean_log_gain_full_vs_local": mean_full_vs_loc,
        "mean_log_gain_full_plus_note_vs_full": float(np.mean(fpn_vs_full)),
        "background_recovery_ratio": bg_rec,
        "literal_head_recovery_ratio": head_rec,
        "literal_tail_recovery_ratio": tail_rec,
        "vs_local": vs_local,
        "vs_literal_head": vs_head,
        "vs_literal_tail": vs_tail,
        "vs_literal_best_static": vs_best,
        "vs_swapped": vs_swapped,
        "both_branches_beat_both_verbatim_count": int(both_beat_both_verb_count),
        "both_branches_beat_both_verbatim_rate": float(both_beat_both_verb_count / n_ex),
        "swap_delta_edited_branch": sw_ed,
        "swap_delta_unedited_branch": sw_un,
        "targeted_swap_specificity": float(sw_ed - sw_un),
        "swap_specificity_ratio": sw_ratio,
        "bits": {
            "both_branches_beat_local": "".join(bits_local),
            "both_branches_beat_literal_head": "".join(bits_head),
            "both_branches_beat_literal_tail": "".join(bits_tail),
            "both_branches_beat_both_verbatim": "".join(bits_both_verb),
        },
    }


def _aggregate_copy_metrics(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return compute_verbatim_copy_metrics((), ())
    return {
        "copy_ngram_precision": {
            str(n): float(np.mean([it["copy_ngram_precision"][str(n)] for it in items]))
            for n in (1, 2, 3, 4)
        },
        "copy_token_coverage": {
            str(n): float(np.mean([it["copy_token_coverage"][str(n)] for it in items]))
            for n in (2, 3, 4)
        },
        "longest_common_substring_frac": float(
            np.mean([it["longest_common_substring_frac"] for it in items])
        ),
    }


# ---------------------------------------------------------------------------
# BoN-Multi Search (`BACKGROUND_DELETED`) & Single-Sample Evaluation
# ---------------------------------------------------------------------------


def _compute_local_and_full_baselines(
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExample],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    """Precompute `local_only` and `full_context` branch logprobs once per example."""
    pairs: list[tuple[str, str]] = []
    index_map: list[tuple[str, str]] = []
    for ex in examples:
        for br in ex.branches:
            pairs.append((format_reader_prompt(None, None, br.local_prefix), br.target))
            pairs.append((format_reader_prompt(None, ex.background, br.local_prefix), br.target))
            index_map.append((ex.example_id, br.branch_id))

    with _inference_eval_mode(reader_model):
        scores = score_continuations_batch(
            reader_model, tokenizer, pairs, device=str(device), batch_size=batch_size
        )

    out: dict[str, tuple[dict[str, float], dict[str, float]]] = {
        ex.example_id: ({}, {}) for ex in examples
    }
    for i, (eid, bid) in enumerate(index_map):
        out[eid][0][bid] = float(scores[2 * i].total_logprob)
        out[eid][1][bid] = float(scores[2 * i + 1].total_logprob)
    return out


def run_bon_multi_search(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExample,
    *,
    local_branch_scores: dict[str, float],
    budget_tokens: int = 128,
    max_note_tokens: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> BoNSearchResult:
    """Flat `BoN-Multi` search strictly bounded by `budget_tokens` and `N * len(branches)` reader calls."""
    n_branches = len(ex.branches)
    if n_branches == 0:
        raise ValueError(f"Example {ex.example_id} has no branches")
    max_candidates = max(1, budget_tokens // max(1, max_note_tokens))
    max_reader_calls = max_candidates * n_branches

    prompt_str = format_exp089_writer_prompt(ex.background, style=prompt_style, tokenizer=tokenizer)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    w_dev = _model_device(writer_model, device)
    gen = torch.Generator(device=w_dev)
    gen.manual_seed(seed)

    budget = BudgetLedger()
    candidates: list[BoNCandidate] = []
    dev_s = str(device)

    with _inference_eval_mode(writer_model, reader_model):
        while (
            budget.generated_tokens < budget_tokens
            and budget.reader_scoring_calls + n_branches <= max_reader_calls
        ):
            step_cap = min(max_note_tokens, budget_tokens - budget.generated_tokens)
            if step_cap <= 0:
                break
            gen_ids, steps_used, hit_eos = generate_token_continuation(
                writer_model,
                tokenizer,
                prompt_ids,
                step_cap,
                temperature=temperature,
                top_p=top_p,
                greedy=False,
                device=device,
                generator=gen,
            )
            budget.writer_prompt_tokens += len(prompt_ids)
            budget.generated_tokens += steps_used
            note_text = decode_note_ids(tokenizer, gen_ids)

            # Restart-clean batched scoring of all branches for this candidate (`<1e-4` parity).
            pairs = [
                (format_reader_prompt(note_text, None, br.local_prefix), br.target)
                for br in ex.branches
            ]
            br_scores = score_continuations_batch(
                reader_model, tokenizer, pairs, device=dev_s, batch_size=max(2, n_branches)
            )
            budget.reader_scoring_calls += n_branches
            for p_str, tgt_str in pairs:
                budget.reader_input_tokens += len(
                    tokenizer.encode(p_str, add_special_tokens=False)
                ) + len(tokenizer.encode(tgt_str, add_special_tokens=False))

            b_scores: dict[str, float] = {}
            b_gains: dict[str, float] = {}
            for br, cs in zip(ex.branches, br_scores, strict=True):
                lp = float(cs.total_logprob)
                b_scores[br.branch_id] = lp
                b_gains[br.branch_id] = lp - local_branch_scores[br.branch_id]

            sel_score = (
                float(min(b_gains.values()))
                if multi_branch_agg is MultiBranchAgg.MIN
                else float(sum(b_gains.values()))
            )
            candidates.append(
                BoNCandidate(
                    note=note_text,
                    note_token_ids=tuple(int(t) for t in gen_ids),
                    n_tokens=len(gen_ids),
                    branch_scores=b_scores,
                    branch_gains_vs_local=b_gains,
                    selection_score=sel_score,
                    hit_eos=hit_eos,
                )
            )

    if not candidates:
        raise RuntimeError(f"BoN-Multi produced zero candidates for {ex.example_id}")
    assert budget.generated_tokens <= budget_tokens
    assert budget.reader_scoring_calls <= max_reader_calls

    best = max(candidates, key=lambda c: c.selection_score)
    unique_frac = float(len({c.note for c in candidates}) / len(candidates))
    arr = np.array([c.selection_score for c in candidates], dtype=np.float64)
    score_std = float(arr.std(ddof=0)) if arr.size > 1 else 0.0

    return BoNSearchResult(
        example_id=ex.example_id,
        best_candidate=best,
        all_candidates=tuple(candidates),
        best_advantage_vs_local=float(best.selection_score),
        budget=budget,
        unique_note_fraction=unique_frac,
        score_std=score_std,
    )


def evaluate_writer_extended(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExample],
    *,
    best_static_slice: StaticSliceChoice,
    max_note_tokens: int = 16,
    greedy_eval: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-search single-sample writer evaluation across all 8 reader arms with symmetric swap test."""
    dev = _model_device(writer_model, device)
    dev_s = str(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    records: list[dict[str, Any]] = []
    notes: list[str] = []
    note_lens: list[int] = []
    bg_lens: list[int] = []
    prompt_lens: list[int] = []
    copy_metrics: list[dict[str, Any]] = []
    eval_budget = BudgetLedger()

    with _inference_eval_mode(writer_model, reader_model):
        for ex in examples:
            p_match = format_exp089_writer_prompt(ex.background, style=prompt_style, tokenizer=tokenizer)
            p_cf = format_exp089_writer_prompt(
                ex.counterfactual_background, style=prompt_style, tokenizer=tokenizer
            )
            ids_match = tokenizer.encode(p_match, add_special_tokens=False)
            ids_cf = tokenizer.encode(p_cf, add_special_tokens=False)

            note_ids, steps_m, _ = generate_token_continuation(
                writer_model,
                tokenizer,
                ids_match,
                max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                greedy=greedy_eval,
                device=dev,
                generator=gen,
            )
            cf_ids, steps_cf, _ = generate_token_continuation(
                writer_model,
                tokenizer,
                ids_cf,
                max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                greedy=greedy_eval,
                device=dev,
                generator=gen,
            )
            note_text = decode_note_ids(tokenizer, note_ids)
            cf_text = decode_note_ids(tokenizer, cf_ids)

            eval_budget.eval_generated_tokens += steps_m + steps_cf
            eval_budget.eval_reader_scoring_calls += 7 * len(ex.branches)
            arms = evaluate_extended_note_arms(
                reader_model,
                tokenizer,
                ex,
                note_text,
                cf_text,
                best_static_slice=best_static_slice,
                device=dev_s,
            )
            records.append({"example_id": ex.example_id, "arms": arms, "metadata": dict(ex.metadata)})
            notes.append(note_text)
            note_lens.append(len(note_ids))
            bg_ids = tokenizer.encode(ex.background, add_special_tokens=False)
            bg_lens.append(len(bg_ids))
            prompt_lens.append(len(ids_match))
            copy_metrics.append(compute_verbatim_copy_metrics(note_ids, bg_ids))

    summary = summarize_extended_records(records, best_static_slice=best_static_slice)
    counts = Counter(notes)
    unique_frac = float(len(counts) / max(1, len(notes)))
    top_note_frac = float(counts.most_common(1)[0][1] / max(1, len(notes))) if counts else 0.0
    mean_note_tok = float(np.mean(note_lens)) if note_lens else 0.0
    mean_bg_tok = float(np.mean(bg_lens)) if bg_lens else 0.0
    mean_prompt_tok = float(np.mean(prompt_lens)) if prompt_lens else 0.0

    return {
        "n_examples": len(examples),
        "summary": summary,
        "note_diversity": {
            "unique_note_fraction": unique_frac,
            "top_note_fraction": top_note_frac,
            "mean_note_tokens": mean_note_tok,
            "mean_note_chars": float(np.mean([len(n) for n in notes])) if notes else 0.0,
            "mean_background_tokens": mean_bg_tok,
            "min_background_tokens": int(min(bg_lens)) if bg_lens else 0,
            "max_background_tokens": int(max(bg_lens)) if bg_lens else 0,
            "compression_ratio_tokens": compute_compression_ratio(mean_note_tok, mean_bg_tok),
            "amortized_breakeven_uses": compute_amortized_breakeven_uses(
                mean_bg_tok, mean_note_tok, mean_prompt_tok
            ),
        },
        "verbatim_copy_metrics": _aggregate_copy_metrics(copy_metrics),
        "sample_notes": notes[:5],
        "eval_budget": eval_budget.to_dict(count_model_params(reader_model)),
    }


# ---------------------------------------------------------------------------
# Stage 1: Multi-Model Scale Crossover & Exact Stop-Loss Gate
# ---------------------------------------------------------------------------


def evaluate_crossover_gate(
    bon_summary: Mapping[str, Any],
    *,
    compression_ratio_tokens: float | None,
    thresholds: Stage1GateThresholds = Stage1GateThresholds(),
) -> dict[str, Any]:
    """Evaluate exact preregistered Stage 1 crossover gate against BOTH `literal_head` and `literal_tail`."""
    bg_dep = float(bon_summary.get("mean_log_gain_full_vs_local", 0.0))
    bg_dep_ok = bool(bg_dep >= thresholds.min_bg_dependence)
    comp_ok = bool(
        compression_ratio_tokens is not None
        and compression_ratio_tokens <= thresholds.max_compression_ratio
    )

    vs_loc = bon_summary["vs_local"]
    vs_swap = bon_summary["vs_swapped"]
    vs_head = bon_summary["vs_literal_head"]
    vs_tail = bon_summary["vs_literal_tail"]

    def _beats_verbatim(pw: Mapping[str, Any]) -> dict[str, Any]:
        checks = {
            "mean_log_gain_positive": bool(float(pw["mean_log_gain"]) > 0.0),
            "both_branch_margin_ok": bool(
                float(pw["both_branch_margin"]) >= thresholds.min_both_branch_margin
            ),
            "net_rescues_positive": bool(int(pw["net_rescues"]) > 0),
            "net_outcome_rate_ok": bool(
                float(pw["net_outcome_rate"]) >= thresholds.min_net_outcome_rate
            ),
            "example_net_rescues_positive": bool(int(pw["example_net_rescues"]) > 0),
            "mcnemar_branch_sig": bool(float(pw["mcnemar_branch_p"]) < thresholds.alpha_mcnemar),
            "mcnemar_example_sig": bool(float(pw["mcnemar_example_p"]) < thresholds.alpha_mcnemar),
        }
        return {"passed": all(checks.values()), "checks": checks}

    head_gate = _beats_verbatim(vs_head)
    tail_gate = _beats_verbatim(vs_tail)
    loc_swap_ok = bool(
        float(vs_loc["mean_log_gain"]) > 0.0
        and int(vs_loc["net_rescues"]) > 0
        and int(vs_loc["example_net_rescues"]) > 0
        and float(vs_swap["mean_log_gain"]) > 0.0
    )

    passed = bool(comp_ok and bg_dep_ok and loc_swap_ok and head_gate["passed"] and tail_gate["passed"])
    return {
        "passed": passed,
        "compression_ok": comp_ok,
        "compression_ratio_tokens": compression_ratio_tokens,
        "background_dependence_ok": bg_dep_ok,
        "background_dependence": bg_dep,
        "beats_local_and_swapped": loc_swap_ok,
        "beats_literal_head": head_gate,
        "beats_literal_tail": tail_gate,
        "thresholds": asdict(thresholds),
    }


def run_stage1_single_model_on_regime(
    model: nn.Module,
    tokenizer: Any,
    bundle: RegimeBundle,
    *,
    budget_tokens: int = 128,
    max_note_tokens: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    include_single_sample: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 8901,
    thresholds: Stage1GateThresholds = Stage1GateThresholds(),
) -> dict[str, Any]:
    """Run frozen `BoN-Multi` (N=8) + optional single-sample baseline for one model on one regime."""
    dev = torch.device(device)
    dev_s = str(dev)
    n_params = count_model_params(model)

    # 1. Select `literal_best_static` strictly on TRAIN split (zero eval peeking).
    static_sel = select_best_static_slice_on_train(
        model,
        tokenizer,
        bundle.train_examples,
        max_note_chars=max_note_tokens * 4,
        device=dev,
    )
    best_static = StaticSliceChoice(static_sel["selected_slice"])

    # 2. Precompute `local_only` & `full_context` baselines once for eval split.
    eval_baselines = _compute_local_and_full_baselines(
        model, tokenizer, bundle.eval_examples, device=dev
    )

    # 3. Single-sample zero-search baseline (fast diagnostic alongside BoN-Multi).
    single_sample_eval = (
        evaluate_writer_extended(
            model,
            model,
            tokenizer,
            bundle.eval_examples,
            best_static_slice=best_static,
            max_note_tokens=max_note_tokens,
            greedy_eval=True,
            temperature=temperature,
            top_p=top_p,
            prompt_style=prompt_style,
            device=dev,
            seed=seed + 5000,
        )
        if include_single_sample
        else None
    )

    # 4. Pre-generate one greedy counterfactual note per eval example (matching EXP-079/081 Stage 1).
    cf_notes: dict[str, str] = {}
    cf_gen = torch.Generator(device=_model_device(model, dev))
    cf_gen.manual_seed(seed + 9991)
    bg_ids_by_id: dict[str, list[int]] = {}
    prompt_lens: list[int] = []

    with _inference_eval_mode(model):
        for ex in bundle.eval_examples:
            bg_ids_by_id[ex.example_id] = tokenizer.encode(ex.background, add_special_tokens=False)
            p_str = format_exp089_writer_prompt(ex.background, style=prompt_style, tokenizer=tokenizer)
            prompt_lens.append(len(tokenizer.encode(p_str, add_special_tokens=False)))
            cf_p = format_exp089_writer_prompt(
                ex.counterfactual_background, style=prompt_style, tokenizer=tokenizer
            )
            cf_p_ids = tokenizer.encode(cf_p, add_special_tokens=False)
            cf_toks, _, _ = generate_token_continuation(
                model,
                tokenizer,
                cf_p_ids,
                max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                greedy=True,
                device=dev,
                generator=cf_gen,
            )
            cf_notes[ex.example_id] = decode_note_ids(tokenizer, cf_toks)

    # 5. Run BoN-Multi across all eval examples and score all 8 arms cleanly.
    agg_budget = BudgetLedger()
    records: list[dict[str, Any]] = []
    adv_vals: list[float] = []
    score_stds: list[float] = []
    unique_fracs: list[float] = []
    best_note_lens: list[int] = []
    best_notes: list[str] = []
    copy_metrics: list[dict[str, Any]] = []

    with _inference_eval_mode(model):
        for e_idx, ex in enumerate(bundle.eval_examples):
            local_scores, _ = eval_baselines[ex.example_id]
            res = run_bon_multi_search(
                model,
                model,
                tokenizer,
                ex,
                local_branch_scores=local_scores,
                budget_tokens=budget_tokens,
                max_note_tokens=max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                prompt_style=prompt_style,
                device=dev,
                seed=seed + e_idx,
            )
            agg_budget.add(res.budget)
            adv_vals.append(res.best_advantage_vs_local)
            score_stds.append(res.score_std)
            unique_fracs.append(res.unique_note_fraction)
            best_note_lens.append(len(res.best_candidate.note_token_ids))
            best_notes.append(res.best_candidate.note)
            copy_metrics.append(
                compute_verbatim_copy_metrics(
                    res.best_candidate.note_token_ids, bg_ids_by_id[ex.example_id]
                )
            )
            arms = evaluate_extended_note_arms(
                model,
                tokenizer,
                ex,
                res.best_candidate.note,
                cf_notes[ex.example_id],
                best_static_slice=best_static,
                device=dev_s,
            )
            records.append({"example_id": ex.example_id, "arms": arms, "metadata": dict(ex.metadata)})

    bon_summary = summarize_extended_records(records, best_static_slice=best_static)
    bg_lens = [len(bg_ids_by_id[ex.example_id]) for ex in bundle.eval_examples]
    mean_bg_tok = float(np.mean(bg_lens)) if bg_lens else 0.0
    mean_note_tok = float(np.mean(best_note_lens)) if best_note_lens else 0.0
    mean_prompt_tok = float(np.mean(prompt_lens)) if prompt_lens else 0.0
    comp_ratio = compute_compression_ratio(mean_note_tok, mean_bg_tok)
    gate = evaluate_crossover_gate(
        bon_summary, compression_ratio_tokens=comp_ratio, thresholds=thresholds
    )

    counts = Counter(best_notes)
    return {
        "regime": bundle.regime.value,
        "n_train": len(bundle.train_examples),
        "n_eval": len(bundle.eval_examples),
        "n_params": n_params,
        "train_static_selection": static_sel,
        "single_sample_base": single_sample_eval,
        "bon_multi": {
            "budget_tokens_per_example": int(budget_tokens),
            "max_note_tokens": int(max_note_tokens),
            "mean_best_advantage_vs_local": float(np.mean(adv_vals)) if adv_vals else 0.0,
            "frac_positive_margin": float(np.mean([a > 0.0 for a in adv_vals])) if adv_vals else 0.0,
            "zero_var_frac": float(np.mean([s <= 1e-8 for s in score_stds])) if score_stds else 1.0,
            "mean_candidate_unique_fraction": float(np.mean(unique_fracs)) if unique_fracs else 0.0,
            "eval_unique_note_fraction": float(len(counts) / max(1, len(best_notes))),
            "mean_note_tokens": mean_note_tok,
            "mean_note_chars": float(np.mean([len(n) for n in best_notes])) if best_notes else 0.0,
            "mean_background_tokens": mean_bg_tok,
            "min_background_tokens": int(min(bg_lens)) if bg_lens else 0,
            "max_background_tokens": int(max(bg_lens)) if bg_lens else 0,
            "compression_ratio_tokens": comp_ratio,
            "planned_compression_ratio_cap": compute_compression_ratio(
                float(max_note_tokens), mean_bg_tok
            ),
            "amortized_breakeven_uses": compute_amortized_breakeven_uses(
                mean_bg_tok, mean_note_tok, mean_prompt_tok
            ),
            "verbatim_copy_metrics": _aggregate_copy_metrics(copy_metrics),
            "sample_notes": best_notes[:5],
            "budget": agg_budget.to_dict(n_params),
            "arm_summary": bon_summary,
        },
        "crossover_gate": gate,
    }


def build_smoke_tiny_gpt2(
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    prefer_hf_gpt2: bool = True,
) -> tuple[nn.Module, ByteLevelLocalTokenizer]:
    """Fast local tiny GPT-2 (`n_positions=256`, `n_embd=32`) for sub-15s CPU L1 smoke."""
    torch.manual_seed(seed)
    tok = ByteLevelLocalTokenizer()
    if prefer_hf_gpt2:
        try:
            from transformers import GPT2Config, GPT2LMHeadModel

            cfg = GPT2Config(
                vocab_size=tok.vocab_size,
                n_positions=256,
                n_ctx=256,
                n_embd=32,
                n_layer=2,
                n_head=4,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                attn_pdrop=0.0,
            )
            return GPT2LMHeadModel(cfg).to(device), tok
        except ImportError:
            pass
    model = PureTorchTinyGPT2(
        vocab_size=tok.vocab_size, n_embd=32, n_layer=2, n_head=4, n_positions=256
    )
    return model.to(device), tok


def _load_stage1_model(
    model_name: str,
    *,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, Any]:
    if model_name == "tiny-gpt2":
        return build_smoke_tiny_gpt2(seed=seed, device=device)
    if model_name == "tiny-gpt2-alt":
        return build_smoke_tiny_gpt2(seed=seed + 77, device=device)
    return load_model_and_tokenizer(model_name, seed=seed, device=device)


def run_stage1_scale_crossover(
    model_names: Sequence[str],
    bundles: Mapping[RegimeChoice, RegimeBundle],
    *,
    budget_tokens: int = 128,
    max_note_tokens: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    prompt_style: WriterPromptStyle = WriterPromptStyle.CONCISE,
    include_single_sample: bool = True,
    device: torch.device,
    seed: int = 8901,
    thresholds: Stage1GateThresholds = Stage1GateThresholds(),
    model_loader: Any = None,
) -> dict[str, Any]:
    """Run Stage 1 across all requested models sequentially (freeing VRAM between models)."""
    if not model_names:
        raise ValueError("model_names must be non-empty")

    loader = model_loader or _load_stage1_model
    per_model: dict[str, dict[str, Any]] = {}

    for m_name in model_names:
        model, tokenizer = loader(m_name, seed=seed, device=device)
        freeze_model_strict(model)
        regimes_out: dict[str, Any] = {}
        for regime, bundle in bundles.items():
            regimes_out[regime.value] = run_stage1_single_model_on_regime(
                model,
                tokenizer,
                bundle,
                budget_tokens=budget_tokens,
                max_note_tokens=max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                prompt_style=prompt_style,
                include_single_sample=include_single_sample,
                device=device,
                seed=seed,
                thresholds=thresholds,
            )
        per_model[m_name] = {
            "model": m_name,
            "n_params": count_model_params(model),
            "regimes": regimes_out,
        }
        del model
        gc.collect()
        _clear_cuda_cache(device)

    # Identify primary target model (largest parameter count; tie-break by last listed).
    target_idx = max(
        range(len(model_names)),
        key=lambda i: (per_model[model_names[i]]["n_params"], i),
    )
    target_model = model_names[target_idx]
    small_models = [m for m in model_names if m != target_model]

    # Paired cross-model comparisons (target_model vs each smaller model) per regime.
    cross_model: dict[str, dict[str, Any]] = {}
    for regime in bundles:
        r_key = regime.value
        tgt_bits = per_model[target_model]["regimes"][r_key]["bon_multi"]["arm_summary"]["bits"]
        tgt_sum = per_model[target_model]["regimes"][r_key]["bon_multi"]["arm_summary"]
        comps: dict[str, Any] = {}
        for sm in small_models:
            sm_bits = per_model[sm]["regimes"][r_key]["bon_multi"]["arm_summary"]["bits"]
            sm_sum = per_model[sm]["regimes"][r_key]["bon_multi"]["arm_summary"]
            mcn: dict[str, Any] = {}
            for bit_key in (
                "both_branches_beat_local",
                "both_branches_beat_literal_head",
                "both_branches_beat_literal_tail",
                "both_branches_beat_both_verbatim",
            ):
                if tgt_bits[bit_key] and len(tgt_bits[bit_key]) == len(sm_bits[bit_key]):
                    mcn[bit_key] = dict(mcnemar_exact_bits(tgt_bits[bit_key], sm_bits[bit_key]))
            comps[f"{target_model}__vs__{sm}"] = {
                "delta_mean_log_gain_vs_literal_head": float(
                    tgt_sum["vs_literal_head"]["mean_log_gain"]
                    - sm_sum["vs_literal_head"]["mean_log_gain"]
                ),
                "delta_mean_log_gain_vs_literal_tail": float(
                    tgt_sum["vs_literal_tail"]["mean_log_gain"]
                    - sm_sum["vs_literal_tail"]["mean_log_gain"]
                ),
                "delta_net_rescues_vs_literal_head": int(
                    tgt_sum["vs_literal_head"]["net_rescues"]
                    - sm_sum["vs_literal_head"]["net_rescues"]
                ),
                "delta_net_rescues_vs_literal_tail": int(
                    tgt_sum["vs_literal_tail"]["net_rescues"]
                    - sm_sum["vs_literal_tail"]["net_rescues"]
                ),
                "delta_both_branches_beat_both_verbatim_rate": float(
                    tgt_sum["both_branches_beat_both_verbatim_rate"]
                    - sm_sum["both_branches_beat_both_verbatim_rate"]
                ),
                "mcnemar": mcn,
            }
        cross_model[r_key] = comps

    # Stage 1 Stop-Loss Gate on target model.
    regime_gates = {
        r_key: per_model[target_model]["regimes"][r_key]["crossover_gate"]
        for r_key in per_model[target_model]["regimes"]
    }
    passed_regimes = [r for r, g in regime_gates.items() if g["passed"]]
    failed_regimes = [r for r, g in regime_gates.items() if not g["passed"]]
    stage1_passed = len(passed_regimes) > 0

    if len(passed_regimes) == len(regime_gates) and stage1_passed:
        hypothesis_verdict = "H1_AND_H2_STAGE1_CROSSOVER_PASSED"
    elif RegimeChoice.STATE_TRACKING_BURIED_MID.value in passed_regimes:
        hypothesis_verdict = "H2_BURIED_MID_ONLY_CROSSOVER_PASSED"
    elif RegimeChoice.STATE_TRACKING_TIGHT.value in passed_regimes:
        hypothesis_verdict = "H1_TIGHT_ONLY_CROSSOVER_PASSED"
    else:
        hypothesis_verdict = "H0_VERBATIM_STILL_WINS_AT_7B_HOLD_STAGE2"

    return {
        "models_evaluated": list(model_names),
        "target_large_model": target_model,
        "per_model": per_model,
        "cross_model_comparisons": cross_model,
        "stage1_gate": {
            "target_model": target_model,
            "passed": stage1_passed,
            "both_regimes_passed": bool(len(passed_regimes) == len(regime_gates) and stage1_passed),
            "passed_regimes": passed_regimes,
            "failed_regimes": failed_regimes,
            "recommended_stage2_regimes": passed_regimes,
            "per_regime": regime_gates,
            "hypothesis_verdict": hypothesis_verdict,
        },
    }


# ---------------------------------------------------------------------------
# Stage 2: Conditional 2-Round Shared-LoRA BoN-Multi ExIt (Frozen Reader)
# ---------------------------------------------------------------------------


def _filter_bon_winners(
    results: Sequence[BoNSearchResult],
    examples_by_id: Mapping[str, NoteExample],
    tokenizer: Any,
    *,
    cfg: Stage2ExItConfig,
) -> list[FilteredNoteItem]:
    positive: list[tuple[BoNSearchResult, list[int], list[int], bool]] = []
    for res in results:
        if res.best_advantage_vs_local <= cfg.margin_threshold:
            continue
        hit_eos = bool(res.best_candidate.hit_eos)
        note_ids = _append_eos_for_sft(
            list(res.best_candidate.note_token_ids),
            tokenizer,
            hit_eos=hit_eos,
            max_note_tokens=cfg.max_note_tokens,
        )
        if not note_ids:
            continue
        ex = examples_by_id[res.example_id]
        p_str = format_exp089_writer_prompt(
            ex.background, style=cfg.prompt_style, tokenizer=tokenizer
        )
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        positive.append((res, p_ids, note_ids, hit_eos))

    if not positive:
        return []

    if cfg.filter_mode is FilterMode.TOP_FRACTION:
        positive.sort(key=lambda it: it[0].best_advantage_vs_local, reverse=True)
        keep = max(1, int(math.ceil(len(positive) * max(0.05, min(1.0, cfg.top_fraction)))))
        positive = positive[:keep]
        return [
            FilteredNoteItem(r.example_id, tuple(p), tuple(n), float(r.best_advantage_vs_local), 1.0, he)
            for r, p, n, he in positive
        ]

    if cfg.filter_mode is FilterMode.ADVANTAGE_WEIGHTED:
        mean_adv = float(np.mean([r.best_advantage_vs_local for r, _, _, _ in positive]))
        denom = max(mean_adv, 1e-6)
        return [
            FilteredNoteItem(
                r.example_id,
                tuple(p),
                tuple(n),
                float(r.best_advantage_vs_local),
                float(r.best_advantage_vs_local / denom),
                he,
            )
            for r, p, n, he in positive
        ]

    return [
        FilteredNoteItem(r.example_id, tuple(p), tuple(n), float(r.best_advantage_vs_local), 1.0, he)
        for r, p, n, he in positive
    ]


def _sample_unfiltered_control_pool_exp089(
    control_writer: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExample],
    *,
    cfg: Stage2ExItConfig,
    device: torch.device,
    seed: int,
) -> tuple[list[FilteredNoteItem], int]:
    gen = torch.Generator(device=_model_device(control_writer, device))
    gen.manual_seed(seed)
    pool: list[FilteredNoteItem] = []
    gen_tokens = 0
    with _inference_eval_mode(control_writer):
        for ex in examples:
            p_str = format_exp089_writer_prompt(
                ex.background, style=cfg.prompt_style, tokenizer=tokenizer
            )
            p_ids = tokenizer.encode(p_str, add_special_tokens=False)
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
                eos_fb = int(getattr(tokenizer, "eos_token_id", 0) or 0)
                sft_ids = [eos_fb]
            pool.append(
                FilteredNoteItem(
                    example_id=ex.example_id,
                    prompt_ids=tuple(p_ids),
                    note_ids=tuple(sft_ids),
                    advantage=0.0,
                    weight=1.0,
                    hit_eos=hit_eos,
                )
            )
    return pool, gen_tokens


def run_stage2_exit_regime(
    base_model: nn.Module,
    tokenizer: Any,
    bundle: RegimeBundle,
    cfg: Stage2ExItConfig,
    *,
    device: str | torch.device = "cpu",
    seed: int = 8901,
    thresholds: Stage1GateThresholds = Stage1GateThresholds(),
    mutate_in_place: bool = False,
) -> dict[str, Any]:
    """Run 2-round shared-LoRA `BoN-Multi` ExIt + matched-step `random_notes` SFT control.

    Strictly freezes the reader via `FrozenLoRABaseReader` (`lora_disabled()`), cryptographically
    asserting `reader_sha_before == reader_sha_after` every round, and evaluates zero-search
    single-sample notes across all 8 arms with symmetric counterfactual swap testing.
    """
    dev = torch.device(device)
    pad_id = int(getattr(tokenizer, "pad_token_id", getattr(tokenizer, "eos_token_id", 0)) or 0)
    examples_by_id = {ex.example_id: ex for ex in bundle.train_examples}

    shared_lora = bool(cfg.use_lora and cfg.share_frozen_reader_base)
    if shared_lora:
        shared_model = base_model.to(dev) if mutate_in_place else copy.deepcopy(base_model).to(dev)
        torch.manual_seed(seed)
        if has_lora_adapters(shared_model):
            reset_all_lora(shared_model)
        else:
            inject_writer_lora(shared_model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        init_lora = get_lora_state_dict(shared_model)
        exit_lora = copy.deepcopy(init_lora)
        ctrl_lora = copy.deepcopy(init_lora)
        active_reader: nn.Module = FrozenLoRABaseReader(shared_model)
        reader_sha_before = freeze_model_strict(active_reader)
        exit_writer = shared_model
        control_writer = shared_model
        exit_opt: torch.optim.Optimizer | None = None
        ctrl_opt: torch.optim.Optimizer | None = None
    else:
        active_reader = copy.deepcopy(base_model).to(dev)
        reader_sha_before = freeze_model_strict(active_reader)
        exit_writer = copy.deepcopy(base_model).to(dev)
        control_writer = copy.deepcopy(base_model).to(dev)
        if cfg.use_lora:
            torch.manual_seed(seed)
            inject_writer_lora(exit_writer, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
            torch.manual_seed(seed)
            inject_writer_lora(control_writer, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        else:
            for m in (exit_writer, control_writer):
                for p in m.parameters():
                    p.requires_grad_(True)
        exit_opt = torch.optim.AdamW(
            [p for p in exit_writer.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        ctrl_opt = torch.optim.AdamW(
            [p for p in control_writer.parameters() if p.requires_grad],
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        exit_lora = {}
        ctrl_lora = {}

    n_params = count_model_params(active_reader)

    # Train-only static slice selection (`literal_head` vs `literal_tail`) on frozen reader.
    static_sel = select_best_static_slice_on_train(
        active_reader,
        tokenizer,
        bundle.train_examples,
        max_note_chars=cfg.max_note_tokens * 4,
        device=dev,
    )
    best_static = StaticSliceChoice(static_sel["selected_slice"])

    # Precompute fixed train baselines once on frozen reader.
    train_baselines = _compute_local_and_full_baselines(
        active_reader, tokenizer, bundle.train_examples, device=dev
    )

    # Round 0 zero-search evaluation of untrained base writer (`B=0` LoRA identity).
    if shared_lora:
        load_lora_state_dict(exit_writer, exit_lora)
    base_eval = evaluate_writer_extended(
        exit_writer,
        active_reader,
        tokenizer,
        bundle.eval_examples,
        best_static_slice=best_static,
        max_note_tokens=cfg.max_note_tokens,
        greedy_eval=cfg.greedy_eval,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        prompt_style=cfg.prompt_style,
        device=dev,
        seed=seed + 5000,
    )
    _clear_cuda_cache(dev)

    cumulative_exit_budget = BudgetLedger()
    cumulative_ctrl_budget = BudgetLedger()
    rounds_history: list[dict[str, Any]] = []
    total_exit_steps = 0
    total_ctrl_steps = 0

    for round_idx in range(cfg.num_rounds):
        round_exit_budget = BudgetLedger()
        round_ctrl_budget = BudgetLedger()

        # 1. BoN-Multi search on train split with current ExIt writer + frozen reader.
        if shared_lora:
            load_lora_state_dict(exit_writer, exit_lora)
        search_results: list[BoNSearchResult] = []
        for e_idx, ex in enumerate(bundle.train_examples):
            loc_scores, _ = train_baselines[ex.example_id]
            res = run_bon_multi_search(
                exit_writer,
                active_reader,
                tokenizer,
                ex,
                local_branch_scores=loc_scores,
                budget_tokens=cfg.budget_tokens,
                max_note_tokens=cfg.max_note_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                multi_branch_agg=cfg.multi_branch_agg,
                prompt_style=cfg.prompt_style,
                device=dev,
                seed=seed + 10000 * (round_idx + 1) + e_idx,
            )
            search_results.append(res)
            round_exit_budget.add(res.budget)

        # 2. Filter positive-margin winners.
        selected = _filter_bon_winners(search_results, examples_by_id, tokenizer, cfg=cfg)
        if selected:
            n_steps = min(
                cfg.max_steps_per_round,
                max(1, int(math.ceil(len(selected) * cfg.sft_epochs / max(1, cfg.batch_size)))),
            )
        else:
            n_steps = 0

        # 3. Update ExIt writer on filtered winners (`DE-030` safe: `_run_sft_steps` restores eval() & zero_grad).
        rng_exit = random.Random(seed + 20000 + round_idx)
        if shared_lora:
            load_lora_state_dict(exit_writer, exit_lora)
            exit_opt = torch.optim.AdamW(
                [p for p in exit_writer.parameters() if p.requires_grad],
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
        assert exit_opt is not None
        exit_losses, exit_train_tok = _run_sft_steps(
            exit_writer,
            exit_opt,
            selected,
            n_steps=n_steps,
            batch_size=cfg.batch_size,
            pad_id=pad_id,
            device=dev,
            grad_clip=cfg.grad_clip,
            rng=rng_exit,
        )
        round_exit_budget.train_tokens += exit_train_tok
        total_exit_steps += len(exit_losses)
        if shared_lora:
            exit_lora = get_lora_state_dict(exit_writer)
            exit_opt = None
        _clear_cuda_cache(dev)

        # 4. Update matched-step unfiltered `random_notes` SFT control.
        if shared_lora:
            load_lora_state_dict(control_writer, ctrl_lora)
        ctrl_pool, ctrl_gen_tok = _sample_unfiltered_control_pool_exp089(
            control_writer,
            tokenizer,
            bundle.train_examples,
            cfg=cfg,
            device=dev,
            seed=seed + 30000 + round_idx,
        )
        round_ctrl_budget.generated_tokens += ctrl_gen_tok
        rng_ctrl = random.Random(seed + 20000 + round_idx)
        if shared_lora:
            ctrl_opt = torch.optim.AdamW(
                [p for p in control_writer.parameters() if p.requires_grad],
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
        assert ctrl_opt is not None
        ctrl_losses, ctrl_train_tok = _run_sft_steps(
            control_writer,
            ctrl_opt,
            ctrl_pool,
            n_steps=len(exit_losses),
            batch_size=cfg.batch_size,
            pad_id=pad_id,
            device=dev,
            grad_clip=cfg.grad_clip,
            rng=rng_ctrl,
        )
        round_ctrl_budget.train_tokens += ctrl_train_tok
        total_ctrl_steps += len(ctrl_losses)
        if shared_lora:
            ctrl_lora = get_lora_state_dict(control_writer)
            ctrl_opt = None
        _clear_cuda_cache(dev)

        assert len(exit_losses) == len(ctrl_losses), "Matched-step invariant violated"
        assert_model_frozen(active_reader, reader_sha_before)

        # 5. Zero-search held-out evaluation (symmetric greedy swap test) for BOTH writers.
        if shared_lora:
            load_lora_state_dict(exit_writer, exit_lora)
        exit_eval = evaluate_writer_extended(
            exit_writer,
            active_reader,
            tokenizer,
            bundle.eval_examples,
            best_static_slice=best_static,
            max_note_tokens=cfg.max_note_tokens,
            greedy_eval=cfg.greedy_eval,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            prompt_style=cfg.prompt_style,
            device=dev,
            seed=seed + 5000,
        )
        _clear_cuda_cache(dev)

        if shared_lora:
            load_lora_state_dict(control_writer, ctrl_lora)
        ctrl_eval = evaluate_writer_extended(
            control_writer,
            active_reader,
            tokenizer,
            bundle.eval_examples,
            best_static_slice=best_static,
            max_note_tokens=cfg.max_note_tokens,
            greedy_eval=cfg.greedy_eval,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            prompt_style=cfg.prompt_style,
            device=dev,
            seed=seed + 5000,
        )
        _clear_cuda_cache(dev)

        cumulative_exit_budget.add(round_exit_budget)
        cumulative_ctrl_budget.add(round_ctrl_budget)

        zero_var_frac = (
            float(np.mean([r.score_std <= 1e-8 for r in search_results])) if search_results else 1.0
        )
        n_ev = len(bundle.eval_examples)
        rounds_history.append(
            {
                "round_idx": round_idx,
                "search_stats": {
                    "n_train": len(bundle.train_examples),
                    "n_selected": len(selected),
                    "selected_fraction": float(len(selected) / max(1, len(bundle.train_examples))),
                    "mean_best_advantage_vs_local": float(
                        np.mean([r.best_advantage_vs_local for r in search_results])
                    )
                    if search_results
                    else 0.0,
                    "zero_var_frac": zero_var_frac,
                    "mean_candidate_unique_fraction": float(
                        np.mean([r.unique_note_fraction for r in search_results])
                    )
                    if search_results
                    else 0.0,
                },
                "train_stats": {
                    "exit_optimizer_steps": len(exit_losses),
                    "control_optimizer_steps": len(ctrl_losses),
                    "skipped_update": len(exit_losses) == 0,
                    "exit_mean_sft_loss": float(np.mean(exit_losses)) if exit_losses else None,
                    "control_mean_sft_loss": float(np.mean(ctrl_losses)) if ctrl_losses else None,
                },
                "kill_flags": {
                    "zero_var_collapse": bool(zero_var_frac > 0.90),
                    "boilerplate_collapse": bool(
                        exit_eval["note_diversity"]["unique_note_fraction"] < 0.25 and n_ev >= 4
                    ),
                    "duplicate_note_collapse": bool(
                        exit_eval["note_diversity"]["top_note_fraction"] > 0.50 and n_ev >= 4
                    ),
                    "net_damage_vs_local": bool(
                        int(exit_eval["summary"]["vs_local"]["net_rescues"]) <= 0
                    ),
                },
                "exit_eval": exit_eval,
                "control_eval": ctrl_eval,
                "round_exit_budget": round_exit_budget.to_dict(n_params),
                "round_control_budget": round_ctrl_budget.to_dict(n_params),
            }
        )

    assert_model_frozen(active_reader, reader_sha_before)
    reader_sha_after = state_dict_sha256(active_reader)

    final_exit = rounds_history[-1]["exit_eval"] if rounds_history else base_eval
    final_ctrl = rounds_history[-1]["control_eval"] if rounds_history else base_eval

    # Paired McNemar comparisons of ExIt vs base and ExIt vs random_notes control.
    mcn: dict[str, Any] = {}
    eb = final_exit["summary"]["bits"]
    bb = base_eval["summary"]["bits"]
    cb = final_ctrl["summary"]["bits"]
    for bkey in (
        "both_branches_beat_local",
        "both_branches_beat_literal_head",
        "both_branches_beat_literal_tail",
        "both_branches_beat_both_verbatim",
    ):
        if eb[bkey] and len(eb[bkey]) == len(bb[bkey]):
            mcn[f"exit_vs_base__{bkey}"] = dict(mcnemar_exact_bits(eb[bkey], bb[bkey]))
            mcn[f"exit_vs_control__{bkey}"] = dict(mcnemar_exact_bits(eb[bkey], cb[bkey]))

    # Evaluate H3 zero-search crossover gate on final ExIt writer.
    exit_comp = final_exit["note_diversity"]["compression_ratio_tokens"]
    exit_verbatim_gate = evaluate_crossover_gate(
        final_exit["summary"], compression_ratio_tokens=exit_comp, thresholds=thresholds
    )
    sw_ed = float(final_exit["summary"]["swap_delta_edited_branch"])
    sw_un = float(final_exit["summary"]["swap_delta_unedited_branch"])
    swap_specificity_ok = bool(sw_ed > 0.0 and abs(sw_ed) > 2.0 * abs(sw_un))
    beats_base = bool(
        float(final_exit["summary"]["vs_local"]["mean_log_gain"])
        > float(base_eval["summary"]["vs_local"]["mean_log_gain"])
        and int(final_exit["summary"]["vs_local"]["net_rescues"])
        >= int(base_eval["summary"]["vs_local"]["net_rescues"])
    )
    beats_control = bool(
        float(final_exit["summary"]["vs_local"]["mean_log_gain"])
        > float(final_ctrl["summary"]["vs_local"]["mean_log_gain"])
        and int(final_exit["summary"]["vs_local"]["net_rescues"])
        >= int(final_ctrl["summary"]["vs_local"]["net_rescues"])
    )
    diversity_ok = bool(final_exit["note_diversity"]["unique_note_fraction"] >= 0.50)

    # Copy-shortcut diagnostic flag (matching EXP-080 §3.3).
    base_cov3 = float(base_eval["verbatim_copy_metrics"]["copy_token_coverage"]["3"])
    exit_cov3 = float(final_exit["verbatim_copy_metrics"]["copy_token_coverage"]["3"])
    delta_cov3 = exit_cov3 - base_cov3
    copy_shortcut_flagged = bool(delta_cov3 >= 0.15 or exit_cov3 >= 0.60)

    h3_passed = bool(
        exit_verbatim_gate["passed"]
        and swap_specificity_ok
        and beats_base
        and beats_control
        and diversity_ok
        and (reader_sha_before == reader_sha_after)
        and (total_exit_steps == total_ctrl_steps)
    )

    return {
        "regime": bundle.regime.value,
        "train_static_selection": static_sel,
        "use_lora": cfg.use_lora,
        "share_frozen_reader_base": shared_lora,
        "reader_integrity": {
            "reader_sha_before": reader_sha_before,
            "reader_sha_after": reader_sha_after,
            "reader_frozen_verified": bool(reader_sha_before == reader_sha_after),
        },
        "step_parity": {
            "total_exit_optimizer_steps": total_exit_steps,
            "total_control_optimizer_steps": total_ctrl_steps,
            "steps_matched": bool(total_exit_steps == total_ctrl_steps),
        },
        "base_writer_eval": base_eval,
        "final_exit_writer_eval": final_exit,
        "final_control_writer_eval": final_ctrl,
        "rounds": rounds_history,
        "comparisons": {
            "exit_minus_base_mean_log_gain_vs_local": float(
                final_exit["summary"]["vs_local"]["mean_log_gain"]
                - base_eval["summary"]["vs_local"]["mean_log_gain"]
            ),
            "exit_minus_control_mean_log_gain_vs_local": float(
                final_exit["summary"]["vs_local"]["mean_log_gain"]
                - final_ctrl["summary"]["vs_local"]["mean_log_gain"]
            ),
            "exit_minus_base_net_rescues_vs_literal_head": int(
                final_exit["summary"]["vs_literal_head"]["net_rescues"]
                - base_eval["summary"]["vs_literal_head"]["net_rescues"]
            ),
            "exit_minus_base_net_rescues_vs_literal_tail": int(
                final_exit["summary"]["vs_literal_tail"]["net_rescues"]
                - base_eval["summary"]["vs_literal_tail"]["net_rescues"]
            ),
            "exit_minus_control_net_rescues_vs_literal_head": int(
                final_exit["summary"]["vs_literal_head"]["net_rescues"]
                - final_ctrl["summary"]["vs_literal_head"]["net_rescues"]
            ),
            "exit_minus_control_net_rescues_vs_literal_tail": int(
                final_exit["summary"]["vs_literal_tail"]["net_rescues"]
                - final_ctrl["summary"]["vs_literal_tail"]["net_rescues"]
            ),
            "delta_copy_cov3_vs_base": delta_cov3,
            "copy_shortcut_flagged": copy_shortcut_flagged,
            "mcnemar": mcn,
        },
        "stage2_gate": {
            "h3_zero_search_beats_verbatim": h3_passed,
            "verbatim_crossover_gate": exit_verbatim_gate,
            "swap_specificity_ok": swap_specificity_ok,
            "beats_base": beats_base,
            "beats_control": beats_control,
            "diversity_ok": diversity_ok,
            "copy_shortcut_flagged": copy_shortcut_flagged,
        },
        "cumulative_exit_budget": cumulative_exit_budget.to_dict(n_params),
        "cumulative_control_budget": cumulative_ctrl_budget.to_dict(n_params),
    }


# ---------------------------------------------------------------------------
# Arm Flattening (`log_experiment.py` `diagnostic_summary` Contract) & CLI
# ---------------------------------------------------------------------------


def _build_arm_rows(payload_stage1: dict[str, Any] | None, payload_stage2: dict[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if payload_stage1:
        for m_name, m_data in payload_stage1["per_model"].items():
            for r_name, r_data in m_data["regimes"].items():
                bm = r_data["bon_multi"]
                s = bm["arm_summary"]
                rows.append(
                    {
                        "arm": f"stage1:{m_name}:{r_name}:bon_multi",
                        "stage": "stage1",
                        "model": m_name,
                        "regime": r_name,
                        "n_params": m_data["n_params"],
                        "compression_ratio_tokens": bm["compression_ratio_tokens"],
                        "mean_log_gain_vs_local": s["vs_local"]["mean_log_gain"],
                        "mean_log_gain_vs_literal_head": s["vs_literal_head"]["mean_log_gain"],
                        "mean_log_gain_vs_literal_tail": s["vs_literal_tail"]["mean_log_gain"],
                        "net_rescues_vs_literal_head": s["vs_literal_head"]["net_rescues"],
                        "net_rescues_vs_literal_tail": s["vs_literal_tail"]["net_rescues"],
                        "both_branch_margin_vs_head": s["vs_literal_head"]["both_branch_margin"],
                        "both_branch_margin_vs_tail": s["vs_literal_tail"]["both_branch_margin"],
                        "both_branches_beat_both_verbatim_rate": s["both_branches_beat_both_verbatim_rate"],
                        "crossover_gate_passed": r_data["crossover_gate"]["passed"],
                    }
                )
    if payload_stage2 and not payload_stage2.get("held_by_stage1_gate", False):
        m_name = payload_stage2["model"]
        for r_name, r_data in payload_stage2["regimes"].items():
            for label, ev_key in (
                ("base_writer", "base_writer_eval"),
                ("exit_writer", "final_exit_writer_eval"),
                ("random_notes_control", "final_control_writer_eval"),
            ):
                ev = r_data[ev_key]
                s = ev["summary"]
                rows.append(
                    {
                        "arm": f"stage2:{m_name}:{r_name}:{label}",
                        "stage": "stage2",
                        "model": m_name,
                        "regime": r_name,
                        "compression_ratio_tokens": ev["note_diversity"]["compression_ratio_tokens"],
                        "mean_log_gain_vs_local": s["vs_local"]["mean_log_gain"],
                        "mean_log_gain_vs_literal_head": s["vs_literal_head"]["mean_log_gain"],
                        "mean_log_gain_vs_literal_tail": s["vs_literal_tail"]["mean_log_gain"],
                        "net_rescues_vs_literal_head": s["vs_literal_head"]["net_rescues"],
                        "net_rescues_vs_literal_tail": s["vs_literal_tail"]["net_rescues"],
                        "both_branch_margin_vs_head": s["vs_literal_head"]["both_branch_margin"],
                        "both_branch_margin_vs_tail": s["vs_literal_tail"]["both_branch_margin"],
                        "targeted_swap_specificity": s["targeted_swap_specificity"],
                        "unique_note_fraction": ev["note_diversity"]["unique_note_fraction"],
                    }
                )
    return rows


def _parse_csv_regimes(raw: str) -> list[RegimeChoice]:
    out: list[RegimeChoice] = []
    for part in raw.split(","):
        tok = part.strip()
        if tok:
            out.append(RegimeChoice(tok))
    if not out:
        raise ValueError("At least one regime must be specified")
    return out


def _parse_csv_models(raw: str) -> list[str]:
    out = [p.strip() for p in raw.split(",") if p.strip()]
    if not out:
        raise ValueError("At least one model must be specified")
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-089: Scaling & Late-Update Crossover Test for Background-Deletion Discrete Notes"
    )
    ap.add_argument("--mode", type=RunMode, choices=list(RunMode), default=RunMode.SMOKE)
    ap.add_argument(
        "--regimes",
        type=str,
        default=f"{RegimeChoice.STATE_TRACKING_TIGHT.value},{RegimeChoice.STATE_TRACKING_BURIED_MID.value}",
        help="Comma-separated regimes: state_tracking_tight,state_tracking_buried_mid",
    )
    ap.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional convenience model alias (sets --stage2-model; supported cleanly in --mode smoke)",
    )
    ap.add_argument(
        "--stage1-models",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-7B-Instruct",
        help="Comma-separated HF model IDs for Stage 1 comparison",
    )
    ap.add_argument(
        "--include-base-anchor",
        action="store_true",
        help="Include Qwen/Qwen2.5-1.5B base anchor in Stage 1 alongside instruct models",
    )
    ap.add_argument(
        "--stage2-model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model ID for conditional Stage 2 shared-LoRA ExIt",
    )
    ap.add_argument(
        "--stage1-gate-json",
        type=str,
        default="",
        help="Optional path to Stage 1 JSON; enforces Stage 1 crossover stop-loss before Stage 2",
    )
    ap.add_argument(
        "--force-stage2",
        action="store_true",
        help="Override Stage 1 gate hold (logged in provenance; do not use for primary runs)",
    )
    ap.add_argument(
        "--writer-prompt-style",
        type=WriterPromptStyle,
        choices=list(WriterPromptStyle),
        default=WriterPromptStyle.CONCISE,
    )
    ap.add_argument("--skip-stage1-single-sample", action="store_true")
    ap.add_argument("--seed", type=int, default=8901)
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--budget-tokens", type=int, default=128)
    ap.add_argument("--max-note-tokens", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--max-steps-per-round", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument(
        "--filter-mode",
        type=FilterMode,
        choices=list(FilterMode),
        default=FilterMode.POSITIVE_MARGIN,
    )
    ap.add_argument("--margin-threshold", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-json", type=str, default="")
    ap.add_argument("--exp-id", type=str, default="EXP-089")
    return ap.parse_args(argv)


def run_cli(
    args: argparse.Namespace,
    *,
    model_loader: Any = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    regimes = _parse_csv_regimes(args.regimes)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    is_smoke = args.mode is RunMode.SMOKE
    n_train = min(args.n_train, 2) if is_smoke else args.n_train
    n_eval = min(args.n_eval, 2) if is_smoke else args.n_eval
    max_note_tokens = min(args.max_note_tokens, 4) if is_smoke else args.max_note_tokens
    budget_tokens = min(args.budget_tokens, 8) if is_smoke else args.budget_tokens
    rounds = min(args.rounds, 1) if is_smoke else args.rounds
    max_steps = min(args.max_steps_per_round, 2) if is_smoke else args.max_steps_per_round

    bundles: dict[RegimeChoice, RegimeBundle] = {
        r: load_regime_bundle(r, n_train=n_train, n_eval=n_eval, seed=args.seed) for r in regimes
    }

    stage1_payload: dict[str, Any] | None = None
    stage2_payload: dict[str, Any] | None = None
    thresholds = Stage1GateThresholds()

    if args.mode in (RunMode.STAGE1, RunMode.SMOKE):
        if is_smoke:
            smoke_base = args.model or "tiny-gpt2"
            s1_models = [smoke_base, "tiny-gpt2-alt"] if smoke_base == "tiny-gpt2" else [smoke_base]
        else:
            s1_models = _parse_csv_models(args.stage1_models)
            if args.include_base_anchor and "Qwen/Qwen2.5-1.5B" not in s1_models:
                s1_models = ["Qwen/Qwen2.5-1.5B"] + s1_models
        stage1_payload = run_stage1_scale_crossover(
            s1_models,
            bundles,
            budget_tokens=budget_tokens,
            max_note_tokens=max_note_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            prompt_style=args.writer_prompt_style,
            include_single_sample=not bool(args.skip_stage1_single_sample),
            device=device,
            seed=args.seed,
            thresholds=thresholds,
            model_loader=model_loader,
        )

    if args.mode in (RunMode.STAGE2, RunMode.SMOKE):
        held_reason: str | None = None
        active_stage2_regimes: list[RegimeChoice] = list(regimes)
        skipped_failed_stage1_regimes: list[str] = []
        if args.stage1_gate_json and not args.force_stage2:
            gate_doc = json.loads(Path(args.stage1_gate_json).read_text(encoding="utf-8"))
            s1_gate = gate_doc.get("stage1", {}).get("stage1_gate", {})
            if not bool(s1_gate.get("passed", False)):
                skipped_failed_stage1_regimes = [r.value for r in regimes]
                active_stage2_regimes = []
                held_reason = (
                    f"Stage 1 crossover gate did not pass in {args.stage1_gate_json} "
                    f"(verdict={s1_gate.get('hypothesis_verdict')}); Stage 2 held per preregistered stop-loss."
                )
            elif "passed_regimes" in s1_gate:
                passed_set = set(s1_gate.get("passed_regimes") or [])
                active_stage2_regimes = [r for r in regimes if r.value in passed_set]
                skipped_failed_stage1_regimes = [
                    r.value for r in regimes if r.value not in passed_set
                ]
                if not active_stage2_regimes:
                    held_reason = (
                        f"None of the requested Stage 2 regimes ({[r.value for r in regimes]}) "
                        f"passed Stage 1 in {args.stage1_gate_json} "
                        f"(passed_regimes={sorted(passed_set)}); Stage 2 held per preregistered stop-loss."
                    )

        s2_model_name = (args.model or "tiny-gpt2") if is_smoke else (args.model or args.stage2_model)
        if held_reason is not None:
            stage2_payload = {
                "model": s2_model_name,
                "held_by_stage1_gate": True,
                "hold_reason": held_reason,
                "stage1_gate_json": args.stage1_gate_json,
                "skipped_failed_stage1_regimes": skipped_failed_stage1_regimes,
                "regimes": {},
            }
        else:
            loader = model_loader or _load_stage1_model
            s2_model, s2_tok = loader(s2_model_name, seed=args.seed, device=device)
            exit_cfg = Stage2ExItConfig(
                num_rounds=rounds,
                budget_tokens=budget_tokens,
                max_note_tokens=max_note_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                filter_mode=args.filter_mode,
                margin_threshold=args.margin_threshold,
                lr=args.lr,
                batch_size=args.batch_size,
                sft_epochs=args.sft_epochs,
                max_steps_per_round=max_steps,
                use_lora=True,
                lora_rank=args.lora_rank,
                lora_alpha=args.lora_alpha,
                share_frozen_reader_base=True,
                greedy_eval=True,
                prompt_style=args.writer_prompt_style,
            )
            s2_regimes: dict[str, Any] = {}
            for r_choice in active_stage2_regimes:
                bundle = bundles[r_choice]
                s2_regimes[r_choice.value] = run_stage2_exit_regime(
                    s2_model,
                    s2_tok,
                    bundle,
                    exit_cfg,
                    device=device,
                    seed=args.seed,
                    thresholds=thresholds,
                    mutate_in_place=True,
                )
            h3_passed_regimes = [
                rk for rk, rv in s2_regimes.items() if rv["stage2_gate"]["h3_zero_search_beats_verbatim"]
            ]
            stage2_payload = {
                "model": s2_model_name,
                "held_by_stage1_gate": False,
                "force_stage2": bool(args.force_stage2),
                "stage1_gate_json": args.stage1_gate_json or None,
                "skipped_failed_stage1_regimes": skipped_failed_stage1_regimes,
                "regimes": s2_regimes,
                "h3_passed_regimes": h3_passed_regimes,
                "h3_passed_any": len(h3_passed_regimes) > 0,
            }
            del s2_model
            gc.collect()
            _clear_cuda_cache(device)

    elapsed = time.perf_counter() - t0
    if args.mode is RunMode.SMOKE:
        verdict = "EXP089_SMOKE_L1_PASS"
    elif args.mode is RunMode.STAGE1:
        assert stage1_payload is not None
        verdict = str(stage1_payload["stage1_gate"]["hypothesis_verdict"])
    else:
        assert stage2_payload is not None
        if stage2_payload["held_by_stage1_gate"]:
            verdict = "STAGE2_HELD_BY_STAGE1_STOP_LOSS"
        elif stage2_payload["h3_passed_any"]:
            verdict = "H3_7B_EXIT_ZERO_SEARCH_BEATS_VERBATIM"
        else:
            verdict = "H3_STAGE2_EXIT_BELOW_VERBATIM_GATE"

    if args.mode is RunMode.STAGE2 and stage2_payload is not None:
        regimes_evaluated = list(stage2_payload["regimes"].keys())
    else:
        regimes_evaluated = [r.value for r in regimes]

    payload: dict[str, Any] = {
        "schema_type": "exp089_notes_scale_crossover",
        "exp_id": str(args.exp_id),
        "scope": f"exp089_{args.mode.value}",
        "verdict": verdict,
        "hardware": f"{device.type.upper()}",
        "elapsed_seconds": round(elapsed, 4),
        "compute_hours": round(elapsed / 3600.0, 6),
        "config": {
            "mode": args.mode.value,
            "regimes": [r.value for r in regimes],
            "stage1_models": args.stage1_models if not is_smoke else "tiny-gpt2,tiny-gpt2-alt",
            "include_base_anchor": bool(args.include_base_anchor),
            "stage2_model": args.stage2_model if not is_smoke else "tiny-gpt2",
            "writer_prompt_style": args.writer_prompt_style.value,
            "seed": args.seed,
            "n_train": n_train,
            "n_eval": n_eval,
            "budget_tokens": budget_tokens,
            "max_note_tokens": max_note_tokens,
            "rounds": rounds,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "max_steps_per_round": max_steps,
            "regime_configs": {r.value: b.config_meta for r, b in bundles.items()},
        },
        "arms": _build_arm_rows(stage1_payload, stage2_payload),
        "decision": {
            "verdict": verdict,
            "mode": args.mode.value,
            "regimes_evaluated": regimes_evaluated,
            "stage1_gate_passed": (
                stage1_payload["stage1_gate"]["passed"] if stage1_payload is not None else None
            ),
            "stage2_held": (
                stage2_payload["held_by_stage1_gate"] if stage2_payload is not None else None
            ),
        },
        "stage1": stage1_payload,
        "stage2": stage2_payload,
    }

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_cli(args)
    print(
        f"[EXP-089] {payload['decision']['verdict']} | regimes={payload['decision']['regimes_evaluated']} "
        f"| arms={len(payload['arms'])} | elapsed={payload['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
