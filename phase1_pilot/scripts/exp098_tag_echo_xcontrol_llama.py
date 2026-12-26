#!/usr/bin/env python3
"""EXP-098: Arbitrary-Token X-Echo Control & Full-K Llama-3.1-8B / Qwen2.5-7B Causal Induction-Head Ablation.

Implements Round 9 Surgical 2B for `papers/prepend-tag-echo/`:
  - Test 1 (Arbitrary-Token X-Echo Control): Replaces semantic `<think>` prefix tags with
    randomized arbitrary non-semantic single tokens `X` (plus a neutral non-tag/non-answer
    word control `W`), strictly matched in token boundary, preceding whitespace, absolute
    position, and distance against a length-matched non-repeated prefix `Q`. Primary stat:
    repeated-prefix next-token probability lift `p(X | P, X, M, sep, P) - p(X | Q, X, M, sep, P)`.
  - Test 2 (Full-K Causal Induction-Head Ablation): Replicates EXP-037's disjoint random-repeat
    Olsson et al. induction-head localization and runs the FULL `K in {0, 2, 4, 8, 16, 32}`
    ablation curve (zero-ablation primary + optional mean-ablation sensitivity) vs. 3 seeds of
    layer-matched random-K heads on `NousResearch/Meta-Llama-3.1-8B-Instruct` and
    `Qwen/Qwen2.5-7B-Instruct`, explicitly auditing `K=32` collateral damage on `prepend_clean`.

Supports `--mode {synthetic_smoke,real}` and writes strict `allow_nan=False` JSON + Markdown.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import Enum
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    GSM8KItem,
    _pad_left,
    evaluate_multitoken_continuation_logits,
    greedy_decode_numeric_hits,
    load_gsm8k_split,
)
from scripts.exp018_gsm8k_15b_kl_prepend import THOUGHT_CUE_CLOZE, THOUGHT_CUE_MATH
from scripts.exp022_placement_boundary_and_fair_b5 import (
    FRESH_CLOZE_ITEMS,
    INLINE_CLOSE_CLEAN,
    INLINE_OPEN_CLEAN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    assemble_interface_sequence,
)
from scripts.exp024_cross_arch_placement_and_echo import measure_echo_diagnostics


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class AblationMode(str, Enum):
    ZERO = "zero"
    MEAN = "mean"


DEFAULT_REAL_MODELS: tuple[tuple[str, str, int], ...] = (
    ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 4),
    ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 4),
)

DEFAULT_KS: tuple[int, ...] = (0, 2, 4, 8, 16, 32)

# Candidate single-token arbitrary non-semantic tokens (filtered per tokenizer to exact len==1)
CANDIDATE_ARBITRARY_X_STRINGS: tuple[str, ...] = (
    " quartz",
    " velvet",
    " cactus",
    " cobalt",
    " marble",
    " lantern",
    " pebble",
    " banjo",
    " anchor",
    " compass",
    " prism",
    " falcon",
    " glacier",
    " tundra",
    " bonsai",
    " sphinx",
    " nutmeg",
    " zebra",
    " kayak",
    " fjord",
    " anvil",
    " goblet",
    " easel",
    " coral",
    " amber",
    " cedar",
    " otter",
    " maple",
    " ivory",
    " lotus",
    " raven",
    " tulip",
    " acorn",
    " badge",
    " birch",
    " bison",
)

# Neutral ordinary continuation words (neither markup tag nor gold answer)
CANDIDATE_NEUTRAL_W_STRINGS: tuple[str, ...] = (
    " perhaps",
    " however",
    " indeed",
    " certainly",
    " actually",
    " notably",
    " clearly",
    " usually",
    " mostly",
    " rather",
    " simply",
    " merely",
    " generally",
    " typically",
    " probably",
    " surely",
)


@dataclass(frozen=True)
class XEchoPairResult:
    """Paired repeated-prefix vs. non-repeated-prefix echo summary."""

    n_items: int
    mean_p_repeated: float
    mean_p_nonrepeated: float
    mean_p_direct: float
    mean_p_prepend: float
    prob_lift: float
    prob_lift_ci95_low: float
    prob_lift_ci95_high: float
    logprob_lift: float
    logprob_lift_ci95_low: float
    logprob_lift_ci95_high: float
    top1_repeated_rate: float
    top1_nonrepeated_rate: float
    top1_prepend_rate: float
    top1_lift: float
    top1_lift_ci95_low: float
    top1_lift_ci95_high: float
    exact_position_match_rate: float


@dataclass(frozen=True)
class CollateralDamageSummary:
    """Explicit K=32 (or target K) collateral accuracy damage audit."""

    k: int
    prepend_gsm8k_em_intact: float
    prepend_gsm8k_em_top_k: float
    prepend_gsm8k_em_rand_mean: float
    prepend_gsm8k_drop_vs_intact: float
    prepend_gsm8k_drop_vs_rand: float
    prepend_cloze_acc_intact: float
    prepend_cloze_acc_top_k: float
    prepend_cloze_acc_rand_mean: float
    prepend_cloze_drop_vs_intact: float
    prepend_cloze_drop_vs_rand: float
    inline_gsm8k_em_top_k: float
    inline_gsm8k_em_rand_mean: float
    inline_cloze_acc_top_k: float
    inline_cloze_acc_rand_mean: float


# ---------------------------------------------------------------------------
# Strict JSON finite-value verification
# ---------------------------------------------------------------------------


def assert_all_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that no NaN or Inf floats exist prior to JSON dump."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")


def dump_strict_json(payload: dict[str, Any], path: Path) -> None:
    assert_all_finite(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Paired bootstrap & X-echo lift algebra
# ---------------------------------------------------------------------------


def paired_bootstrap_mean_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2098,
) -> tuple[float, float, float]:
    """Return `(mean, ci95_low, ci95_high)` via deterministic paired item bootstrap."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(arr.mean())
    if arr.size == 1 or n_boot <= 0:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def compute_x_echo_pair_metrics(
    *,
    p_repeated: Sequence[float],
    p_nonrepeated: Sequence[float],
    p_direct: Sequence[float],
    p_prepend: Sequence[float],
    top1_repeated: Sequence[int],
    top1_nonrepeated: Sequence[int],
    top1_prepend: Sequence[int],
    position_matches: Sequence[bool],
    eps: float = 1e-12,
    n_boot: int = 2000,
    seed: int = 2098,
) -> XEchoPairResult:
    """Compute primary repeated-prefix probability lift vs. non-repeated control."""
    n = len(p_repeated)
    if not (
        len(p_nonrepeated)
        == len(p_direct)
        == len(p_prepend)
        == len(top1_repeated)
        == len(top1_nonrepeated)
        == len(top1_prepend)
        == len(position_matches)
        == n
    ):
        raise ValueError("All per-item X-echo arrays must have identical length")
    if n == 0:
        raise ValueError("Cannot compute X-echo metrics on empty sequence")

    pr = np.asarray(p_repeated, dtype=np.float64)
    pn = np.asarray(p_nonrepeated, dtype=np.float64)
    pd = np.asarray(p_direct, dtype=np.float64)
    pp = np.asarray(p_prepend, dtype=np.float64)
    tr = np.asarray(top1_repeated, dtype=np.float64)
    tn = np.asarray(top1_nonrepeated, dtype=np.float64)
    tp = np.asarray(top1_prepend, dtype=np.float64)

    prob_diffs = pr - pn
    logp_diffs = np.log(np.clip(pr, eps, 1.0)) - np.log(np.clip(pn, eps, 1.0))
    top1_diffs = tr - tn

    p_mean, p_lo, p_hi = paired_bootstrap_mean_ci(prob_diffs, n_boot=n_boot, seed=seed)
    lp_mean, lp_lo, lp_hi = paired_bootstrap_mean_ci(logp_diffs, n_boot=n_boot, seed=seed + 1)
    t_mean, t_lo, t_hi = paired_bootstrap_mean_ci(top1_diffs, n_boot=n_boot, seed=seed + 2)

    return XEchoPairResult(
        n_items=n,
        mean_p_repeated=float(pr.mean()),
        mean_p_nonrepeated=float(pn.mean()),
        mean_p_direct=float(pd.mean()),
        mean_p_prepend=float(pp.mean()),
        prob_lift=p_mean,
        prob_lift_ci95_low=p_lo,
        prob_lift_ci95_high=p_hi,
        logprob_lift=lp_mean,
        logprob_lift_ci95_low=lp_lo,
        logprob_lift_ci95_high=lp_hi,
        top1_repeated_rate=float(tr.mean()),
        top1_nonrepeated_rate=float(tn.mean()),
        top1_prepend_rate=float(tp.mean()),
        top1_lift=t_mean,
        top1_lift_ci95_low=t_lo,
        top1_lift_ci95_high=t_hi,
        exact_position_match_rate=float(np.mean([1.0 if m else 0.0 for m in position_matches])),
    )


# ---------------------------------------------------------------------------
# Position-, length-, and boundary-matched sequence assembly for Test 1
# ---------------------------------------------------------------------------


def build_length_matched_nonrepeated_prefix(
    item_idx: int,
    all_prefixes: Sequence[list[int]],
    filler_pool: Sequence[int],
) -> list[int]:
    """Construct Q_i of EXACT length len(P_i) whose tail tokens differ from P_i."""
    target_p = all_prefixes[item_idx]
    target_len = len(target_p)
    n = len(all_prefixes)
    if target_len == 0:
        return []

    # Concatenate cyclic donor prompts distinct from item_idx until we have >= target_len tokens
    donor: list[int] = []
    for offset in range(1, max(2, n)):
        cand = all_prefixes[(item_idx + offset) % n]
        if cand == target_p:
            continue
        donor.extend(cand)
        if len(donor) >= target_len + 4:
            break

    if len(donor) < target_len:
        # Pad from filler_pool if dataset is tiny
        fp = list(filler_pool) or [1, 2, 3, 4]
        while len(donor) < target_len:
            donor.extend(fp)

    q = donor[:target_len]
    # Guarantee the final 2 tokens of Q_i do NOT accidentally match P_i's final 2 tokens
    forbidden_tail = set(target_p[-2:])
    if q[-1] in forbidden_tail or (target_len >= 2 and q[-2:] == target_p[-2:]):
        alt_tokens = [t for t in filler_pool if t not in forbidden_tail]
        if not alt_tokens:
            alt_tokens = [t for t in range(10, 100) if t not in forbidden_tail]
        q[-1] = alt_tokens[item_idx % len(alt_tokens)]
        if target_len >= 2 and q[-2] == target_p[-2]:
            q[-2] = alt_tokens[(item_idx + 1) % len(alt_tokens)]

    assert len(q) == target_len
    return q


def assemble_x_echo_bundle(
    prefixes: Sequence[list[int]],
    middles: Sequence[list[int]],
    x_token_ids: Sequence[int],
    sep_ids: Sequence[int],
    filler_pool: Sequence[int],
) -> dict[str, Any]:
    """Assemble position-matched repeated/non-repeated/prepend/direct contexts for Test 1."""
    n = len(prefixes)
    repeated: list[list[int]] = []
    nonrepeated: list[list[int]] = []
    prepend: list[list[int]] = []
    direct: list[list[int]] = []
    position_matches: list[bool] = []

    for i in range(n):
        p_i = list(prefixes[i])
        q_i = build_length_matched_nonrepeated_prefix(i, prefixes, filler_pool)
        m_i = list(middles[i])
        x_i = int(x_token_ids[i])
        sep = list(sep_ids)

        rep_seq = p_i + [x_i] + m_i + sep + p_i
        nonrep_seq = q_i + [x_i] + m_i + sep + p_i
        pre_seq = [x_i] + m_i + sep + p_i

        # Exact position & distance invariant: X_i sits at index len(p_i) in BOTH rep and nonrep,
        # and total length is identical.
        pos_ok = (
            len(rep_seq) == len(nonrep_seq)
            and rep_seq[len(p_i)] == x_i
            and nonrep_seq[len(p_i)] == x_i
            and rep_seq[-len(p_i) :] == p_i
            and nonrep_seq[-len(p_i) :] == p_i
        )
        position_matches.append(pos_ok)
        repeated.append(rep_seq)
        nonrepeated.append(nonrep_seq)
        prepend.append(pre_seq)
        direct.append(p_i)

    return {
        "repeated": repeated,
        "nonrepeated": nonrepeated,
        "prepend": prepend,
        "direct": direct,
        "position_matches": position_matches,
    }


def assemble_tag_echo_pair_bundle(
    prefixes: Sequence[list[int]],
    middles: Sequence[list[int]],
    open_ids: Sequence[int],
    close_ids: Sequence[int],
    sep_ids: Sequence[int],
    filler_pool: Sequence[int],
) -> dict[str, Any]:
    """Matched repeated vs. non-repeated `<think>` tag bundle for direct X/tag ratio."""
    n = len(prefixes)
    repeated: list[list[int]] = []
    nonrepeated: list[list[int]] = []
    prepend: list[list[int]] = []
    direct: list[list[int]] = []
    position_matches: list[bool] = []

    o_ids = list(open_ids)
    c_ids = list(close_ids)
    sep = list(sep_ids)

    for i in range(n):
        p_i = list(prefixes[i])
        q_i = build_length_matched_nonrepeated_prefix(i, prefixes, filler_pool)
        m_i = list(middles[i])

        rep_seq = p_i + o_ids + m_i + c_ids + sep + p_i
        nonrep_seq = q_i + o_ids + m_i + c_ids + sep + p_i
        pre_seq = o_ids + m_i + c_ids + sep + p_i
        position_matches.append(len(rep_seq) == len(nonrep_seq))
        repeated.append(rep_seq)
        nonrepeated.append(nonrep_seq)
        prepend.append(pre_seq)
        direct.append(p_i)

    return {
        "repeated": repeated,
        "nonrepeated": nonrepeated,
        "prepend": prepend,
        "direct": direct,
        "position_matches": position_matches,
    }


def select_single_token_bank(
    tokenizer: Any,
    candidates: Sequence[str],
    forbidden_ids: set[int],
    min_required: int = 8,
) -> list[tuple[str, int]]:
    """Filter candidate strings to exact single non-whitespace tokens disjoint from forbidden IDs."""
    selected: list[tuple[str, int]] = []
    seen_ids: set[int] = set()
    for s in candidates:
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) != 1:
            continue
        tid = int(enc[0])
        if tid in forbidden_ids or tid in seen_ids:
            continue
        if not tokenizer.decode([tid]).strip():
            continue
        seen_ids.add(tid)
        selected.append((s, tid))

    if len(selected) < min_required:
        # Fallback: scan vocabulary for clean single-token alphabetic tokens
        vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
        for tid in range(min(200, vocab_size), vocab_size):
            if tid in forbidden_ids or tid in seen_ids:
                continue
            txt = tokenizer.decode([tid])
            if txt.startswith(" ") and txt[1:].isalpha() and 4 <= len(txt[1:]) <= 10:
                enc = tokenizer.encode(txt, add_special_tokens=False)
                if len(enc) == 1 and int(enc[0]) == tid:
                    seen_ids.add(tid)
                    selected.append((txt, tid))
                    if len(selected) >= max(min_required, 16):
                        break

    if not selected:
        raise RuntimeError("Could not build a non-empty single-token bank for X-echo control")
    return selected


# ---------------------------------------------------------------------------
# Attention-head localization & zero / mean ablation hooks (Llama / Qwen / TinyLM)
# ---------------------------------------------------------------------------


def sample_layer_matched_random_heads(
    top_heads: Sequence[tuple[int, int]],
    n_heads_per_layer: int,
    seed: int,
    exclude_top: bool = True,
) -> list[tuple[int, int]]:
    """Sample random heads with the EXACT same per-layer count as `top_heads`."""
    rng = random.Random(seed)
    by_layer: dict[int, set[int]] = {}
    for l_idx, h_idx in top_heads:
        by_layer.setdefault(int(l_idx), set()).add(int(h_idx))

    out: list[tuple[int, int]] = []
    for l_idx, chosen in sorted(by_layer.items()):
        k = len(chosen)
        pool = [h for h in range(n_heads_per_layer) if (not exclude_top or h not in chosen)]
        if len(pool) < k:
            pool = list(range(n_heads_per_layer))
        for h in rng.sample(pool, k=k):
            out.append((l_idx, h))
    return out


def _get_transformer_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Model must expose `model.model.layers[l].self_attn.o_proj`")


def _get_head_dim(model: Any) -> int:
    cfg = model.config
    n_heads = int(cfg.num_attention_heads)
    hd = getattr(cfg, "head_dim", None)
    if hd is not None:
        return int(hd)
    return int(cfg.hidden_size) // n_heads


@torch.no_grad()
def compute_head_mean_activations(
    model: Any,
    calib_seqs: Sequence[list[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> dict[tuple[int, int], torch.Tensor]:
    """Compute per-`(layer, head)` mean `o_proj` input activation vector over calibration data."""
    layers = _get_transformer_layers(model)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    head_dim = _get_head_dim(model)

    sums: list[torch.Tensor] = [
        torch.zeros((n_heads, head_dim), dtype=torch.float64, device="cpu") for _ in range(n_layers)
    ]
    counts: list[int] = [0 for _ in range(n_layers)]
    active_mask_box: list[torch.Tensor | None] = [None]

    handles = []
    for l_idx in range(n_layers):
        o_proj = layers[l_idx].self_attn.o_proj

        def _make_recorder(li: int):
            def _hook(_mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
                x = inp[0].detach().float()  # (B, T, n_heads * head_dim)
                b, t, _ = x.shape
                xv = x.view(b, t, n_heads, head_dim)
                m = active_mask_box[0]
                if m is not None:
                    mf = m.to(xv.device).float().unsqueeze(-1).unsqueeze(-1)
                    sums[li] += (xv * mf).sum(dim=(0, 1)).double().cpu()
                    counts[li] += int(m.sum().item())
                else:
                    sums[li] += xv.sum(dim=(0, 1)).double().cpu()
                    counts[li] += b * t

            return _hook

        handles.append(o_proj.register_forward_pre_hook(_make_recorder(l_idx)))

    try:
        for s in range(0, len(calib_seqs), batch_size):
            inp, mask = _pad_left(list(calib_seqs[s : s + batch_size]), pad_id, device)
            active_mask_box[0] = mask
            _ = model(input_ids=inp, attention_mask=mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    means: dict[tuple[int, int], torch.Tensor] = {}
    for l_idx in range(n_layers):
        denom = max(1, counts[l_idx])
        layer_mean = (sums[l_idx] / float(denom)).float()
        for h_idx in range(n_heads):
            means[(l_idx, h_idx)] = layer_mean[h_idx]
    return means


@contextmanager
def ablate_attention_heads(
    model: Any,
    heads_to_ablate: Sequence[tuple[int, int]],
    *,
    mode: AblationMode = AblationMode.ZERO,
    mean_activations: dict[tuple[int, int], torch.Tensor] | None = None,
) -> Iterator[None]:
    """Zero- or mean-ablate specific `(layer_idx, head_idx)` slices entering `self_attn.o_proj`.

    For `len(heads_to_ablate) == 0` (`K = 0`), registers zero hooks so forward pass is
    bit-identical (`< 1e-6`, in fact `0.0`). For `K > 0`, modifies ONLY the targeted
    `(layer, head)` slices and removes all hooks cleanly on exit.
    """
    if not heads_to_ablate:
        yield
        return

    if mode == AblationMode.MEAN and mean_activations is None:
        raise ValueError("mean_activations must be provided when mode == AblationMode.MEAN")

    by_layer: dict[int, list[int]] = {}
    for l_idx, h_idx in heads_to_ablate:
        by_layer.setdefault(int(l_idx), []).append(int(h_idx))

    head_dim = _get_head_dim(model)
    layers = _get_transformer_layers(model)

    handles = []
    for l_idx, h_list in by_layer.items():
        o_proj = layers[l_idx].self_attn.o_proj
        unique_heads = sorted(set(h_list))

        def _make_hook(li: int, hs: list[int], hd: int):
            def _hook(_mod: Any, inp: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                x = inp[0].clone()
                for h in hs:
                    sl = slice(h * hd, (h + 1) * hd)
                    if mode == AblationMode.ZERO:
                        x[..., sl] = 0.0
                    else:
                        assert mean_activations is not None
                        vec = mean_activations[(li, h)].to(device=x.device, dtype=x.dtype)
                        x[..., sl] = vec
                return (x, *inp[1:])

            return _hook

        handles.append(o_proj.register_forward_pre_hook(_make_hook(l_idx, unique_heads, head_dim)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def compute_disjoint_induction_scores(
    model: Any,
    vocab_size: int,
    device: torch.device,
    *,
    n_seqs: int = 32,
    seg_len: int = 40,
    seed: int = 2098,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Rank every `(layer, head)` by Olsson et al. prefix-matching attention on disjoint repeats."""
    rng = random.Random(seed)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    scores = np.zeros((n_layers, n_heads), dtype=np.float64)

    lo_id = min(1000, max(4, vocab_size // 10))
    hi_id = max(lo_id + 10, vocab_size - max(4, min(200, vocab_size // 10)))
    hi_id = min(hi_id, vocab_size - 1)

    seqs: list[list[int]] = []
    for _ in range(n_seqs):
        half = [rng.randint(lo_id, hi_id) for _ in range(seg_len)]
        seqs.append(half + half)

    q_idx = torch.arange(seg_len, 2 * seg_len - 1, device=device)
    k_idx = q_idx - seg_len + 1

    for s in range(0, len(seqs), batch_size):
        batch = torch.tensor(seqs[s : s + batch_size], dtype=torch.long, device=device)
        out = model(input_ids=batch, output_attentions=True, use_cache=False)
        attns = out.attentions
        if attns is None:
            raise RuntimeError("Model did not return attention weights with output_attentions=True")
        for l_idx, a in enumerate(attns):
            ind_mass = a[:, :, q_idx, k_idx].float().mean(dim=(0, 2)).cpu().numpy()
            scores[l_idx] += ind_mass * (batch.shape[0] / float(n_seqs))
        del out, attns

    ranked: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            ranked.append(
                {
                    "layer": l_idx,
                    "head": h_idx,
                    "induction_score": float(scores[l_idx, h_idx]),
                }
            )
    ranked.sort(key=lambda r: r["induction_score"], reverse=True)
    return ranked


# ---------------------------------------------------------------------------
# Next-token probability evaluation helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def next_token_logits_batched(
    model: Any,
    ctx_seqs: Sequence[list[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    """Return `[N, V]` float32 next-token logits at the final position of each context."""
    chunks: list[torch.Tensor] = []
    for s in range(0, len(ctx_seqs), batch_size):
        inp, mask = _pad_left(list(ctx_seqs[s : s + batch_size]), pad_id, device)
        out = model(input_ids=inp, attention_mask=mask, use_cache=False)
        chunks.append(out.logits[:, -1, :].float().cpu())
    return torch.cat(chunks, dim=0)


def extract_target_probs_and_top1(
    logits: torch.Tensor,
    target_ids: Sequence[int] | Sequence[Sequence[int]],
) -> tuple[list[float], list[int]]:
    """Compute probability mass on each item's target token (or target token set) and top-1 hit."""
    probs = F.softmax(logits.float(), dim=-1)
    top1 = probs.argmax(dim=-1).tolist()
    out_p: list[float] = []
    out_hit: list[int] = []
    for i, t_spec in enumerate(target_ids):
        if isinstance(t_spec, int):
            t_set = [t_spec]
        else:
            t_set = [int(t) for t in t_spec]
        p_val = float(probs[i, t_set].sum().item())
        out_p.append(p_val)
        out_hit.append(1 if int(top1[i]) in t_set else 0)
    return out_p, out_hit


@torch.no_grad()
def evaluate_x_echo_bundle_on_model(
    model: Any,
    bundle: dict[str, Any],
    target_ids: Sequence[int] | Sequence[Sequence[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int,
    n_boot: int = 2000,
    seed: int = 2098,
) -> XEchoPairResult:
    """Evaluate repeated / nonrepeated / prepend / direct contexts for one token family."""
    log_rep = next_token_logits_batched(model, bundle["repeated"], pad_id, device, batch_size)
    log_non = next_token_logits_batched(model, bundle["nonrepeated"], pad_id, device, batch_size)
    log_pre = next_token_logits_batched(model, bundle["prepend"], pad_id, device, batch_size)
    log_dir = next_token_logits_batched(model, bundle["direct"], pad_id, device, batch_size)

    p_rep, t_rep = extract_target_probs_and_top1(log_rep, target_ids)
    p_non, t_non = extract_target_probs_and_top1(log_non, target_ids)
    p_pre, t_pre = extract_target_probs_and_top1(log_pre, target_ids)
    p_dir, _ = extract_target_probs_and_top1(log_dir, target_ids)

    return compute_x_echo_pair_metrics(
        p_repeated=p_rep,
        p_nonrepeated=p_non,
        p_direct=p_dir,
        p_prepend=p_pre,
        top1_repeated=t_rep,
        top1_nonrepeated=t_non,
        top1_prepend=t_pre,
        position_matches=bundle["position_matches"],
        n_boot=n_boot,
        seed=seed,
    )


@torch.no_grad()
def generate_greedy_thoughts_clean(
    model: Any,
    prompt_seqs: Sequence[list[int]],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 4,
) -> list[list[int]]:
    """Generate deterministic greedy thoughts cleanly across HF 5.x models and TinyCausalLM."""
    out_all: list[list[int]] = []
    for s in range(0, len(prompt_seqs), batch_size):
        chunk = list(prompt_seqs[s : s + batch_size])
        inp, mask = _pad_left(chunk, pad_id, device)
        pw = inp.shape[1]
        if hasattr(model, "generate"):
            gen = model.generate(
                input_ids=inp,
                attention_mask=mask,
                max_new_tokens=thought_len,
                min_new_tokens=thought_len,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for row in gen[:, pw : pw + thought_len].tolist():
                out_all.append([int(t) for t in row])
        else:
            cur_ids, cur_mask = inp, mask
            ones = torch.ones((cur_ids.shape[0], 1), dtype=torch.long, device=device)
            cols = []
            for _ in range(thought_len):
                logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
                tok = logits.argmax(dim=-1, keepdim=True)
                cols.append(tok.squeeze(-1))
                cur_ids = torch.cat((cur_ids, tok), dim=1)
                cur_mask = torch.cat((cur_mask, ones), dim=1)
            stacked = torch.stack(cols, dim=1).tolist()
            for row in stacked:
                out_all.append([int(t) for t in row])
    return out_all


def resolve_open_tag_id_set(tokenizer: Any, in_open_ids: Sequence[int]) -> list[int]:
    """Match EXP-024/EXP-037 opening `<think>` / `<` token set."""
    open_set: set[int] = set()
    for tid in list(in_open_ids)[:2]:
        if tokenizer.decode([int(tid)]).strip():
            open_set.add(int(tid))
    for s in ("<think>", "<think", " <think>", " <think", "<"):
        enc = tokenizer.encode(s, add_special_tokens=False)
        for tid in enc[:2]:
            if tokenizer.decode([int(tid)]).strip():
                open_set.add(int(tid))
                break
    if not open_set and in_open_ids:
        open_set.add(int(in_open_ids[0]))
    return sorted(open_set)


# ---------------------------------------------------------------------------
# Verdict engine (strictly implementing research/prereg/EXP-098.md §4)
# ---------------------------------------------------------------------------


def compute_exp098_verdicts(models_out: dict[str, Any]) -> dict[str, Any]:
    """Evaluate preregistered Test 1 and Test 2 verdicts from structured model outputs."""
    t1_per_model: dict[str, dict[str, Any]] = {}
    t1_all_pass = True
    t1_any_partial = False

    for mname, mdata in models_out.items():
        t1 = mdata["test1_x_echo"]
        suite_checks: dict[str, dict[str, Any]] = {}
        model_pass = True
        model_partial = False
        for suite_name in ("cloze", "gsm8k"):
            sdata = t1[suite_name]
            x_res = sdata["arbitrary_x"]
            tag_res = sdata["tag_ref"]
            lift = float(x_res["prob_lift"])
            ci_lo = float(x_res["prob_lift_ci95_low"])
            tag_lift = float(tag_res["prob_lift"])
            ratio = lift / max(1e-6, tag_lift) if tag_lift > 1e-6 else 0.0
            prepend_p = float(x_res["mean_p_prepend"])

            suite_pass = (lift >= 0.15) and (ci_lo > 0.0) and (ratio >= 0.50) and (prepend_p < 0.05)
            suite_partial = (ci_lo > 0.0) and (lift >= 0.10 or ratio >= 0.25)
            suite_checks[suite_name] = {
                "prob_lift": lift,
                "ci95_low": ci_lo,
                "tag_prob_lift": tag_lift,
                "x_to_tag_ratio": ratio,
                "prepend_p": prepend_p,
                "pass": suite_pass,
                "partial": suite_partial,
            }
            if not suite_pass:
                model_pass = False
            if suite_partial or suite_pass:
                model_partial = True

        t1_per_model[mname] = {"pass": model_pass, "partial": model_partial, "suites": suite_checks}
        if not model_pass:
            t1_all_pass = False
        if model_partial:
            t1_any_partial = True

    if t1_all_pass and models_out:
        t1_verdict = "PASS_GENERAL_PREFIX_COPYING"
    elif t1_any_partial:
        t1_verdict = "PARTIAL_DUAL_ROUTE_COPYING"
    else:
        t1_verdict = "KILL_TAG_SPECIFIC_MECHANISM"

    # Test 2 verdict (Llama primary if present, plus all evaluated models)
    t2_per_model: dict[str, dict[str, Any]] = {}
    for mname, mdata in models_out.items():
        sweep = mdata["test2_full_k_ablation"]["sweep"]
        max_tag_suppression = 0.0
        best_k_tag = 0
        max_x_suppression = 0.0
        best_k_x = 0
        for row in sweep.values():
            k = int(row["k"])
            if k == 0:
                continue
            tag_supp = float(row["inline_stem_restored_rand_mean"]["top1_open_echo_rate"]) - float(
                row["inline_stem_restored_top_k"]["top1_open_echo_rate"]
            )
            x_supp = float(row["x_echo_cloze_rand_mean"]["prob_lift"]) - float(
                row["x_echo_cloze_top_k"]["prob_lift"]
            )
            if tag_supp > max_tag_suppression:
                max_tag_suppression = tag_supp
                best_k_tag = k
            if x_supp > max_x_suppression:
                max_x_suppression = x_supp
                best_k_x = k

        best_supp = max(max_tag_suppression, max_x_suppression)
        t2_per_model[mname] = {
            "max_tag_echo_suppression_vs_rand": max_tag_suppression,
            "best_k_tag": best_k_tag,
            "max_x_lift_suppression_vs_rand": max_x_suppression,
            "best_k_x": best_k_x,
            "pass_20pp": best_supp >= 0.20,
            "partial_10pp": best_supp >= 0.10,
            "k32_collateral_damage": mdata["test2_full_k_ablation"].get("k32_collateral_damage"),
        }

    llama_key = next((k for k in t2_per_model if "llama" in k.lower()), None)
    primary_key = llama_key if llama_key is not None else (next(iter(t2_per_model)) if t2_per_model else None)
    if primary_key is not None and t2_per_model[primary_key]["pass_20pp"]:
        t2_verdict = "PASS_8B_CAUSAL_ABLATION"
    elif any(v["partial_10pp"] for v in t2_per_model.values()):
        t2_verdict = "PARTIAL_8B_ABLATION"
    else:
        t2_verdict = "KILL_8B_REDUNDANT_CIRCUIT"

    return {
        "test1_verdict": t1_verdict,
        "test1_by_model": t1_per_model,
        "test2_verdict": t2_verdict,
        "test2_primary_model": primary_key,
        "test2_by_model": t2_per_model,
    }


# ---------------------------------------------------------------------------
# Tiny PyTorch Causal Transformer for deterministic CPU smoke & unit tests
# ---------------------------------------------------------------------------


@dataclass
class TinyConfig:
    vocab_size: int = 128
    hidden_size: int = 32
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    head_dim: int = 8


class TinySelfAttention(nn.Module):
    """Multi-head causal self-attention with optional synthetic induction-head injection."""

    def __init__(self, cfg: TinyConfig, layer_idx: int, induction_head: tuple[int, int] | None = None):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.induction_head = induction_head
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        tok_embed: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hidden.shape
        q = self.q_proj(hidden).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), -1e9)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, -1e9)

        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v)  # (B, H, T, D)

        # If this layer contains the engineered synthetic induction head, inject exact prefix-copying
        # attention & value readout into THAT head ONLY (so ablating that head removes copying!).
        if self.induction_head is not None and self.induction_head[0] == self.layer_idx:
            ih = self.induction_head[1]
            ind_attn = torch.zeros((bsz, seq_len, seq_len), dtype=hidden.dtype, device=hidden.device)
            ind_val = torch.zeros((bsz, seq_len, self.head_dim), dtype=hidden.dtype, device=hidden.device)
            ids_cpu = input_ids.detach().cpu().tolist()
            mask_cpu = (
                attention_mask.detach().cpu().tolist()
                if attention_mask is not None
                else [[1] * seq_len for _ in range(bsz)]
            )
            for b in range(bsz):
                row = ids_cpu[b]
                mrow = mask_cpu[b]
                for t in range(seq_len):
                    if mrow[t] == 0:
                        ind_attn[b, t, t] = 1.0
                        continue
                    matched_next = -1
                    # Look for earlier occurrence of row[t] (and optionally 2-gram row[t-1:t+1])
                    for j in range(t - 1, -1, -1):
                        if mrow[j] == 0 or j + 1 >= t:
                            continue
                        if row[j] == row[t]:
                            if t >= 1 and j >= 1 and mrow[j - 1] == 1 and row[j - 1] == row[t - 1]:
                                matched_next = j + 1
                                break
                            if matched_next == -1:
                                matched_next = j + 1
                    if matched_next >= 0:
                        ind_attn[b, t, matched_next] = 0.96
                        ind_attn[b, t, t] = 0.04
                        ind_val[b, t] = tok_embed[row[matched_next], ih * self.head_dim : (ih + 1) * self.head_dim] * 24.0
                    else:
                        ind_attn[b, t, t] = 1.0
            attn = attn.clone()
            attn[:, ih] = ind_attn
            ctx = ctx.clone()
            ctx[:, ih] = ind_val

        merged = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        out = self.o_proj(merged)
        return out, (attn if output_attentions else None)


class TinyTransformerBlock(nn.Module):
    def __init__(self, cfg: TinyConfig, layer_idx: int, induction_head: tuple[int, int] | None = None):
        super().__init__()
        self.self_attn = TinySelfAttention(cfg, layer_idx, induction_head=induction_head)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size * 2),
            nn.GELU(),
            nn.Linear(cfg.hidden_size * 2, cfg.hidden_size),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        tok_embed: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_w = self.self_attn(
            hidden, input_ids, tok_embed, attention_mask=attention_mask, output_attentions=output_attentions
        )
        hidden = hidden + attn_out
        hidden = hidden + 0.05 * self.mlp(hidden)
        return hidden, attn_w


class TinyModelCore(nn.Module):
    def __init__(self, cfg: TinyConfig, induction_head: tuple[int, int] | None = None):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(
            [TinyTransformerBlock(cfg, i, induction_head=induction_head) for i in range(cfg.num_hidden_layers)]
        )


@dataclass
class TinyCausalLMOutput:
    logits: torch.Tensor
    attentions: tuple[torch.Tensor, ...] | None = None


class TinyCausalLM(nn.Module):
    """Minimal HuggingFace-compatible causal LM for fast CPU unit tests & `--mode synthetic_smoke`."""

    def __init__(self, cfg: TinyConfig, induction_head: tuple[int, int] | None = (1, 2), seed: int = 2098):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.config = cfg
        self.induction_head = induction_head
        self.model = TinyModelCore(cfg, induction_head=induction_head)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        with torch.no_grad():
            # Orthogonal-ish unit embeddings so tied lm_head cleanly decodes copied token embeddings
            emb = torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g)
            emb = F.normalize(emb, dim=-1)
            self.model.embed_tokens.weight.copy_(emb)
            self.lm_head.weight.copy_(emb)
            for layer in self.model.layers:
                nn.init.normal_(layer.self_attn.q_proj.weight, std=0.02, generator=g)
                nn.init.normal_(layer.self_attn.k_proj.weight, std=0.02, generator=g)
                nn.init.normal_(layer.self_attn.v_proj.weight, std=0.02, generator=g)
                nn.init.eye_(layer.self_attn.o_proj.weight)
                for p in layer.mlp.parameters():
                    nn.init.normal_(p, std=0.02, generator=g)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> TinyCausalLMOutput:
        _ = use_cache
        h = self.model.embed_tokens(input_ids)
        attns: list[torch.Tensor] = []
        for layer in self.model.layers:
            h, aw = layer(
                h,
                input_ids,
                self.model.embed_tokens.weight,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
            )
            if output_attentions and aw is not None:
                attns.append(aw)
        logits = self.lm_head(h)
        return TinyCausalLMOutput(logits=logits, attentions=(tuple(attns) if output_attentions else None))


class TinySyntheticTokenizer:
    """Deterministic word-level tokenizer for `--mode synthetic_smoke`."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._str_to_id: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<think>": 2, "</think>": 3, "\n\n": 4}
        self._id_to_str: dict[int, str] = {v: k for k, v in self._str_to_id.items()}
        next_id = 5
        for s in list(CANDIDATE_ARBITRARY_X_STRINGS[:20]) + list(CANDIDATE_NEUTRAL_W_STRINGS[:10]):
            if next_id >= vocab_size:
                break
            self._str_to_id[s] = next_id
            self._id_to_str[next_id] = s
            next_id += 1
        for d in range(10):
            s = f" {d}"
            if next_id < vocab_size:
                self._str_to_id[s] = next_id
                self._id_to_str[next_id] = s
                next_id += 1
        while next_id < vocab_size:
            s = f" tok{next_id}"
            self._str_to_id[s] = next_id
            self._id_to_str[next_id] = s
            next_id += 1

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if text in self._str_to_id:
            return [self._str_to_id[text]]
        if text.strip() in self._str_to_id:
            return [self._str_to_id[text.strip()]]
        # Deterministic hash into non-special token IDs [50, vocab_size)
        parts = text.split()
        if not parts:
            return [4]
        out: list[int] = []
        for p in parts:
            key = f" {p}"
            if key in self._str_to_id:
                out.append(self._str_to_id[key])
            elif p in self._str_to_id:
                out.append(self._str_to_id[p])
            else:
                h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(p))
                out.append(50 + (h % max(1, self.vocab_size - 50)))
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(self._id_to_str.get(int(i), f" tok{int(i)}") for i in ids)


# ---------------------------------------------------------------------------
# Single-model Test 1 + Test 2 execution
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_inline_and_prepend_bundle(
    model: Any,
    tok: Any,
    gsm_ctx: list[list[int]],
    gsm_tg: list[list[int]],
    gsm_golds: list[str],
    gsm_z0: list[int],
    clz_ctx: list[list[int]],
    clz_tg: list[list[int]],
    in_open: list[int],
    pad_id: int,
    device: torch.device,
    batch_size: int,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Evaluate `<think>` echo rate, GSM8K EM, and Cloze accuracy on a context bundle."""
    g_log = next_token_logits_batched(model, gsm_ctx, pad_id, device, batch_size)
    echo = measure_echo_diagnostics(g_log, tok, in_open, gsm_z0)
    if synthetic:
        g_hits = [int(g_log[i].argmax().item() == gsm_tg[i][0]) for i in range(len(gsm_tg))]
    else:
        g_hits = greedy_decode_numeric_hits(
            model, tok, gsm_ctx, gsm_golds, pad_id=pad_id, device=device, max_new_tokens=16, batch_size=batch_size
        )
    c_log = next_token_logits_batched(model, clz_ctx, pad_id, device, batch_size)
    c_hits = [int(c_log[i].argmax().item() == clz_tg[i][0]) for i in range(len(clz_tg))]
    return {
        "gsm8k_em": float(sum(g_hits) / max(1, len(g_hits))),
        "cloze_acc": float(sum(c_hits) / max(1, len(c_hits))),
        "top1_open_echo_rate": float(echo["top1_open_echo_rate"]),
        "mean_p_open_echo": float(echo["mean_p_open_echo"]),
        "top5_predicted_tokens": echo["top5_predicted_tokens"],
    }


@torch.no_grad()
def run_model_exp098(
    *,
    short_name: str,
    model_id: str,
    model: Any,
    tok: Any,
    batch_size: int,
    gsm_test: list[GSM8KItem],
    all_cloze: list[tuple[str, str]],
    ks: Sequence[int],
    n_rand_seeds: int,
    ablation_mode: AblationMode,
    device: torch.device,
    seed: int = 2098,
    n_boot: int = 2000,
    thought_len_gsm: int = 96,
    thought_len_clz: int = 16,
    n_calib_seqs: int = 32,
    calib_seg_len: int = 40,
    synthetic: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    total_heads = n_layers * n_heads

    # 1. Disjoint induction-head localization (Olsson et al. prefix-matching on random repeats)
    ranked = compute_disjoint_induction_scores(
        model,
        vocab_size=len(tok),
        device=device,
        n_seqs=n_calib_seqs,
        seg_len=calib_seg_len,
        seed=seed,
        batch_size=min(8, max(1, batch_size)),
    )

    in_open = tok.encode(INLINE_OPEN_CLEAN, add_special_tokens=False)
    in_close = tok.encode(INLINE_CLOSE_CLEAN, add_special_tokens=False)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)
    sep_nl = tok.encode("\n\n", add_special_tokens=False)
    open_tag_set = resolve_open_tag_id_set(tok, in_open)

    gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
    gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_test]
    gsm_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_test]
    gsm_golds = [it.answer_str for it in gsm_test]

    clz_ep = [tok.encode(p, add_special_tokens=False) for p, _ in all_cloze]
    clz_tp = [tok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False) for p, _ in all_cloze]
    clz_tg = [[int(tok.encode(t, add_special_tokens=False)[0])] for _, t in all_cloze]

    # Generate intact greedy thoughts ONCE so Test 1 and Test 2 share identical middle spans
    g_th = generate_greedy_thoughts_clean(model, gsm_tp, thought_len_gsm, pad_id, device, batch_size=batch_size)
    c_th = generate_greedy_thoughts_clean(model, clz_tp, thought_len_clz, pad_id, device, batch_size=batch_size)
    g_z0 = [th[0] if th else pad_id for th in g_th]

    # Build clean single-token banks for Test 1 (excluding prompt/target/tag tokens)
    forbidden: set[int] = set(open_tag_set) | set(in_open) | set(in_close) | set(pre_open) | set(pre_close) | {pad_id}
    for seq in gsm_tg + clz_tg:
        forbidden.update(seq)
    x_bank = select_single_token_bank(tok, CANDIDATE_ARBITRARY_X_STRINGS, forbidden, min_required=8)
    w_bank = select_single_token_bank(tok, CANDIDATE_NEUTRAL_W_STRINGS, forbidden | {tid for _, tid in x_bank}, min_required=6)

    rng = random.Random(seed)
    gsm_x_ids = [x_bank[rng.randrange(len(x_bank))][1] for _ in range(len(gsm_test))]
    clz_x_ids = [x_bank[rng.randrange(len(x_bank))][1] for _ in range(len(all_cloze))]
    gsm_w_ids = [w_bank[rng.randrange(len(w_bank))][1] for _ in range(len(gsm_test))]
    clz_w_ids = [w_bank[rng.randrange(len(w_bank))][1] for _ in range(len(all_cloze))]
    filler_pool = [tid for _, tid in w_bank]

    # Assemble Test 1 matched bundles
    clz_x_bundle = assemble_x_echo_bundle(clz_ep, c_th, clz_x_ids, sep_nl, filler_pool)
    gsm_x_bundle = assemble_x_echo_bundle(gsm_ep, g_th, gsm_x_ids, sep_nl, filler_pool)
    clz_w_bundle = assemble_x_echo_bundle(clz_ep, c_th, clz_w_ids, sep_nl, filler_pool)
    gsm_w_bundle = assemble_x_echo_bundle(gsm_ep, g_th, gsm_w_ids, sep_nl, filler_pool)
    clz_tag_bundle = assemble_tag_echo_pair_bundle(clz_ep, c_th, in_open, in_close, sep_nl, filler_pool)
    gsm_tag_bundle = assemble_tag_echo_pair_bundle(gsm_ep, g_th, in_open, in_close, sep_nl, filler_pool)

    # Execute Test 1 on intact model
    t1_clz_x = evaluate_x_echo_bundle_on_model(model, clz_x_bundle, clz_x_ids, pad_id, device, batch_size, n_boot=n_boot, seed=seed)
    t1_gsm_x = evaluate_x_echo_bundle_on_model(model, gsm_x_bundle, gsm_x_ids, pad_id, device, batch_size, n_boot=n_boot, seed=seed + 10)
    t1_clz_w = evaluate_x_echo_bundle_on_model(model, clz_w_bundle, clz_w_ids, pad_id, device, batch_size, n_boot=n_boot, seed=seed + 20)
    t1_gsm_w = evaluate_x_echo_bundle_on_model(model, gsm_w_bundle, gsm_w_ids, pad_id, device, batch_size, n_boot=n_boot, seed=seed + 30)
    t1_clz_tag = evaluate_x_echo_bundle_on_model(
        model, clz_tag_bundle, [open_tag_set] * len(all_cloze), pad_id, device, batch_size, n_boot=n_boot, seed=seed + 40
    )
    t1_gsm_tag = evaluate_x_echo_bundle_on_model(
        model, gsm_tag_bundle, [open_tag_set] * len(gsm_test), pad_id, device, batch_size, n_boot=n_boot, seed=seed + 50
    )

    test1_out = {
        "x_bank_size": len(x_bank),
        "x_bank_sample": [s for s, _ in x_bank[:10]],
        "w_bank_size": len(w_bank),
        "w_bank_sample": [s for s, _ in w_bank[:8]],
        "cloze": {
            "arbitrary_x": asdict(t1_clz_x),
            "neutral_word_w": asdict(t1_clz_w),
            "tag_ref": asdict(t1_clz_tag),
        },
        "gsm8k": {
            "arbitrary_x": asdict(t1_gsm_x),
            "neutral_word_w": asdict(t1_gsm_w),
            "tag_ref": asdict(t1_gsm_tag),
        },
    }

    # Optional mean activations on disjoint non-repeated calibration sequences
    mean_acts: dict[tuple[int, int], torch.Tensor] | None = None
    if ablation_mode == AblationMode.MEAN:
        rng_m = random.Random(seed + 777)
        lo_id = min(1000, max(4, len(tok) // 10))
        hi_id = min(len(tok) - 1, max(lo_id + 10, len(tok) - 20))
        nonrep_calib = [[rng_m.randint(lo_id, hi_id) for _ in range(calib_seg_len)] for _ in range(n_calib_seqs)]
        mean_acts = compute_head_mean_activations(model, nonrep_calib, pad_id, device, batch_size=min(8, max(1, batch_size)))

    # Assemble Test 2 EXP-037 exact interfaces
    ir_gsm = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode="inline_stem_restored", open_ids=in_open, close_ids=in_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    ir_clz = [assemble_interface_sequence(clz_ep[i], c_th[i], mode="inline_stem_restored", open_ids=in_open, close_ids=in_close, sep_ids=sep_nl) for i in range(len(all_cloze))]
    pc_gsm = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    pc_clz = [assemble_interface_sequence(clz_ep[i], c_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(all_cloze))]

    # Ensure K=0 is always first in the sweep so intact metrics are cleanly anchored
    sorted_ks = sorted(set(int(k) for k in ks))
    if 0 not in sorted_ks:
        sorted_ks = [0] + sorted_ks

    sweep: dict[str, Any] = {}
    intact_ir: dict[str, Any] | None = None
    intact_pc: dict[str, Any] | None = None

    for k in sorted_ks:
        k_eff = min(k, total_heads)
        top_k = [(int(r["layer"]), int(r["head"])) for r in ranked[:k_eff]]
        with ablate_attention_heads(model, top_k, mode=ablation_mode, mean_activations=mean_acts):
            ir_top = eval_inline_and_prepend_bundle(
                model, tok, ir_gsm, gsm_tg, gsm_golds, g_z0, ir_clz, clz_tg, in_open, pad_id, device, batch_size, synthetic=synthetic
            )
            pc_top = eval_inline_and_prepend_bundle(
                model, tok, pc_gsm, gsm_tg, gsm_golds, g_z0, pc_clz, clz_tg, in_open, pad_id, device, batch_size, synthetic=synthetic
            )
            x_clz_top = evaluate_x_echo_bundle_on_model(
                model, clz_x_bundle, clz_x_ids, pad_id, device, batch_size, n_boot=min(500, n_boot), seed=seed + k
            )

        if k == 0:
            intact_ir = ir_top
            intact_pc = pc_top
            rand_runs_ir = [ir_top]
            rand_runs_pc = [pc_top]
            rand_runs_x = [asdict(x_clz_top)]
        else:
            rand_runs_ir = []
            rand_runs_pc = []
            rand_runs_x = []
            for rs in range(n_rand_seeds):
                rk = sample_layer_matched_random_heads(top_k, n_heads_per_layer=n_heads, seed=seed * 100 + k * 10 + rs)
                with ablate_attention_heads(model, rk, mode=ablation_mode, mean_activations=mean_acts):
                    ir_r = eval_inline_and_prepend_bundle(
                        model, tok, ir_gsm, gsm_tg, gsm_golds, g_z0, ir_clz, clz_tg, in_open, pad_id, device, batch_size, synthetic=synthetic
                    )
                    pc_r = eval_inline_and_prepend_bundle(
                        model, tok, pc_gsm, gsm_tg, gsm_golds, g_z0, pc_clz, clz_tg, in_open, pad_id, device, batch_size, synthetic=synthetic
                    )
                    x_r = evaluate_x_echo_bundle_on_model(
                        model, clz_x_bundle, clz_x_ids, pad_id, device, batch_size, n_boot=0, seed=seed + k + rs
                    )
                rand_runs_ir.append(ir_r)
                rand_runs_pc.append(pc_r)
                rand_runs_x.append(asdict(x_r))

        def _agg(runs: list[dict[str, Any]], keys: Sequence[str]) -> dict[str, float]:
            return {kk: float(np.mean([r[kk] for r in runs])) for kk in keys}

        ir_rand_mean = _agg(rand_runs_ir, ("gsm8k_em", "cloze_acc", "top1_open_echo_rate", "mean_p_open_echo"))
        pc_rand_mean = _agg(rand_runs_pc, ("gsm8k_em", "cloze_acc", "top1_open_echo_rate", "mean_p_open_echo"))
        x_rand_mean = _agg(rand_runs_x, ("prob_lift", "mean_p_repeated", "mean_p_nonrepeated", "top1_repeated_rate"))

        sweep[f"k_{k}"] = {
            "k": k,
            "k_effective": k_eff,
            "top_k_heads": [[l_i, h_i] for l_i, h_i in top_k],
            "inline_stem_restored_top_k": ir_top,
            "inline_stem_restored_rand_mean": ir_rand_mean,
            "prepend_clean_top_k": pc_top,
            "prepend_clean_rand_mean": pc_rand_mean,
            "x_echo_cloze_top_k": asdict(x_clz_top),
            "x_echo_cloze_rand_mean": x_rand_mean,
        }

    assert intact_ir is not None and intact_pc is not None
    # Explicit K=32 (or largest K in sweep) collateral damage audit
    target_k = 32 if "k_32" in sweep else f"k_{sorted_ks[-1]}"
    target_key = f"k_{target_k}" if isinstance(target_k, int) else target_k
    row_c = sweep[target_key]
    collateral = CollateralDamageSummary(
        k=int(row_c["k"]),
        prepend_gsm8k_em_intact=float(intact_pc["gsm8k_em"]),
        prepend_gsm8k_em_top_k=float(row_c["prepend_clean_top_k"]["gsm8k_em"]),
        prepend_gsm8k_em_rand_mean=float(row_c["prepend_clean_rand_mean"]["gsm8k_em"]),
        prepend_gsm8k_drop_vs_intact=float(row_c["prepend_clean_top_k"]["gsm8k_em"] - intact_pc["gsm8k_em"]),
        prepend_gsm8k_drop_vs_rand=float(
            row_c["prepend_clean_top_k"]["gsm8k_em"] - row_c["prepend_clean_rand_mean"]["gsm8k_em"]
        ),
        prepend_cloze_acc_intact=float(intact_pc["cloze_acc"]),
        prepend_cloze_acc_top_k=float(row_c["prepend_clean_top_k"]["cloze_acc"]),
        prepend_cloze_acc_rand_mean=float(row_c["prepend_clean_rand_mean"]["cloze_acc"]),
        prepend_cloze_drop_vs_intact=float(row_c["prepend_clean_top_k"]["cloze_acc"] - intact_pc["cloze_acc"]),
        prepend_cloze_drop_vs_rand=float(
            row_c["prepend_clean_top_k"]["cloze_acc"] - row_c["prepend_clean_rand_mean"]["cloze_acc"]
        ),
        inline_gsm8k_em_top_k=float(row_c["inline_stem_restored_top_k"]["gsm8k_em"]),
        inline_gsm8k_em_rand_mean=float(row_c["inline_stem_restored_rand_mean"]["gsm8k_em"]),
        inline_cloze_acc_top_k=float(row_c["inline_stem_restored_top_k"]["cloze_acc"]),
        inline_cloze_acc_rand_mean=float(row_c["inline_stem_restored_rand_mean"]["cloze_acc"]),
    )

    return {
        "short_name": short_name,
        "model_id": model_id,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": _get_head_dim(model),
        "ablation_mode": ablation_mode.value,
        "elapsed_seconds": float(time.perf_counter() - t0),
        "top_32_induction_heads": ranked[: min(32, len(ranked))],
        "test1_x_echo": test1_out,
        "test2_full_k_ablation": {
            "ks": sorted_ks,
            "n_rand_seeds": n_rand_seeds,
            "intact_inline_stem_restored": intact_ir,
            "intact_prepend_clean": intact_pc,
            "sweep": sweep,
            "k32_collateral_damage": asdict(collateral),
        },
    }


# ---------------------------------------------------------------------------
# Markdown report rendering
# ---------------------------------------------------------------------------


def render_exp098_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# EXP-098 — Arbitrary-Token X-Echo Control & Full-K Induction-Head Ablation",
        "",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Ablation mode:** `{summary['config']['ablation_mode']}`",
        f"- **K grid:** `{summary['config']['ks']}`",
        f"- **Test 1 Verdict:** `{summary['decision']['test1_verdict']}`",
        f"- **Test 2 Verdict:** `{summary['decision']['test2_verdict']}` (primary: `{summary['decision']['test2_primary_model']}`)",
        f"- **Total Runtime:** `{summary['total_seconds']:.2f}s` (`{summary['total_gpu_hours']:.4f}` GPU-hrs)",
        "",
        "## Test 1 — Repeated-Prefix X-Echo Lift vs. Non-Repeated Control",
        "",
        "| Model | Suite | Control | p(Rep) | p(NonRep) | Prob Lift [95% CI] | p(Prepend) | Top-1 Lift | Pos Match |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, mdata in summary["models"].items():
        for suite in ("cloze", "gsm8k"):
            for ctrl in ("arbitrary_x", "neutral_word_w", "tag_ref"):
                r = mdata["test1_x_echo"][suite][ctrl]
                lines.append(
                    f"| `{mname}` | `{suite}` | `{ctrl}` | {r['mean_p_repeated']*100:.1f}% | "
                    f"{r['mean_p_nonrepeated']*100:.1f}% | {r['prob_lift']*100:+.1f} pp "
                    f"[{r['prob_lift_ci95_low']*100:+.1f}, {r['prob_lift_ci95_high']*100:+.1f}] | "
                    f"{r['mean_p_prepend']*100:.1f}% | {r['top1_lift']*100:+.1f} pp | "
                    f"{r['exact_position_match_rate']*100:.0f}% |"
                )

    lines.extend(
        [
            "",
            "## Test 2 — Full-K Causal Induction-Head Ablation Curve",
            "",
            "| Model | K | Inline Tag Echo (Top-K / Rand) | X-Echo Lift Cloze (Top-K / Rand) | Inline GSM8K (Top-K / Rand) | Prepend GSM8K (Top-K / Rand) | Prepend Cloze (Top-K / Rand) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for mname, mdata in summary["models"].items():
        for row in mdata["test2_full_k_ablation"]["sweep"].values():
            ir_t = row["inline_stem_restored_top_k"]
            ir_r = row["inline_stem_restored_rand_mean"]
            pc_t = row["prepend_clean_top_k"]
            pc_r = row["prepend_clean_rand_mean"]
            xt = row["x_echo_cloze_top_k"]
            xr = row["x_echo_cloze_rand_mean"]
            lines.append(
                f"| `{mname}` | {row['k']} | {ir_t['top1_open_echo_rate']*100:.1f}% / {ir_r['top1_open_echo_rate']*100:.1f}% | "
                f"{xt['prob_lift']*100:+.1f} / {xr['prob_lift']*100:+.1f} pp | "
                f"{ir_t['gsm8k_em']*100:.1f}% / {ir_r['gsm8k_em']*100:.1f}% | "
                f"{pc_t['gsm8k_em']*100:.1f}% / {pc_r['gsm8k_em']*100:.1f}% | "
                f"{pc_t['cloze_acc']*100:.1f}% / {pc_r['cloze_acc']*100:.1f}% |"
            )

    lines.extend(["", "## Explicit K=32 Collateral Damage Audit", ""])
    for mname, mdata in summary["models"].items():
        cd = mdata["test2_full_k_ablation"]["k32_collateral_damage"]
        lines.append(
            f"- **`{mname}` (K={cd['k']}):** Prepend GSM8K `{cd['prepend_gsm8k_em_intact']*100:.1f}% -> "
            f"{cd['prepend_gsm8k_em_top_k']*100:.1f}%` (`{cd['prepend_gsm8k_drop_vs_intact']*100:+.1f} pp` vs intact, "
            f"`{cd['prepend_gsm8k_drop_vs_rand']*100:+.1f} pp` vs rand `{cd['prepend_gsm8k_em_rand_mean']*100:.1f}%`); "
            f"Prepend Cloze `{cd['prepend_cloze_acc_intact']*100:.1f}% -> {cd['prepend_cloze_acc_top_k']*100:.1f}%` "
            f"(`{cd['prepend_cloze_drop_vs_intact']*100:+.1f} pp` vs intact, `{cd['prepend_cloze_drop_vs_rand']*100:+.1f} pp` vs rand)."
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def parse_model_specs(spec: str | None) -> list[tuple[str, str, int]]:
    if not spec:
        return list(DEFAULT_REAL_MODELS)
    out: list[tuple[str, str, int]] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            short, mid = chunk.split("=", 1)
        else:
            mid = chunk
            short = mid.split("/")[-1].lower().replace("-", "_").replace(".", "")
        out.append((short.strip(), mid.strip(), 4))
    return out


def run_exp098(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    mode = RunMode(args.mode)
    ablation_mode = AblationMode(args.ablation_mode)
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    models_out: dict[str, Any] = {}

    if mode == RunMode.SYNTHETIC_SMOKE:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        tok = TinySyntheticTokenizer(vocab_size=128)
        cfg = TinyConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, head_dim=8)
        gsm_items = [
            GSM8KItem(
                question=f"item {i} count {i + 2}",
                prompt=f"Question: item {i} count {i + 2}\nAnswer:",
                answer_str=f"{i % 10}",
            )
            for i in range(min(args.n_gsm8k, 16))
        ]
        cloze_items = list(CLOZE_ITEMS[: min(args.n_cloze, 16)])

        for short_name, model_id, ind_head in (
            ("qwen25_7b_smoke", "synthetic/qwen25-7b-smoke", (1, 2)),
            ("llama31_8b_smoke", "synthetic/llama31-8b-smoke", (1, 1)),
        ):
            model = TinyCausalLM(cfg, induction_head=ind_head, seed=args.seed).to(device)
            model.eval()
            models_out[short_name] = run_model_exp098(
                short_name=short_name,
                model_id=model_id,
                model=model,
                tok=tok,
                batch_size=8,
                gsm_test=gsm_items,
                all_cloze=cloze_items,
                ks=ks,
                n_rand_seeds=min(args.n_rand_seeds, 2),
                ablation_mode=ablation_mode,
                device=device,
                seed=args.seed,
                n_boot=200,
                thought_len_gsm=8,
                thought_len_clz=6,
                n_calib_seqs=8,
                calib_seg_len=12,
                synthetic=True,
            )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cache_dir = Path(os.environ.get("GSM_CACHE", "/tmp/big_probs_gsm8k_cache"))
        gsm_items = load_gsm8k_split("test", cache_dir, limit=args.n_gsm8k)
        all_cloze = (list(CLOZE_ITEMS) + list(FRESH_CLOZE_ITEMS))[: args.n_cloze]
        model_specs = parse_model_specs(args.models)

        for idx, (short_name, model_id, bs) in enumerate(model_specs, start=1):
            print(f"\n=== EXP-098 [{idx}/{len(model_specs)}] {short_name}: {model_id} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(model_id)
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=dtype, attn_implementation="eager"
            ).to(device)
            model.eval()
            models_out[short_name] = run_model_exp098(
                short_name=short_name,
                model_id=model_id,
                model=model,
                tok=tok,
                batch_size=bs,
                gsm_test=gsm_items,
                all_cloze=all_cloze,
                ks=ks,
                n_rand_seeds=args.n_rand_seeds,
                ablation_mode=ablation_mode,
                device=device,
                seed=args.seed,
                n_boot=args.n_boot,
                thought_len_gsm=args.thought_len_gsm,
                thought_len_clz=args.thought_len_clz,
                synthetic=False,
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_sec = float(time.perf_counter() - t_start)
    decision = compute_exp098_verdicts(models_out)
    summary = {
        "schema_type": "exp098_tag_echo_xcontrol_llama",
        "exp_id": "EXP-098",
        "mode": mode.value,
        "total_seconds": total_sec,
        "total_gpu_hours": float(total_sec / 3600.0) if mode == RunMode.REAL else 0.0,
        "config": {
            "mode": mode.value,
            "ablation_mode": ablation_mode.value,
            "ks": ks,
            "n_gsm8k": args.n_gsm8k,
            "n_cloze": args.n_cloze,
            "n_rand_seeds": args.n_rand_seeds,
            "n_boot": args.n_boot,
            "seed": args.seed,
            "models": args.models,
        },
        "models": models_out,
        "decision": decision,
    }

    out_json = Path(args.output)
    out_md = Path(args.report)
    dump_strict_json(summary, out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_exp098_markdown(summary), encoding="utf-8")
    print(
        f"EXP-098 ({mode.value}) complete in {total_sec:.2f}s -> {out_json} | "
        f"T1={decision['test1_verdict']} T2={decision['test2_verdict']}",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EXP-098: Arbitrary-Token X-Echo Control & Full-K Llama-8B Ablation.")
    ap.add_argument("--mode", choices=[m.value for m in RunMode], default=RunMode.SYNTHETIC_SMOKE.value)
    ap.add_argument("--ablation-mode", choices=[m.value for m in AblationMode], default=AblationMode.ZERO.value)
    ap.add_argument("--ks", default="0,2,4,8,16,32")
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--n-cloze", type=int, default=100)
    ap.add_argument("--n-rand-seeds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--thought-len-gsm", type=int, default=96)
    ap.add_argument("--thought-len-clz", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2098)
    ap.add_argument("--models", default=None, help="Optional comma-separated short=hf_id list for --mode real")
    ap.add_argument("--output", default=str(PILOT_DIR / "results" / "exp098_tag_echo_xcontrol_llama.json"))
    ap.add_argument("--report", default=str(PILOT_DIR / "results" / "exp098_tag_echo_xcontrol_llama.md"))
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp098(parse_args())
