#!/usr/bin/env python3
"""EXP-079: Search-Driven Expert Iteration (Best-of-N vs Matched-Budget Tree Search)
for Verifier-Free Reusable Discrete Notes under Background Deletion & Multi-Branch Scoring.

Implements:
  Stage 1: Matched-budget search comparison (`BEST_OF_N` vs `TREE_SEARCH`) across
           `SINGLE_BRANCH` (hindsight-overfitting diagnostic) vs `MULTI_BRANCH` selection
           and `BACKGROUND_DELETED` (`[Z, L]`) vs `PREPEND_FULL` (`[Z, B, L]`) placement.
  Stage 2: Frozen-reader Expert Iteration (`ExIt`) updating ONLY the writer on filtered
           search-winning notes alongside a matched-step `random_notes` SFT control,
           evaluated strictly at ZERO search (single-sample test-time notes) across all 6
           reader arms from `phase1_pilot.search_notes`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import copy
from dataclasses import asdict, dataclass, field
from enum import Enum
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Iterator, Protocol, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.paired_outcomes import mcnemar_exact_bits


# ---------------------------------------------------------------------------
# Typed Enums
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    STAGE1 = "stage1"
    STAGE2 = "stage2"
    SMOKE = "smoke"


class DomainChoice(str, Enum):
    STATE_TRACKING = "state_tracking"
    PYTHON_BG = "python_bg"
    BOTH = "both"


class SearchMethod(str, Enum):
    BEST_OF_N = "best_of_n"
    TREE_SEARCH = "tree_search"


class SelectionObjective(str, Enum):
    SINGLE_BRANCH = "single_branch"
    MULTI_BRANCH = "multi_branch"


class MultiBranchAgg(str, Enum):
    SUM = "sum"
    MIN = "min"


class PlacementMode(str, Enum):
    BACKGROUND_DELETED = "background_deleted"
    PREPEND_FULL = "prepend_full"


class FilterMode(str, Enum):
    POSITIVE_MARGIN = "positive_margin"
    TOP_FRACTION = "top_fraction"
    ADVANTAGE_WEIGHTED = "advantage_weighted"


# ---------------------------------------------------------------------------
# Shared Contract Protocol & Dependency-Injected Backend
# ---------------------------------------------------------------------------


class BranchTargetLike(Protocol):
    branch_id: str
    local_prefix: str
    target: str


class NoteExampleLike(Protocol):
    example_id: str
    domain: str
    background: str
    counterfactual_background: str
    branches: tuple[BranchTargetLike, ...]
    metadata: dict[str, str]


class ContinuationScoreLike(Protocol):
    total_logprob: float
    mean_logprob: float
    n_tokens: int
    first_token_logprob: float


class NoteArmScoresLike(Protocol):
    local_only: ContinuationScoreLike
    full_context: ContinuationScoreLike
    literal_excerpt: ContinuationScoreLike
    note_matched: ContinuationScoreLike
    note_swapped: ContinuationScoreLike
    full_plus_note: ContinuationScoreLike


@dataclass(frozen=True)
class SearchNotesBackend:
    """Typed boundary to `phase1_pilot.search_notes` (supports clean DI in tests)."""

    generate_state_tracking_dataset: Callable[..., tuple[list[Any], list[Any]]]
    build_python_bg_dataset: Callable[..., tuple[list[Any], list[Any]]]
    make_literal_excerpt: Callable[[str, int], str]
    format_reader_prompt: Callable[[str | None, str | None, str], str]
    score_continuation_nll: Callable[..., ContinuationScoreLike]
    evaluate_note_arms: Callable[..., dict[str, NoteArmScoresLike]]
    summarize_eval_records: Callable[[list[dict[str, Any]]], dict[str, Any]]


def load_default_backend() -> SearchNotesBackend:
    """Import canonical `phase1_pilot.search_notes` contract."""
    from phase1_pilot import search_notes as sn

    return SearchNotesBackend(
        generate_state_tracking_dataset=sn.generate_state_tracking_dataset,
        build_python_bg_dataset=sn.build_python_bg_dataset,
        make_literal_excerpt=sn.make_literal_excerpt,
        format_reader_prompt=sn.format_reader_prompt,
        score_continuation_nll=sn.score_continuation_nll,
        evaluate_note_arms=sn.evaluate_note_arms,
        summarize_eval_records=sn.summarize_eval_records,
    )


# ---------------------------------------------------------------------------
# Budget Enforcement & Compute Accounting
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised if a search procedure attempts to exceed its allocated reader/token cap."""


@dataclass
class BudgetLedger:
    """Exact token, call, and FLOP accounting across search, training, and evaluation."""

    generated_tokens: int = 0
    reader_scoring_calls: int = 0
    reader_input_tokens: int = 0
    writer_prompt_tokens: int = 0
    train_tokens: int = 0
    eval_generated_tokens: int = 0
    eval_reader_scoring_calls: int = 0
    eval_reader_input_tokens: int = 0

    def add(self, other: BudgetLedger) -> None:
        self.generated_tokens += other.generated_tokens
        self.reader_scoring_calls += other.reader_scoring_calls
        self.reader_input_tokens += other.reader_input_tokens
        self.writer_prompt_tokens += other.writer_prompt_tokens
        self.train_tokens += other.train_tokens
        self.eval_generated_tokens += other.eval_generated_tokens
        self.eval_reader_scoring_calls += other.eval_reader_scoring_calls
        self.eval_reader_input_tokens += other.eval_reader_input_tokens

    def estimated_flops(self, n_params: int) -> dict[str, float]:
        p = float(max(1, n_params))
        search_writer = 2.0 * p * float(self.writer_prompt_tokens + self.generated_tokens)
        search_reader = 2.0 * p * float(self.reader_input_tokens)
        train = 6.0 * p * float(self.train_tokens)
        eval_f = 2.0 * p * float(self.eval_generated_tokens + self.eval_reader_input_tokens)
        return {
            "n_params": float(n_params),
            "search_writer_flops": search_writer,
            "search_reader_flops": search_reader,
            "train_flops": train,
            "eval_flops": eval_f,
            "total_flops": search_writer + search_reader + train + eval_f,
        }

    def to_dict(self, n_params: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = asdict(self)
        if n_params is not None:
            out["estimated_flops"] = self.estimated_flops(n_params)
        return out


class BudgetedScoringWrapper:
    """Wraps `score_continuation_nll` so every reader forward pass is counted and hard-capped."""

    def __init__(
        self,
        score_fn: Callable[..., ContinuationScoreLike],
        *,
        max_calls: int,
        budget: BudgetLedger,
        audit_hook: Callable[[str, str], None] | None = None,
    ) -> None:
        if max_calls < 0:
            raise ValueError("max_calls must be non-negative")
        self._score_fn = score_fn
        self.max_calls = int(max_calls)
        self.budget = budget
        self.calls_used = 0
        self._audit_hook = audit_hook

    @property
    def remaining_calls(self) -> int:
        return self.max_calls - self.calls_used

    def score(
        self,
        model: nn.Module,
        tokenizer: Any,
        prefix: str,
        target: str,
        device: str | torch.device = "cpu",
    ) -> ContinuationScoreLike:
        if self.calls_used >= self.max_calls:
            raise BudgetExceededError(
                f"Reader scoring call cap exceeded ({self.calls_used}/{self.max_calls})"
            )
        if self._audit_hook is not None:
            self._audit_hook(prefix, target)
        self.calls_used += 1
        self.budget.reader_scoring_calls += 1
        n_pref = len(tokenizer.encode(prefix, add_special_tokens=False))
        n_tgt = len(tokenizer.encode(target, add_special_tokens=False))
        self.budget.reader_input_tokens += n_pref + n_tgt
        return self._score_fn(model, tokenizer, prefix, target, device=str(device))


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA (Linear + GPT-2 Conv1D) & Frozen Reader Integrity
# ---------------------------------------------------------------------------

LORA_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LORA_CONV1D_SUFFIXES: tuple[str, ...] = ("c_attn", "c_proj", "c_fc")


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA adapter over a frozen `nn.Linear` with toggleable exact-zero reference mode."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.enabled = True

        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + self.scaling * F.linear(F.linear(x, self.lora_a), self.lora_b)


class LoRAConv1D(nn.Module):
    """Pure-PyTorch LoRA adapter over a frozen HuggingFace GPT-2 `Conv1D` (`weight: [in_f, out_f]`)."""

    def __init__(self, base: nn.Module, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.enabled = True

        w = base.weight
        in_f, out_f = int(w.shape[0]), int(w.shape[1])
        self.lora_a = nn.Parameter(torch.empty((self.rank, in_f), device=w.device, dtype=w.dtype))
        self.lora_b = nn.Parameter(torch.zeros((out_f, self.rank), device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + self.scaling * F.linear(F.linear(x, self.lora_a), self.lora_b)


def _is_hf_conv1d(mod: nn.Module) -> bool:
    return type(mod).__name__ == "Conv1D" and hasattr(mod, "weight") and mod.weight.ndim == 2


def inject_writer_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    linear_suffixes: tuple[str, ...] = LORA_LINEAR_SUFFIXES,
    conv1d_suffixes: tuple[str, ...] = LORA_CONV1D_SUFFIXES,
) -> int:
    """Freeze all base parameters and wrap matching Linear / GPT-2 Conv1D layers with LoRA."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, (LoRALinear, LoRAConv1D)):
                continue
            if isinstance(child, nn.Linear) and child_name in linear_suffixes:
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
            elif _is_hf_conv1d(child) and child_name in conv1d_suffixes:
                setattr(module, child_name, LoRAConv1D(child, rank=rank, alpha=alpha))
                replaced += 1
    if replaced == 0:
        raise RuntimeError("inject_writer_lora matched 0 target layers; cannot enable LoRA")
    return replaced


def reset_all_lora(model: nn.Module) -> None:
    """Reset every LoRA adapter back to exact step-0 identity (`B=0`)."""
    for m in model.modules():
        if isinstance(m, (LoRALinear, LoRAConv1D)):
            m.reset_lora()


def has_lora_adapters(model: nn.Module) -> bool:
    return any(isinstance(m, (LoRALinear, LoRAConv1D)) for m in model.modules())


def get_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.endswith(".lora_a") or k.endswith(".lora_b")
    }


@torch.no_grad()
def load_lora_state_dict(model: nn.Module, lora_state: dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    for k, v in lora_state.items():
        if k not in cur:
            raise KeyError(f"Missing LoRA parameter {k}")
        cur[k].copy_(v.to(device=cur[k].device, dtype=cur[k].dtype))


@contextlib.contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all LoRA adapters so `model` evaluates exact frozen base weights."""
    mods = [m for m in model.modules() if isinstance(m, (LoRALinear, LoRAConv1D))]
    prev = [m.enabled for m in mods]
    try:
        for m in mods:
            m.enabled = False
        yield
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


class FrozenLoRABaseReader(nn.Module):
    """Single-copy VRAM-efficient frozen reader view over a LoRA-wrapped base model."""

    def __init__(self, wrapped_model: nn.Module) -> None:
        super().__init__()
        # Store in a plain dict entry (not registered submodule) so `parameters()` is base-only.
        object.__setattr__(self, "_wrapped_model", wrapped_model)
        self.eval()

    @property
    def config(self) -> Any:
        return getattr(self._wrapped_model, "config", None)

    def base_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (n, p)
            for n, p in self._wrapped_model.named_parameters()
            if not (n.endswith(".lora_a") or n.endswith(".lora_b"))
        ]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        was_training = self._wrapped_model.training
        if was_training:
            self._wrapped_model.eval()
        try:
            with torch.no_grad(), lora_disabled(self._wrapped_model):
                return self._wrapped_model(*args, **kwargs)
        finally:
            if was_training:
                self._wrapped_model.train()


def state_dict_sha256(model: nn.Module, *, exclude_lora: bool = False) -> str:
    """Deterministic SHA-256 checksum over model parameters to prove reader immutability."""
    h = hashlib.sha256()
    if isinstance(model, FrozenLoRABaseReader):
        items = model.base_named_parameters()
    else:
        items = [
            (n, p)
            for n, p in model.named_parameters()
            if not (exclude_lora and (n.endswith(".lora_a") or n.endswith(".lora_b")))
        ]
    for name, param in sorted(items, key=lambda kv: kv[0]):
        arr = param.detach().cpu().contiguous().to(torch.float32).numpy()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def freeze_model_strict(model: nn.Module) -> str:
    """Freeze every parameter of `model`, clear gradients, set eval mode, return SHA-256."""
    if isinstance(model, FrozenLoRABaseReader):
        model.eval()
        if model._wrapped_model.training:
            model._wrapped_model.eval()
        for _, p in model.base_named_parameters():
            p.requires_grad_(False)
            p.grad = None
        return state_dict_sha256(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    return state_dict_sha256(model)


def _clear_cuda_cache(device: str | torch.device | None = None) -> None:
    """Release unused PyTorch CUDA caching-allocator blocks between train/eval phases."""
    if not torch.cuda.is_available():
        return
    if device is not None and torch.device(device).type != "cuda":
        return
    torch.cuda.empty_cache()


@contextlib.contextmanager
def _inference_eval_mode(*models: nn.Module | None) -> Iterator[None]:
    """Run inference/search/eval under `torch.no_grad()` with every model in `eval()` mode.

    Avoids per-call `train()`/`eval()` mode thrashing (which in `transformers >= 5.x`
    triggers `PreTrainedModel.set_use_kernels()` on every `changed_mode` transition).
    """
    targets: list[nn.Module] = []
    seen: set[int] = set()
    for m in models:
        if m is None:
            continue
        for cand in (m, getattr(m, "_wrapped_model", None)):
            if isinstance(cand, nn.Module) and id(cand) not in seen:
                seen.add(id(cand))
                targets.append(cand)
    prev_states = [(m, m.training) for m in targets]
    for m, was_tr in prev_states:
        if was_tr:
            m.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for m, was_tr in prev_states:
            if was_tr and not m.training:
                m.train()


def assert_model_frozen(model: nn.Module, expected_sha: str) -> None:
    """Raise AssertionError if any reader parameter gained grad or drifted by a single bit."""
    params = (
        model.base_named_parameters()
        if isinstance(model, FrozenLoRABaseReader)
        else list(model.named_parameters())
    )
    for name, p in params:
        if p.requires_grad:
            raise AssertionError(f"Frozen reader parameter {name} has requires_grad=True")
        if p.grad is not None:
            raise AssertionError(f"Frozen reader parameter {name} has non-None grad")
    cur_sha = state_dict_sha256(model)
    if cur_sha != expected_sha:
        raise AssertionError(
            f"Frozen reader weights mutated! expected={expected_sha[:12]} got={cur_sha[:12]}"
        )


def count_model_params(model: nn.Module) -> int:
    if isinstance(model, FrozenLoRABaseReader):
        return sum(p.numel() for _, p in model.base_named_parameters())
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Tiny Deterministic Local GPT-2 (`--model tiny-gpt2`) & HF Loader
# ---------------------------------------------------------------------------


class ByteLevelLocalTokenizer:
    """Zero-network, deterministic byte-level tokenizer compatible with HF & duck-typed callers."""

    def __init__(self) -> None:
        self.vocab_size: int = 258
        self.eos_token_id: int = 256
        self.bos_token_id: int = 256
        self.pad_token_id: int = 257
        self.padding_side: str = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            i = int(tid)
            if 0 <= i < 256:
                raw.append(i)
            elif not skip_special_tokens:
                continue
        return bytes(raw).decode("utf-8", errors="replace")

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        return_tensors: str | None = None,
        padding: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        encoded = [self.encode(t, add_special_tokens=add_special_tokens) for t in items]
        if padding and len(encoded) > 1:
            max_len = max(len(x) for x in encoded)
            padded = [x + [self.pad_token_id] * (max_len - len(x)) for x in encoded]
            mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in encoded]
        else:
            padded = encoded
            mask = [[1] * len(x) for x in encoded]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        if single:
            return {"input_ids": padded[0], "attention_mask": mask[0]}
        return {"input_ids": padded, "attention_mask": mask}


@dataclass
class _TinyLMOutput:
    logits: torch.Tensor
    past_key_values: Any = None


@dataclass
class _TinyLMConfig:
    vocab_size: int = 258
    n_positions: int = 1024
    n_embd: int = 64
    n_layer: int = 2
    n_head: int = 4
    use_cache: bool = False


class _PureTorchCausalBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.ln2 = nn.LayerNorm(n_embd)
        self.up_proj = nn.Linear(n_embd, 2 * n_embd)
        self.down_proj = nn.Linear(2 * n_embd, n_embd)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.n_head, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attn_bias
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.o_proj(ctx)
        h2 = self.ln2(x)
        x = x + self.down_proj(F.gelu(self.up_proj(h2)))
        return x


class PureTorchTinyGPT2(nn.Module):
    """Pure-PyTorch tiny causal transformer fallback when `transformers` is not installed."""

    def __init__(
        self,
        vocab_size: int = 258,
        n_embd: int = 64,
        n_layer: int = 2,
        n_head: int = 4,
        n_positions: int = 1024,
    ) -> None:
        super().__init__()
        self.config = _TinyLMConfig(
            vocab_size=vocab_size,
            n_positions=n_positions,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
        )
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(n_positions, n_embd)
        self.blocks = nn.ModuleList([_PureTorchCausalBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: Any = None,
    ) -> _TinyLMOutput:
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
            else:
                position_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
        position_ids = position_ids.clamp(max=self.config.n_positions - 1)
        x = self.wte(input_ids) + self.wpe(position_ids)
        causal = torch.triu(
            torch.full((seqlen, seqlen), float("-inf"), device=device, dtype=x.dtype), diagonal=1
        ).view(1, 1, seqlen, seqlen)
        if attention_mask is not None:
            key_pad = (attention_mask == 0).view(bsz, 1, 1, seqlen)
            attn_bias = causal.masked_fill(key_pad, float("-inf"))
        else:
            attn_bias = causal
        for blk in self.blocks:
            x = blk(x, attn_bias)
        logits = self.lm_head(self.ln_f(x))
        return _TinyLMOutput(logits=logits, past_key_values=None)


def build_tiny_gpt2(
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    prefer_hf_gpt2: bool = True,
) -> tuple[nn.Module, ByteLevelLocalTokenizer]:
    """Construct a deterministic local tiny GPT-2 with zero network downloads."""
    torch.manual_seed(seed)
    tok = ByteLevelLocalTokenizer()
    if prefer_hf_gpt2:
        try:
            from transformers import GPT2Config, GPT2LMHeadModel

            cfg = GPT2Config(
                vocab_size=tok.vocab_size,
                n_positions=1024,
                n_ctx=1024,
                n_embd=64,
                n_layer=2,
                n_head=4,
                bos_token_id=tok.bos_token_id,
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                attn_pdrop=0.0,
            )
            model: nn.Module = GPT2LMHeadModel(cfg)
            return model.to(device), tok
        except ImportError:
            pass
    model = PureTorchTinyGPT2(vocab_size=tok.vocab_size, n_embd=64, n_layer=2, n_head=4, n_positions=1024)
    return model.to(device), tok


def load_model_and_tokenizer(
    model_name: str,
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, Any]:
    """Load either deterministic local `tiny-gpt2` or a HuggingFace CausalLM."""
    if model_name == "tiny-gpt2":
        return build_tiny_gpt2(seed=seed, device=device)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = (
            tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        )
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    load_kwargs: dict[str, Any] = {}
    if "dtype" in sig.parameters:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs).to(dev)
    return model, tokenizer


# ---------------------------------------------------------------------------
# Writer Prompting & Token Generation
# ---------------------------------------------------------------------------


def _model_device(model: nn.Module, fallback: str | torch.device = "cpu") -> torch.device:
    params = (
        [p for _, p in model.base_named_parameters()]
        if isinstance(model, FrozenLoRABaseReader)
        else list(model.parameters())
    )
    if params:
        return params[0].device
    return torch.device(fallback)


def format_writer_prompt(background: str, domain: str) -> str:
    """Writer prompt seeing ONLY `background` (never local prefix, branch, or target)."""
    if domain == DomainChoice.STATE_TRACKING.value:
        return (
            f"Background:\n{background}\n\n"
            "Write a brief note recording the final state of every object:\nNote:"
        )
    return (
        f"Background:\n{background}\n\n"
        "Write a brief note summarizing key definitions, symbols, and state:\nNote:"
    )


def _model_max_positions(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 1024
    for attr in ("max_position_embeddings", "n_positions", "n_ctx"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return 1024


def _sample_next_token(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    greedy: bool,
    generator: torch.Generator | None,
) -> int:
    logits = logits_1d.float()
    if greedy or temperature <= 1e-6:
        return int(torch.argmax(logits).item())
    scaled = logits / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered_probs = F.softmax(sorted_logits, dim=-1)
        pick = int(torch.multinomial(filtered_probs, num_samples=1, generator=generator).item())
        return int(sorted_idx[pick].item())
    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@torch.no_grad()
def generate_token_continuation(
    model: nn.Module,
    tokenizer: Any,
    context_ids: Sequence[int],
    max_new_tokens: int,
    *,
    temperature: float = 0.8,
    top_p: float = 0.95,
    greedy: bool = False,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
    stop_token_ids: set[int] | None = None,
) -> tuple[list[int], int, bool]:
    """Autoregressively sample up to `max_new_tokens` from `context_ids`.

    Returns:
      (emitted_ids_without_eos, decode_steps_consumed, hit_eos)
    """
    if max_new_tokens <= 0:
        return [], 0, False

    was_training = model.training
    if was_training:
        model.eval()
    dev = torch.device(device)
    max_pos = _model_max_positions(model)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    stops: set[int] = set(stop_token_ids or set())
    if eos_id is not None:
        stops.add(int(eos_id))

    ctx = list(context_ids)
    max_ctx = max(1, max_pos - max_new_tokens)
    if len(ctx) > max_ctx:
        ctx = ctx[-max_ctx:]
    if not ctx:
        ctx = [int(eos_id) if eos_id is not None else 0]

    emitted: list[int] = []
    steps = 0
    hit_eos = False
    past_kv: Any = None
    cur_ids = torch.tensor([ctx], dtype=torch.long, device=dev)

    # Check if forward accepts attention_mask / use_cache / (cache or past_key_values) cleanly.
    # `transformers >= 5.x` renamed `past_key_values` -> `cache` in model forward signatures.
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    kv_param = (
        "cache"
        if "cache" in fwd_params
        else ("past_key_values" if "past_key_values" in fwd_params else None)
    )
    supports_kv = "use_cache" in fwd_params and kv_param is not None
    supports_mask = "attention_mask" in fwd_params

    try:
        for _ in range(max_new_tokens):
            attn_mask = (
                torch.ones((1, cur_ids.shape[1]), dtype=torch.long, device=dev)
                if supports_mask
                else None
            )
            if supports_kv and past_kv is not None:
                assert kv_param is not None
                kw: dict[str, Any] = {"input_ids": cur_ids[:, -1:], kv_param: past_kv, "use_cache": True}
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
            elif supports_mask:
                out = model(input_ids=cur_ids, attention_mask=attn_mask)
            else:
                out = model(input_ids=cur_ids)

            next_logits = out.logits[0, -1, :]
            if supports_kv:
                assert kv_param is not None
                past_kv = getattr(out, kv_param, None)
                if past_kv is None and kv_param != "past_key_values":
                    past_kv = getattr(out, "past_key_values", None)

            next_tok = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_p=top_p,
                greedy=greedy,
                generator=generator,
            )
            steps += 1
            if next_tok in stops:
                hit_eos = True
                break
            emitted.append(next_tok)
            next_t = torch.tensor([[next_tok]], dtype=torch.long, device=dev)
            cur_ids = torch.cat([cur_ids, next_t], dim=1)
            if cur_ids.shape[1] >= max_pos:
                break
    finally:
        if was_training:
            model.train()

    return emitted, steps, hit_eos


def decode_note_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if hasattr(tokenizer, "decode"):
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=True)).strip()
    return " ".join(str(t) for t in token_ids)


# ---------------------------------------------------------------------------
# Stage 1: Matched-Budget Search (`BEST_OF_N` vs `TREE_SEARCH`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchConfig:
    method: SearchMethod = SearchMethod.BEST_OF_N
    selection_objective: SelectionObjective = SelectionObjective.MULTI_BRANCH
    multi_branch_agg: MultiBranchAgg = MultiBranchAgg.SUM
    placement_mode: PlacementMode = PlacementMode.BACKGROUND_DELETED
    budget_tokens: int = 128
    max_note_tokens: int = 32
    max_reader_calls: int | None = None
    temperature: float = 0.8
    top_p: float = 0.95
    tree_depth: int = 2
    tree_branching: int = 3
    tree_beam_width: int = 2
    tree_ucb_c: float = 1.0


@dataclass(frozen=True)
class ExampleBaselines:
    local_branch_scores: dict[str, float]
    full_branch_scores: dict[str, float]
    literal_excerpt_branch_scores: dict[str, float]
    literal_excerpt_text: str


@dataclass(frozen=True)
class CandidateScore:
    note: str
    note_token_ids: tuple[int, ...]
    n_tokens: int
    branch_scores: dict[str, float]
    branch_gains_vs_ref: dict[str, float]
    selection_score: float
    hit_eos: bool = False
    unseen_branch_gains: dict[str, float] = field(default_factory=dict)
    unseen_branch_mean_gain: float | None = None


@dataclass(frozen=True)
class SearchResult:
    example_id: str
    method: SearchMethod
    selection_objective: SelectionObjective
    placement_mode: PlacementMode
    best_candidate: CandidateScore
    all_candidates: tuple[CandidateScore, ...]
    reference_branch_scores: dict[str, float]
    literal_excerpt_branch_scores: dict[str, float]
    best_advantage_vs_ref: float
    best_advantage_vs_literal: float
    budget: BudgetLedger
    unique_note_fraction: float
    score_std: float


def compute_example_baselines(
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    *,
    max_note_chars: int,
    device: str | torch.device = "cpu",
    backend: SearchNotesBackend,
) -> ExampleBaselines:
    """Compute fixed per-example baseline logprobs once (shared across search methods)."""
    lit_text = backend.make_literal_excerpt(ex.background, max_note_chars)
    local_s: dict[str, float] = {}
    full_s: dict[str, float] = {}
    lit_s: dict[str, float] = {}
    dev_s = str(device)
    with _inference_eval_mode(reader_model):
        for br in ex.branches:
            p_loc = backend.format_reader_prompt(None, None, br.local_prefix)
            p_full = backend.format_reader_prompt(None, ex.background, br.local_prefix)
            p_lit = backend.format_reader_prompt(lit_text, None, br.local_prefix)
            local_s[br.branch_id] = float(
                backend.score_continuation_nll(reader_model, tokenizer, p_loc, br.target, device=dev_s).total_logprob
            )
            full_s[br.branch_id] = float(
                backend.score_continuation_nll(reader_model, tokenizer, p_full, br.target, device=dev_s).total_logprob
            )
            lit_s[br.branch_id] = float(
                backend.score_continuation_nll(reader_model, tokenizer, p_lit, br.target, device=dev_s).total_logprob
            )
    return ExampleBaselines(
        local_branch_scores=local_s,
        full_branch_scores=full_s,
        literal_excerpt_branch_scores=lit_s,
        literal_excerpt_text=lit_text,
    )


def _select_branches(
    ex: NoteExampleLike, objective: SelectionObjective
) -> tuple[BranchTargetLike, ...]:
    if not ex.branches:
        raise ValueError(f"Example {ex.example_id} has no branches")
    if objective is SelectionObjective.SINGLE_BRANCH:
        return (ex.branches[0],)
    return tuple(ex.branches)


def _aggregate_gains(
    gains: dict[str, float],
    objective: SelectionObjective,
    agg: MultiBranchAgg,
) -> float:
    vals = list(gains.values())
    if objective is SelectionObjective.SINGLE_BRANCH:
        return float(vals[0])
    if agg is MultiBranchAgg.MIN:
        return float(min(vals))
    return float(sum(vals))


def _resolve_max_reader_calls(cfg: SearchConfig, n_sel_branches: int) -> int:
    if cfg.max_reader_calls is not None and cfg.max_reader_calls > 0:
        return int(cfg.max_reader_calls)
    n_full_notes = max(1, cfg.budget_tokens // max(1, cfg.max_note_tokens))
    return n_full_notes * n_sel_branches


def _score_candidate_on_selection_branches(
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    note_text: str,
    note_token_ids: Sequence[int],
    selection_branches: Sequence[BranchTargetLike],
    ref_scores: dict[str, float],
    cfg: SearchConfig,
    scorer: BudgetedScoringWrapper,
    backend: SearchNotesBackend,
    device: str | torch.device,
    *,
    hit_eos: bool = False,
) -> CandidateScore:
    bg_arg = None if cfg.placement_mode is PlacementMode.BACKGROUND_DELETED else ex.background
    branch_scores: dict[str, float] = {}
    branch_gains: dict[str, float] = {}
    for br in selection_branches:
        prefix = backend.format_reader_prompt(note_text, bg_arg, br.local_prefix)
        cs = scorer.score(reader_model, tokenizer, prefix, br.target, device=device)
        lp = float(cs.total_logprob)
        branch_scores[br.branch_id] = lp
        branch_gains[br.branch_id] = lp - ref_scores[br.branch_id]
    sel_score = _aggregate_gains(branch_gains, cfg.selection_objective, cfg.multi_branch_agg)
    return CandidateScore(
        note=note_text,
        note_token_ids=tuple(int(t) for t in note_token_ids),
        n_tokens=len(note_token_ids),
        branch_scores=branch_scores,
        branch_gains_vs_ref=branch_gains,
        selection_score=sel_score,
        hit_eos=hit_eos,
    )


def _finalize_search_result(
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    candidates: list[CandidateScore],
    all_scored: list[CandidateScore],
    baselines: ExampleBaselines,
    cfg: SearchConfig,
    budget: BudgetLedger,
    backend: SearchNotesBackend,
    device: str | torch.device,
) -> SearchResult:
    if not candidates:
        raise RuntimeError(f"Search produced zero candidates for example {ex.example_id}")
    ref_scores = (
        baselines.local_branch_scores
        if cfg.placement_mode is PlacementMode.BACKGROUND_DELETED
        else baselines.full_branch_scores
    )
    best = max(candidates, key=lambda c: c.selection_score)

    # Post-hoc unseen-branch evaluation strictly AFTER selection is frozen (zero hindsight leakage).
    if cfg.selection_objective is SelectionObjective.SINGLE_BRANCH and len(ex.branches) > 1:
        bg_arg = None if cfg.placement_mode is PlacementMode.BACKGROUND_DELETED else ex.background
        unseen_gains: dict[str, float] = {}
        dev_s = str(device)
        for br in ex.branches[1:]:
            prefix = backend.format_reader_prompt(best.note, bg_arg, br.local_prefix)
            budget.eval_reader_scoring_calls += 1
            budget.eval_reader_input_tokens += len(
                tokenizer.encode(prefix, add_special_tokens=False)
            ) + len(tokenizer.encode(br.target, add_special_tokens=False))
            cs = backend.score_continuation_nll(reader_model, tokenizer, prefix, br.target, device=dev_s)
            unseen_gains[br.branch_id] = float(cs.total_logprob) - ref_scores[br.branch_id]
        mean_unseen = float(np.mean(list(unseen_gains.values())))
        best = CandidateScore(
            note=best.note,
            note_token_ids=best.note_token_ids,
            n_tokens=best.n_tokens,
            branch_scores=best.branch_scores,
            branch_gains_vs_ref=best.branch_gains_vs_ref,
            selection_score=best.selection_score,
            hit_eos=best.hit_eos,
            unseen_branch_gains=unseen_gains,
            unseen_branch_mean_gain=mean_unseen,
        )

    sel_branches = _select_branches(ex, cfg.selection_objective)
    lit_gains = {
        br.branch_id: baselines.literal_excerpt_branch_scores[br.branch_id] - ref_scores[br.branch_id]
        for br in sel_branches
    }
    lit_sel_score = _aggregate_gains(lit_gains, cfg.selection_objective, cfg.multi_branch_agg)

    pool_for_stats = all_scored if all_scored else candidates
    unique_frac = float(len({c.note for c in pool_for_stats}) / max(1, len(pool_for_stats)))
    scores_arr = np.array([c.selection_score for c in pool_for_stats], dtype=np.float64)
    score_std = float(scores_arr.std(ddof=0)) if scores_arr.size > 1 else 0.0

    return SearchResult(
        example_id=ex.example_id,
        method=cfg.method,
        selection_objective=cfg.selection_objective,
        placement_mode=cfg.placement_mode,
        best_candidate=best,
        all_candidates=tuple(pool_for_stats),
        reference_branch_scores=ref_scores,
        literal_excerpt_branch_scores=baselines.literal_excerpt_branch_scores,
        best_advantage_vs_ref=float(best.selection_score),
        best_advantage_vs_literal=float(best.selection_score - lit_sel_score),
        budget=budget,
        unique_note_fraction=unique_frac,
        score_std=score_std,
    )


def run_best_of_n_search(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    cfg: SearchConfig,
    *,
    baselines: ExampleBaselines | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
    audit_hook: Callable[[str, str], None] | None = None,
) -> SearchResult:
    """Flat Best-of-N search strictly bounded by `(budget_tokens, max_reader_calls)`."""
    be = backend or load_default_backend()
    sel_branches = _select_branches(ex, cfg.selection_objective)
    k_sel = len(sel_branches)
    max_calls = _resolve_max_reader_calls(cfg, k_sel)
    if baselines is None:
        baselines = compute_example_baselines(
            reader_model, tokenizer, ex, max_note_chars=cfg.max_note_tokens * 4, device=device, backend=be
        )
    ref_scores = (
        baselines.local_branch_scores
        if cfg.placement_mode is PlacementMode.BACKGROUND_DELETED
        else baselines.full_branch_scores
    )

    budget = BudgetLedger()
    scorer = BudgetedScoringWrapper(
        be.score_continuation_nll, max_calls=max_calls, budget=budget, audit_hook=audit_hook
    )
    prompt_str = format_writer_prompt(ex.background, ex.domain)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    w_dev = _model_device(writer_model, device)
    gen = torch.Generator(device=w_dev)
    gen.manual_seed(seed)

    candidates: list[CandidateScore] = []
    with _inference_eval_mode(writer_model, reader_model):
        while budget.generated_tokens < cfg.budget_tokens and scorer.remaining_calls >= k_sel:
            step_cap = min(cfg.max_note_tokens, cfg.budget_tokens - budget.generated_tokens)
            if step_cap <= 0:
                break
            gen_ids, steps_used, hit_eos = generate_token_continuation(
                writer_model,
                tokenizer,
                prompt_ids,
                step_cap,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                greedy=False,
                device=device,
                generator=gen,
            )
            budget.writer_prompt_tokens += len(prompt_ids)
            budget.generated_tokens += steps_used
            note_text = decode_note_ids(tokenizer, gen_ids)
            cand = _score_candidate_on_selection_branches(
                reader_model,
                tokenizer,
                ex,
                note_text,
                gen_ids,
                sel_branches,
                ref_scores,
                cfg,
                scorer,
                be,
                device,
                hit_eos=hit_eos,
            )
            candidates.append(cand)

        assert budget.generated_tokens <= cfg.budget_tokens
        assert budget.reader_scoring_calls <= max_calls
        cfg_bon = SearchConfig(**{**asdict(cfg), "method": SearchMethod.BEST_OF_N})
        return _finalize_search_result(
            reader_model, tokenizer, ex, candidates, candidates, baselines, cfg_bon, budget, be, device
        )


@dataclass
class _TreeNode:
    node_id: int
    parent_id: int | None
    token_ids: tuple[int, ...]
    text: str
    depth: int
    is_terminal: bool
    visits: int = 0
    value_sum: float = 0.0
    max_value: float = float("-inf")
    candidate_score: CandidateScore | None = None
    children_ids: list[int] = field(default_factory=list)


def run_tree_search(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    cfg: SearchConfig,
    *,
    baselines: ExampleBaselines | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
    audit_hook: Callable[[str, str], None] | None = None,
) -> SearchResult:
    """Stepwise Beam-UCB tree search over thought chunks with strictly matched token & reader-call caps."""
    be = backend or load_default_backend()
    sel_branches = _select_branches(ex, cfg.selection_objective)
    k_sel = len(sel_branches)
    max_calls = _resolve_max_reader_calls(cfg, k_sel)
    max_expansions = max_calls // k_sel
    if max_expansions <= 0:
        raise ValueError("max_reader_calls must allow at least one candidate evaluation")

    if baselines is None:
        baselines = compute_example_baselines(
            reader_model, tokenizer, ex, max_note_chars=cfg.max_note_tokens * 4, device=device, backend=be
        )
    ref_scores = (
        baselines.local_branch_scores
        if cfg.placement_mode is PlacementMode.BACKGROUND_DELETED
        else baselines.full_branch_scores
    )

    budget = BudgetLedger()
    scorer = BudgetedScoringWrapper(
        be.score_continuation_nll, max_calls=max_calls, budget=budget, audit_hook=audit_hook
    )
    prompt_str = format_writer_prompt(ex.background, ex.domain)
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    w_dev = _model_device(writer_model, device)
    gen = torch.Generator(device=w_dev)
    gen.manual_seed(seed)

    eff_depth = min(max(1, cfg.tree_depth), max_expansions, max(1, cfg.max_note_tokens))
    chunk_len = max(1, math.ceil(cfg.max_note_tokens / eff_depth))

    nodes: list[_TreeNode] = [
        _TreeNode(node_id=0, parent_id=None, token_ids=(), text="", depth=0, is_terminal=False)
    ]
    scored_nodes: list[CandidateScore] = []
    terminal_candidates: list[CandidateScore] = []
    total_visits = 0

    def _expand(parent: _TreeNode) -> _TreeNode | None:
        nonlocal total_visits
        rem_tok = cfg.budget_tokens - budget.generated_tokens
        rem_note = cfg.max_note_tokens - len(parent.token_ids)
        step_cap = min(chunk_len, rem_note, rem_tok)
        if step_cap <= 0 or scorer.remaining_calls < k_sel:
            return None
        ctx = prompt_ids + list(parent.token_ids)
        new_ids, steps_used, hit_eos = generate_token_continuation(
            writer_model,
            tokenizer,
            ctx,
            step_cap,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            greedy=False,
            device=device,
            generator=gen,
        )
        budget.writer_prompt_tokens += len(ctx)
        budget.generated_tokens += steps_used

        child_toks = parent.token_ids + tuple(new_ids)
        child_text = decode_note_ids(tokenizer, child_toks)
        child_depth = parent.depth + 1
        is_term = hit_eos or (len(child_toks) >= cfg.max_note_tokens) or (child_depth >= eff_depth)
        cand = _score_candidate_on_selection_branches(
            reader_model,
            tokenizer,
            ex,
            child_text,
            child_toks,
            sel_branches,
            ref_scores,
            cfg,
            scorer,
            be,
            device,
            hit_eos=hit_eos,
        )
        child = _TreeNode(
            node_id=len(nodes),
            parent_id=parent.node_id,
            token_ids=child_toks,
            text=child_text,
            depth=child_depth,
            is_terminal=is_term,
            candidate_score=cand,
        )
        nodes.append(child)
        parent.children_ids.append(child.node_id)
        scored_nodes.append(cand)
        if is_term:
            terminal_candidates.append(cand)

        # Backpropagate selection score up to root.
        val = cand.selection_score
        total_visits += 1
        cur: _TreeNode | None = child
        while cur is not None:
            cur.visits += 1
            cur.value_sum += val
            if val > cur.max_value:
                cur.max_value = val
            cur = nodes[cur.parent_id] if cur.parent_id is not None else None
        return child

    with _inference_eval_mode(writer_model, reader_model):
        # Phase 1: Depth-planned Beam Expansion so every depth gets fair coverage within budget.
        per_depth_budget = max(1, max_expansions // eff_depth)
        frontier: list[_TreeNode] = [nodes[0]]
        for depth_idx in range(eff_depth):
            if not frontier or budget.generated_tokens >= cfg.budget_tokens or scorer.remaining_calls < k_sel:
                break
            if depth_idx > 0:
                frontier = sorted(
                    frontier,
                    key=lambda n: n.candidate_score.selection_score if n.candidate_score else float("-inf"),
                    reverse=True,
                )[: max(1, cfg.tree_beam_width)]
            next_frontier: list[_TreeNode] = []
            expansions_this_depth = 0
            # Round-robin expand across active beams up to per_depth_budget.
            while expansions_this_depth < per_depth_budget:
                progressed = False
                for parent in frontier:
                    if expansions_this_depth >= per_depth_budget:
                        break
                    if parent.is_terminal or len(parent.token_ids) >= cfg.max_note_tokens:
                        continue
                    if parent.depth > 0 and len(parent.children_ids) >= cfg.tree_branching:
                        continue
                    child = _expand(parent)
                    if child is None:
                        break
                    expansions_this_depth += 1
                    progressed = True
                    if not child.is_terminal:
                        next_frontier.append(child)
                if not progressed:
                    break
            frontier = next_frontier

        # Phase 2: UCB best-first refinement using any remaining (token, reader_call) budget.
        while budget.generated_tokens < cfg.budget_tokens and scorer.remaining_calls >= k_sel:
            expandable = [
                n
                for n in nodes
                if not n.is_terminal
                and len(n.token_ids) < cfg.max_note_tokens
                and (n.node_id == 0 or len(n.children_ids) < cfg.tree_branching)
            ]
            if not expandable:
                break

            def _ucb(n: _TreeNode) -> float:
                mean_v = n.value_sum / max(1, n.visits)
                explore = cfg.tree_ucb_c * math.sqrt(math.log(total_visits + 2.0) / (n.visits + 1.0))
                return mean_v + explore

            chosen = max(expandable, key=_ucb)
            if _expand(chosen) is None:
                break

        assert budget.generated_tokens <= cfg.budget_tokens
        assert budget.reader_scoring_calls <= max_calls
        final_pool = terminal_candidates if terminal_candidates else scored_nodes
        cfg_tree = SearchConfig(**{**asdict(cfg), "method": SearchMethod.TREE_SEARCH})
        return _finalize_search_result(
            reader_model, tokenizer, ex, final_pool, scored_nodes, baselines, cfg_tree, budget, be, device
        )


def run_search(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    ex: NoteExampleLike,
    cfg: SearchConfig,
    *,
    baselines: ExampleBaselines | None = None,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
    audit_hook: Callable[[str, str], None] | None = None,
) -> SearchResult:
    if cfg.method is SearchMethod.BEST_OF_N:
        return run_best_of_n_search(
            writer_model,
            reader_model,
            tokenizer,
            ex,
            cfg,
            baselines=baselines,
            device=device,
            seed=seed,
            backend=backend,
            audit_hook=audit_hook,
        )
    return run_tree_search(
        writer_model,
        reader_model,
        tokenizer,
        ex,
        cfg,
        baselines=baselines,
        device=device,
        seed=seed,
        backend=backend,
        audit_hook=audit_hook,
    )


# ---------------------------------------------------------------------------
# Evaluation Helpers (Zero-Search Single-Sample Writer & 6-Arm Aggregation)
# ---------------------------------------------------------------------------


def compute_amortized_breakeven_uses(
    mean_bg_tokens: float,
    mean_note_tokens: float,
    mean_writer_prompt_tokens: float,
) -> float | None:
    """Number of branch reuses before writing+reading `[Z, L]` beats re-reading `[B, L]`."""
    savings_per_use = mean_bg_tokens - mean_note_tokens
    if savings_per_use <= 1e-6:
        return None
    write_cost = mean_writer_prompt_tokens + mean_note_tokens
    return float(write_cost / savings_per_use)


def compute_compression_ratio(
    mean_note_tokens: float,
    mean_bg_tokens: float,
) -> float | None:
    """Token compression ratio `|Z| / |B|` (`None` when background length is zero)."""
    if mean_bg_tokens <= 1e-6:
        return None
    return float(mean_note_tokens / mean_bg_tokens)


def compute_verbatim_copy_metrics(
    note_ids: Sequence[int],
    bg_ids: Sequence[int],
) -> dict[str, Any]:
    """Read-only verbatim-copy telemetry comparing note tokens against background tokens.

    Computes token 1-4-gram precision, 2-4-gram token coverage, and longest contiguous
    common substring fraction (`longest_common_substring_frac`), matching `EXP-080` §3.3.
    """
    m = len(note_ids)
    b = len(bg_ids)
    precision: dict[str, float] = {}
    coverage: dict[str, float] = {}

    for n in (1, 2, 3, 4):
        key = str(n)
        if m < n or b < n:
            precision[key] = 0.0
            if n >= 2:
                coverage[key] = 0.0
            continue
        bg_ngrams = {tuple(bg_ids[i : i + n]) for i in range(b - n + 1)}
        matched_starts = [
            i for i in range(m - n + 1) if tuple(note_ids[i : i + n]) in bg_ngrams
        ]
        precision[key] = float(len(matched_starts) / (m - n + 1))
        if n >= 2:
            covered = [False] * m
            for start in matched_starts:
                for pos in range(start, start + n):
                    covered[pos] = True
            coverage[key] = float(sum(covered) / m)

    if m == 0 or b == 0:
        lcs_frac = 0.0
    else:
        prev = [0] * (b + 1)
        best = 0
        for tok_n in note_ids:
            curr = [0] * (b + 1)
            for j, tok_b in enumerate(bg_ids):
                if tok_n == tok_b:
                    val = prev[j] + 1
                    curr[j + 1] = val
                    if val > best:
                        best = val
            prev = curr
        lcs_frac = float(best / m)

    return {
        "copy_ngram_precision": precision,
        "copy_token_coverage": coverage,
        "longest_common_substring_frac": lcs_frac,
    }


def _aggregate_verbatim_copy_metrics(
    per_example: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if not per_example:
        return compute_verbatim_copy_metrics((), ())
    return {
        "copy_ngram_precision": {
            str(n): float(np.mean([item["copy_ngram_precision"][str(n)] for item in per_example]))
            for n in (1, 2, 3, 4)
        },
        "copy_token_coverage": {
            str(n): float(np.mean([item["copy_token_coverage"][str(n)] for item in per_example]))
            for n in (2, 3, 4)
        },
        "longest_common_substring_frac": float(
            np.mean([item["longest_common_substring_frac"] for item in per_example])
        ),
    }


def _both_branches_beat_local_bit(arms: dict[str, NoteArmScoresLike]) -> str:
    if not arms:
        return "0"
    ok = all(a.note_matched.total_logprob > a.local_only.total_logprob for a in arms.values())
    return "1" if ok else "0"


def _both_branches_beat_literal_bit(arms: dict[str, NoteArmScoresLike]) -> str:
    if not arms:
        return "0"
    ok = all(a.note_matched.total_logprob > a.literal_excerpt.total_logprob for a in arms.values())
    return "1" if ok else "0"


def evaluate_writer_on_split(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExampleLike],
    *,
    max_note_tokens: int,
    greedy_eval: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
) -> dict[str, Any]:
    """Evaluate single-sample test-time writer (ZERO search) across all 6 reader arms."""
    be = backend or load_default_backend()
    dev = _model_device(writer_model, device)
    dev_s = str(dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    records: list[dict[str, Any]] = []
    notes: list[str] = []
    note_lens: list[int] = []
    bg_lens: list[int] = []
    prompt_lens: list[int] = []
    copy_metrics_list: list[dict[str, Any]] = []
    both_local_bits: list[str] = []
    both_lit_bits: list[str] = []
    eval_budget = BudgetLedger()

    with _inference_eval_mode(writer_model, reader_model):
        for ex in examples:
            p_match = format_writer_prompt(ex.background, ex.domain)
            p_cf = format_writer_prompt(ex.counterfactual_background, ex.domain)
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
            eval_budget.eval_reader_scoring_calls += 6 * len(ex.branches)
            lit_text = be.make_literal_excerpt(ex.background, len(note_text.strip()))
            for br in ex.branches:
                tgt_len = len(tokenizer.encode(br.target, add_special_tokens=False))
                for n_arg, b_arg in (
                    (None, None),
                    (None, ex.background),
                    (lit_text, None),
                    (note_text, None),
                    (cf_text, None),
                    (note_text, ex.background),
                ):
                    p_str = be.format_reader_prompt(n_arg, b_arg, br.local_prefix)
                    eval_budget.eval_reader_input_tokens += (
                        len(tokenizer.encode(p_str, add_special_tokens=False)) + tgt_len
                    )

            arms = be.evaluate_note_arms(reader_model, tokenizer, ex, note_text, cf_text, device=dev_s)
            records.append({"example_id": ex.example_id, "arms": arms, "metadata": dict(ex.metadata)})
            notes.append(note_text)
            note_lens.append(len(note_ids))
            bg_ids = tokenizer.encode(ex.background, add_special_tokens=False)
            bg_lens.append(len(bg_ids))
            copy_metrics_list.append(compute_verbatim_copy_metrics(note_ids, bg_ids))
            prompt_lens.append(len(ids_match))
            both_local_bits.append(_both_branches_beat_local_bit(arms))
            both_lit_bits.append(_both_branches_beat_literal_bit(arms))

    summary = be.summarize_eval_records(records)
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
            "compression_ratio_tokens": compute_compression_ratio(mean_note_tok, mean_bg_tok),
            "amortized_breakeven_uses": compute_amortized_breakeven_uses(
                mean_bg_tok, mean_note_tok, mean_prompt_tok
            ),
        },
        "verbatim_copy_metrics": _aggregate_verbatim_copy_metrics(copy_metrics_list),
        "bits": {
            "both_branches_beat_local": "".join(both_local_bits),
            "both_branches_beat_literal": "".join(both_lit_bits),
        },
        "eval_budget": eval_budget.to_dict(count_model_params(reader_model)),
    }


def run_stage1_comparison(
    writer_model: nn.Module,
    reader_model: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExampleLike],
    base_cfg: SearchConfig,
    *,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
    methods: Sequence[SearchMethod] = (SearchMethod.BEST_OF_N, SearchMethod.TREE_SEARCH),
    objectives: Sequence[SelectionObjective] = (
        SelectionObjective.SINGLE_BRANCH,
        SelectionObjective.MULTI_BRANCH,
    ),
) -> dict[str, Any]:
    """Run matched-budget Stage 1 matrix: {BEST_OF_N, TREE_SEARCH} x {SINGLE_BRANCH, MULTI_BRANCH}."""
    be = backend or load_default_backend()
    dev = torch.device(device)
    dev_s = str(dev)
    reader_model.eval()
    n_params = count_model_params(reader_model)

    # Precompute shared baselines once per example (exact apples-to-apples).
    baselines_by_id: dict[str, ExampleBaselines] = {
        ex.example_id: compute_example_baselines(
            reader_model,
            tokenizer,
            ex,
            max_note_chars=base_cfg.max_note_tokens * 4,
            device=dev,
            backend=be,
        )
        for ex in examples
    }

    # Check DE-007 background dependence before interpreting search gains.
    full_minus_local_vals: list[float] = []
    for ex in examples:
        bl = baselines_by_id[ex.example_id]
        for br in ex.branches:
            full_minus_local_vals.append(
                bl.full_branch_scores[br.branch_id] - bl.local_branch_scores[br.branch_id]
            )
    mean_bg_dep = float(np.mean(full_minus_local_vals)) if full_minus_local_vals else 0.0

    # Measure background and writer-prompt token lengths once for exact |Z|/|B| reporting.
    bg_ids_by_id: dict[str, list[int]] = {
        ex.example_id: tokenizer.encode(ex.background, add_special_tokens=False)
        for ex in examples
    }
    bg_lens = [len(bg_ids_by_id[ex.example_id]) for ex in examples]
    prompt_lens = [
        len(tokenizer.encode(format_writer_prompt(ex.background, ex.domain), add_special_tokens=False))
        for ex in examples
    ]
    mean_bg_tok = float(np.mean(bg_lens)) if bg_lens else 0.0
    mean_prompt_tok = float(np.mean(prompt_lens)) if prompt_lens else 0.0

    # Pre-generate one counterfactual note per example (fixed across cells for clean swap comparison).
    cf_notes: dict[str, str] = {}
    cf_gen = torch.Generator(device=_model_device(writer_model, dev))
    cf_gen.manual_seed(seed + 9991)
    with _inference_eval_mode(writer_model, reader_model):
        for ex in examples:
            cf_prompt_ids = tokenizer.encode(
                format_writer_prompt(ex.counterfactual_background, ex.domain), add_special_tokens=False
            )
            cf_toks, _, _ = generate_token_continuation(
                writer_model,
                tokenizer,
                cf_prompt_ids,
                base_cfg.max_note_tokens,
                temperature=base_cfg.temperature,
                top_p=base_cfg.top_p,
                greedy=True,
                device=dev,
                generator=cf_gen,
            )
            cf_notes[ex.example_id] = decode_note_ids(tokenizer, cf_toks)

    cells: dict[str, Any] = {}
    for m_idx, method in enumerate(methods):
        for o_idx, objective in enumerate(objectives):
            cell_key = f"{method.value}__{objective.value}"
            cell_cfg = SearchConfig(
                method=method,
                selection_objective=objective,
                multi_branch_agg=base_cfg.multi_branch_agg,
                placement_mode=base_cfg.placement_mode,
                budget_tokens=base_cfg.budget_tokens,
                max_note_tokens=base_cfg.max_note_tokens,
                max_reader_calls=base_cfg.max_reader_calls,
                temperature=base_cfg.temperature,
                top_p=base_cfg.top_p,
                tree_depth=base_cfg.tree_depth,
                tree_branching=base_cfg.tree_branching,
                tree_beam_width=base_cfg.tree_beam_width,
                tree_ucb_c=base_cfg.tree_ucb_c,
            )
            agg_budget = BudgetLedger()
            records: list[dict[str, Any]] = []
            adv_ref_vals: list[float] = []
            adv_lit_vals: list[float] = []
            unseen_vals: list[float] = []
            selected_b0_gains: list[float] = []
            score_stds: list[float] = []
            unique_fracs: list[float] = []
            best_note_lens: list[int] = []
            copy_metrics_list: list[dict[str, Any]] = []

            for e_idx, ex in enumerate(examples):
                res = run_search(
                    writer_model,
                    reader_model,
                    tokenizer,
                    ex,
                    cell_cfg,
                    baselines=baselines_by_id[ex.example_id],
                    device=dev,
                    seed=seed + 1000 * m_idx + 100 * o_idx + e_idx,
                    backend=be,
                )
                agg_budget.add(res.budget)
                adv_ref_vals.append(res.best_advantage_vs_ref)
                adv_lit_vals.append(res.best_advantage_vs_literal)
                score_stds.append(res.score_std)
                unique_fracs.append(res.unique_note_fraction)
                best_note_lens.append(len(res.best_candidate.note_token_ids))
                copy_metrics_list.append(
                    compute_verbatim_copy_metrics(
                        res.best_candidate.note_token_ids, bg_ids_by_id[ex.example_id]
                    )
                )
                b0_id = ex.branches[0].branch_id
                selected_b0_gains.append(res.best_candidate.branch_gains_vs_ref[b0_id])
                if res.best_candidate.unseen_branch_mean_gain is not None:
                    unseen_vals.append(res.best_candidate.unseen_branch_mean_gain)

                arms = be.evaluate_note_arms(
                    reader_model, tokenizer, ex, res.best_candidate.note, cf_notes[ex.example_id], device=dev_s
                )
                records.append({"example_id": ex.example_id, "arms": arms, "metadata": dict(ex.metadata)})

            summary = be.summarize_eval_records(records)
            n_ex = max(1, len(examples))
            mean_note_tok = float(np.mean(best_note_lens)) if best_note_lens else 0.0
            cells[cell_key] = {
                "method": method.value,
                "selection_objective": objective.value,
                "placement_mode": base_cfg.placement_mode.value,
                "n_examples": len(examples),
                "mean_best_advantage_vs_ref": float(np.mean(adv_ref_vals)) if adv_ref_vals else 0.0,
                "mean_best_advantage_vs_literal": float(np.mean(adv_lit_vals)) if adv_lit_vals else 0.0,
                "frac_positive_margin": float(np.mean([a > 0.0 for a in adv_ref_vals])) if adv_ref_vals else 0.0,
                "mean_selected_branch0_gain": float(np.mean(selected_b0_gains)) if selected_b0_gains else 0.0,
                "mean_unseen_sibling_gain": float(np.mean(unseen_vals)) if unseen_vals else None,
                "hindsight_branch0_minus_unseen": (
                    float(np.mean(selected_b0_gains) - np.mean(unseen_vals)) if unseen_vals else None
                ),
                "mean_candidate_score_std": float(np.mean(score_stds)) if score_stds else 0.0,
                "zero_var_frac": float(np.mean([s <= 1e-8 for s in score_stds])) if score_stds else 1.0,
                "mean_unique_note_fraction": float(np.mean(unique_fracs)) if unique_fracs else 0.0,
                "mean_note_tokens": mean_note_tok,
                "mean_background_tokens": mean_bg_tok,
                "compression_ratio_tokens": compute_compression_ratio(mean_note_tok, mean_bg_tok),
                "amortized_breakeven_uses": compute_amortized_breakeven_uses(
                    mean_bg_tok, mean_note_tok, mean_prompt_tok
                ),
                "verbatim_copy_metrics": _aggregate_verbatim_copy_metrics(copy_metrics_list),
                "mean_generated_tokens_per_example": float(agg_budget.generated_tokens / n_ex),
                "mean_reader_calls_per_example": float(agg_budget.reader_scoring_calls / n_ex),
                "budget": agg_budget.to_dict(n_params),
                "arm_summary": summary,
            }

    # Cross-cell diagnostic comparisons.
    comparisons: dict[str, Any] = {}
    bon_multi = cells.get("best_of_n__multi_branch")
    tree_multi = cells.get("tree_search__multi_branch")
    bon_single = cells.get("best_of_n__single_branch")
    tree_single = cells.get("tree_search__single_branch")

    if bon_multi and tree_multi:
        comparisons["tree_vs_bon_multi_branch"] = {
            "delta_mean_best_advantage_vs_ref": (
                float(tree_multi["mean_best_advantage_vs_ref"])
                - float(bon_multi["mean_best_advantage_vs_ref"])
            ),
            "delta_mean_log_gain_vs_local": (
                float(tree_multi["arm_summary"].get("mean_log_gain_vs_local", 0.0))
                - float(bon_multi["arm_summary"].get("mean_log_gain_vs_local", 0.0))
            ),
            "delta_mean_log_gain_full_plus_note_vs_full": (
                float(tree_multi["arm_summary"].get("mean_log_gain_full_plus_note_vs_full", 0.0))
                - float(bon_multi["arm_summary"].get("mean_log_gain_full_plus_note_vs_full", 0.0))
            ),
            "delta_both_branches_improve_rate": (
                float(tree_multi["arm_summary"].get("both_branches_improve_vs_local_rate", 0.0))
                - float(bon_multi["arm_summary"].get("both_branches_improve_vs_local_rate", 0.0))
            ),
            "delta_net_outcome_rate_vs_local": (
                float(tree_multi["arm_summary"].get("net_outcome_rate_vs_local", 0.0))
                - float(bon_multi["arm_summary"].get("net_outcome_rate_vs_local", 0.0))
            ),
            "tree_generated_tokens": tree_multi["budget"]["generated_tokens"],
            "bon_generated_tokens": bon_multi["budget"]["generated_tokens"],
            "tree_reader_calls": tree_multi["budget"]["reader_scoring_calls"],
            "bon_reader_calls": bon_multi["budget"]["reader_scoring_calls"],
        }
    if bon_single and bon_multi:
        comparisons["hindsight_overfitting_bon"] = {
            "single_branch_unseen_sibling_gain": bon_single["mean_unseen_sibling_gain"],
            "single_branch_hindsight_gap": bon_single["hindsight_branch0_minus_unseen"],
            "multi_branch_mean_log_gain_vs_local": bon_multi["arm_summary"].get("mean_log_gain_vs_local"),
            "single_branch_mean_log_gain_vs_local": bon_single["arm_summary"].get("mean_log_gain_vs_local"),
        }
    if tree_single and tree_multi:
        comparisons["hindsight_overfitting_tree"] = {
            "single_branch_unseen_sibling_gain": tree_single["mean_unseen_sibling_gain"],
            "single_branch_hindsight_gap": tree_single["hindsight_branch0_minus_unseen"],
            "multi_branch_mean_log_gain_vs_local": tree_multi["arm_summary"].get("mean_log_gain_vs_local"),
            "single_branch_mean_log_gain_vs_local": tree_single["arm_summary"].get("mean_log_gain_vs_local"),
        }

    return {
        "background_dependence_mean_full_minus_local": mean_bg_dep,
        "background_dependence_gate_passed": bool(mean_bg_dep > 0.0),
        "placement_mode": base_cfg.placement_mode.value,
        "budget_tokens_cap_per_example": base_cfg.budget_tokens,
        "max_note_tokens": base_cfg.max_note_tokens,
        "mean_background_tokens": mean_bg_tok,
        "min_background_tokens": int(min(bg_lens)) if bg_lens else 0,
        "max_background_tokens": int(max(bg_lens)) if bg_lens else 0,
        "planned_compression_ratio_cap": compute_compression_ratio(
            float(base_cfg.max_note_tokens), mean_bg_tok
        ),
        "cells": cells,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Stage 2: Frozen-Reader Expert Iteration (`ExIt`) + Matched-Step Control
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExItConfig:
    search: SearchConfig = field(default_factory=SearchConfig)
    num_rounds: int = 2
    filter_mode: FilterMode = FilterMode.POSITIVE_MARGIN
    margin_threshold: float = 0.0
    top_fraction: float = 0.5
    lr: float = 2e-5
    weight_decay: float = 0.01
    batch_size: int = 4
    sft_epochs: int = 1
    max_steps_per_round: int = 20
    grad_clip: float = 1.0
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    share_frozen_reader_base: bool = False
    greedy_eval: bool = True


@dataclass(frozen=True)
class FilteredNoteItem:
    example_id: str
    prompt_ids: tuple[int, ...]
    note_ids: tuple[int, ...]
    advantage: float
    weight: float
    hit_eos: bool = False


def _append_eos_for_sft(
    note_ids: list[int],
    tokenizer: Any,
    *,
    hit_eos: bool,
    max_note_tokens: int | None = None,
) -> list[int]:
    eos_id = getattr(tokenizer, "eos_token_id", None)
    out = list(note_ids)
    should_eos = hit_eos or (max_note_tokens is not None and len(out) < max_note_tokens)
    if should_eos and eos_id is not None:
        eos_int = int(eos_id)
        if not out or out[-1] != eos_int:
            out.append(eos_int)
    return out


def filter_winning_notes(
    results: Sequence[SearchResult],
    examples_by_id: dict[str, NoteExampleLike],
    tokenizer: Any,
    *,
    filter_mode: FilterMode,
    margin_threshold: float = 0.0,
    top_fraction: float = 0.5,
    max_note_tokens: int | None = None,
) -> list[FilteredNoteItem]:
    """Filter/weight search-winning notes `(writer_prompt(B) -> z*)` for writer SFT."""
    positive: list[tuple[SearchResult, list[int], list[int], bool]] = []
    for res in results:
        if res.best_advantage_vs_ref <= margin_threshold:
            continue
        hit_eos = bool(res.best_candidate.hit_eos)
        note_ids = _append_eos_for_sft(
            list(res.best_candidate.note_token_ids),
            tokenizer,
            hit_eos=hit_eos,
            max_note_tokens=max_note_tokens,
        )
        if not note_ids:
            continue
        ex = examples_by_id[res.example_id]
        prompt_ids = tokenizer.encode(format_writer_prompt(ex.background, ex.domain), add_special_tokens=False)
        positive.append((res, prompt_ids, note_ids, hit_eos))

    if not positive:
        return []

    if filter_mode is FilterMode.TOP_FRACTION:
        positive.sort(key=lambda item: item[0].best_advantage_vs_ref, reverse=True)
        keep = max(1, int(math.ceil(len(positive) * max(0.05, min(1.0, top_fraction)))))
        positive = positive[:keep]
        return [
            FilteredNoteItem(
                example_id=r.example_id,
                prompt_ids=tuple(p),
                note_ids=tuple(n),
                advantage=float(r.best_advantage_vs_ref),
                weight=1.0,
                hit_eos=he,
            )
            for r, p, n, he in positive
        ]

    if filter_mode is FilterMode.ADVANTAGE_WEIGHTED:
        mean_adv = float(np.mean([r.best_advantage_vs_ref for r, _, _, _ in positive]))
        denom = max(mean_adv, 1e-6)
        return [
            FilteredNoteItem(
                example_id=r.example_id,
                prompt_ids=tuple(p),
                note_ids=tuple(n),
                advantage=float(r.best_advantage_vs_ref),
                weight=float(r.best_advantage_vs_ref / denom),
                hit_eos=he,
            )
            for r, p, n, he in positive
        ]

    return [
        FilteredNoteItem(
            example_id=r.example_id,
            prompt_ids=tuple(p),
            note_ids=tuple(n),
            advantage=float(r.best_advantage_vs_ref),
            weight=1.0,
            hit_eos=he,
        )
        for r, p, n, he in positive
    ]


def sft_writer_step(
    writer_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[FilteredNoteItem],
    *,
    pad_id: int,
    device: str | torch.device,
    grad_clip: float = 1.0,
    restore_eval: bool = True,
) -> tuple[float, int]:
    """One supervised NLL step on `(writer_prompt(B) -> z)` masking prompt & pad tokens."""
    dev = torch.device(device)
    max_pos = _model_max_positions(writer_model)
    if not writer_model.training:
        writer_model.train()
    cfg = getattr(writer_model, "config", None)
    prev_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False

    try:
        seqs: list[list[int]] = []
        note_starts: list[int] = []
        weights: list[float] = []
        total_real_tokens = 0

        for item in batch:
            p_ids = list(item.prompt_ids)
            n_ids = list(item.note_ids)
            if not n_ids:
                continue
            if len(p_ids) + len(n_ids) > max_pos:
                keep_p = max(1, max_pos - len(n_ids))
                p_ids = p_ids[-keep_p:]
                n_ids = n_ids[: max(1, max_pos - len(p_ids))]
            full = p_ids + n_ids
            seqs.append(full)
            note_starts.append(len(p_ids))
            weights.append(max(1e-6, float(item.weight)))
            total_real_tokens += len(full)

        if not seqs:
            return 0.0, 0

        max_len = max(len(s) for s in seqs)
        bsz = len(seqs)
        input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=dev)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=dev)

        for i, (seq, start) in enumerate(zip(seqs, note_starts)):
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long, device=dev)
            attn_mask[i, :seq_len] = 1
            labels[i, start:seq_len] = input_ids[i, start:seq_len]

        optimizer.zero_grad(set_to_none=True)
        fwd_params = set(inspect.signature(writer_model.forward).parameters.keys())
        if "attention_mask" in fwd_params and "use_cache" in fwd_params:
            out = writer_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        elif "attention_mask" in fwd_params:
            out = writer_model(input_ids=input_ids, attention_mask=attn_mask)
        else:
            out = writer_model(input_ids=input_ids)

        shift_logits = out.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(bsz, -1)
        valid = (shift_labels != -100).float()
        denom = valid.sum(dim=1).clamp(min=1.0)
        per_ex_loss = (per_tok * valid).sum(dim=1) / denom
        w_tensor = torch.tensor(weights, dtype=torch.float32, device=dev)
        loss = (per_ex_loss * w_tensor).sum() / w_tensor.sum()

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite writer SFT loss: {loss_val}")

        loss.backward()
        trainable = [p for p in writer_model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss_val, total_real_tokens
    finally:
        if cfg is not None and prev_use_cache is not None:
            cfg.use_cache = prev_use_cache
        if restore_eval and writer_model.training:
            writer_model.eval()


def _run_sft_steps(
    writer_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    pool: Sequence[FilteredNoteItem],
    *,
    n_steps: int,
    batch_size: int,
    pad_id: int,
    device: str | torch.device,
    grad_clip: float,
    rng: random.Random,
) -> tuple[list[float], int]:
    losses: list[float] = []
    train_tokens = 0
    if n_steps <= 0 or not pool:
        if writer_model.training:
            writer_model.eval()
        return losses, train_tokens
    pool_list = list(pool)
    if not writer_model.training:
        writer_model.train()
    try:
        for _ in range(n_steps):
            if len(pool_list) >= batch_size:
                batch = rng.sample(pool_list, k=batch_size)
            else:
                batch = [rng.choice(pool_list) for _ in range(batch_size)]
            lv, n_tok = sft_writer_step(
                writer_model,
                optimizer,
                batch,
                pad_id=pad_id,
                device=device,
                grad_clip=grad_clip,
                restore_eval=False,
            )
            losses.append(lv)
            train_tokens += n_tok
    finally:
        if writer_model.training:
            writer_model.eval()
        optimizer.zero_grad(set_to_none=True)
    return losses, train_tokens


def _sample_unfiltered_control_pool(
    control_writer: nn.Module,
    tokenizer: Any,
    examples: Sequence[NoteExampleLike],
    *,
    max_note_tokens: int,
    temperature: float,
    top_p: float,
    device: str | torch.device,
    seed: int,
) -> tuple[list[FilteredNoteItem], int]:
    """Sample one unfiltered note per train example (no reader scoring or selection)."""
    gen = torch.Generator(device=_model_device(control_writer, device))
    gen.manual_seed(seed)
    pool: list[FilteredNoteItem] = []
    gen_tokens = 0
    with _inference_eval_mode(control_writer):
        for ex in examples:
            prompt_ids = tokenizer.encode(format_writer_prompt(ex.background, ex.domain), add_special_tokens=False)
            note_ids, steps_used, hit_eos = generate_token_continuation(
                control_writer,
                tokenizer,
                prompt_ids,
                max_note_tokens,
                temperature=temperature,
                top_p=top_p,
                greedy=False,
                device=device,
                generator=gen,
            )
            gen_tokens += steps_used
            sft_ids = _append_eos_for_sft(
                note_ids, tokenizer, hit_eos=hit_eos, max_note_tokens=max_note_tokens
            )
            if not sft_ids:
                # Guarantee non-empty control pool even if tokenizer has no eos_token_id.
                eos_fallback = int(getattr(tokenizer, "eos_token_id", 0) or 0)
                sft_ids = [eos_fallback]
            pool.append(
                FilteredNoteItem(
                    example_id=ex.example_id,
                    prompt_ids=tuple(prompt_ids),
                    note_ids=tuple(sft_ids),
                    advantage=0.0,
                    weight=1.0,
                    hit_eos=hit_eos,
                )
            )
    return pool, gen_tokens


def run_stage2_exit(
    base_writer: nn.Module,
    reader_model: nn.Module | None,
    tokenizer: Any,
    train_examples: Sequence[NoteExampleLike],
    eval_examples: Sequence[NoteExampleLike],
    cfg: ExItConfig,
    *,
    device: str | torch.device = "cpu",
    seed: int = 0,
    backend: SearchNotesBackend | None = None,
    mutate_base_writer_in_place: bool = False,
) -> dict[str, Any]:
    """Run Frozen-Reader Expert Iteration (`ExIt`) + Matched-Step Unfiltered-Note SFT Control.

    Reader immutability is cryptographically verified (SHA-256 + zero-grad assertion)
    before, during, and after every round.
    """
    be = backend or load_default_backend()
    dev = torch.device(device)
    pad_id = int(getattr(tokenizer, "pad_token_id", getattr(tokenizer, "eos_token_id", 0)) or 0)
    examples_by_id = {ex.example_id: ex for ex in train_examples}

    # Prepare writer(s) and strictly frozen reader.
    shared_lora_mode = bool(cfg.use_lora and cfg.share_frozen_reader_base)
    if shared_lora_mode:
        # Single-copy VRAM-efficient mode: one frozen base model + two tiny CPU LoRA adapter dicts.
        shared_model = base_writer.to(dev) if mutate_base_writer_in_place else copy.deepcopy(base_writer).to(dev)
        torch.manual_seed(seed)
        if has_lora_adapters(shared_model):
            reset_all_lora(shared_model)
        else:
            inject_writer_lora(shared_model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        init_lora = get_lora_state_dict(shared_model)
        exit_lora_state = copy.deepcopy(init_lora)
        ctrl_lora_state = copy.deepcopy(init_lora)
        active_reader: nn.Module = FrozenLoRABaseReader(shared_model)
        reader_sha_before = freeze_model_strict(active_reader)
        exit_writer = shared_model
        control_writer = shared_model
        exit_opt: torch.optim.Optimizer | None = None  # created per round after adapter load
        ctrl_opt: torch.optim.Optimizer | None = None
    else:
        if reader_model is None:
            active_reader = copy.deepcopy(base_writer).to(dev)
        else:
            active_reader = reader_model.to(dev)
        reader_sha_before = freeze_model_strict(active_reader)

        exit_writer = copy.deepcopy(base_writer).to(dev)
        control_writer = copy.deepcopy(base_writer).to(dev)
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
        exit_lora_state = {}
        ctrl_lora_state = {}

    n_params = count_model_params(active_reader)

    # Precompute fixed train baselines once on frozen reader.
    train_baselines: dict[str, ExampleBaselines] = {
        ex.example_id: compute_example_baselines(
            active_reader,
            tokenizer,
            ex,
            max_note_chars=cfg.search.max_note_tokens * 4,
            device=dev,
            backend=be,
        )
        for ex in train_examples
    }

    # Round 0 (Base Untrained Writer) zero-search evaluation on held-out split.
    if shared_lora_mode:
        load_lora_state_dict(exit_writer, exit_lora_state)
    base_eval = evaluate_writer_on_split(
        exit_writer,
        active_reader,
        tokenizer,
        eval_examples,
        max_note_tokens=cfg.search.max_note_tokens,
        greedy_eval=cfg.greedy_eval,
        temperature=cfg.search.temperature,
        top_p=cfg.search.top_p,
        device=dev,
        seed=seed + 5000,
        backend=be,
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

        # 1. Search with current ExIt writer on train split.
        if shared_lora_mode:
            load_lora_state_dict(exit_writer, exit_lora_state)
        search_results: list[SearchResult] = []
        for e_idx, ex in enumerate(train_examples):
            res = run_search(
                exit_writer,
                active_reader,
                tokenizer,
                ex,
                cfg.search,
                baselines=train_baselines[ex.example_id],
                device=dev,
                seed=seed + 10000 * (round_idx + 1) + e_idx,
                backend=be,
            )
            search_results.append(res)
            round_exit_budget.add(res.budget)

        # 2. Filter winning notes (preserving EOS supervision on concise notes).
        selected = filter_winning_notes(
            search_results,
            examples_by_id,
            tokenizer,
            filter_mode=cfg.filter_mode,
            margin_threshold=cfg.margin_threshold,
            top_fraction=cfg.top_fraction,
            max_note_tokens=cfg.search.max_note_tokens,
        )
        if selected:
            n_steps = min(
                cfg.max_steps_per_round,
                max(1, int(math.ceil(len(selected) * cfg.sft_epochs / max(1, cfg.batch_size)))),
            )
        else:
            n_steps = 0

        # 3. Update ExIt writer on filtered search winners.
        rng_exit = random.Random(seed + 20000 + round_idx)
        if shared_lora_mode:
            load_lora_state_dict(exit_writer, exit_lora_state)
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
        if shared_lora_mode:
            exit_lora_state = get_lora_state_dict(exit_writer)
            exit_opt = None
        _clear_cuda_cache(dev)

        # 4. Update matched-step unfiltered control writer (`random_notes` SFT).
        if shared_lora_mode:
            load_lora_state_dict(control_writer, ctrl_lora_state)
        ctrl_pool, ctrl_gen_tok = _sample_unfiltered_control_pool(
            control_writer,
            tokenizer,
            train_examples,
            max_note_tokens=cfg.search.max_note_tokens,
            temperature=cfg.search.temperature,
            top_p=cfg.search.top_p,
            device=dev,
            seed=seed + 30000 + round_idx,
        )
        round_ctrl_budget.generated_tokens += ctrl_gen_tok
        rng_ctrl = random.Random(seed + 20000 + round_idx)
        if shared_lora_mode:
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
        if shared_lora_mode:
            ctrl_lora_state = get_lora_state_dict(control_writer)
            ctrl_opt = None
        _clear_cuda_cache(dev)

        assert len(exit_losses) == len(ctrl_losses), "Matched-step invariant violated"

        # 5. Cryptographically assert frozen reader immutability before eval!
        assert_model_frozen(active_reader, reader_sha_before)

        # 6. Zero-search test-time evaluation on held-out split for BOTH writers.
        if shared_lora_mode:
            load_lora_state_dict(exit_writer, exit_lora_state)
        exit_eval = evaluate_writer_on_split(
            exit_writer,
            active_reader,
            tokenizer,
            eval_examples,
            max_note_tokens=cfg.search.max_note_tokens,
            greedy_eval=cfg.greedy_eval,
            temperature=cfg.search.temperature,
            top_p=cfg.search.top_p,
            device=dev,
            seed=seed + 5000,
            backend=be,
        )
        _clear_cuda_cache(dev)
        if shared_lora_mode:
            load_lora_state_dict(control_writer, ctrl_lora_state)
        ctrl_eval = evaluate_writer_on_split(
            control_writer,
            active_reader,
            tokenizer,
            eval_examples,
            max_note_tokens=cfg.search.max_note_tokens,
            greedy_eval=cfg.greedy_eval,
            temperature=cfg.search.temperature,
            top_p=cfg.search.top_p,
            device=dev,
            seed=seed + 5000,
            backend=be,
        )
        _clear_cuda_cache(dev)

        cumulative_exit_budget.add(round_exit_budget)
        cumulative_ctrl_budget.add(round_ctrl_budget)

        zero_var_frac = float(np.mean([r.score_std <= 1e-8 for r in search_results])) if search_results else 1.0
        boilerplate_collapse = bool(
            exit_eval["note_diversity"]["unique_note_fraction"] < 0.25 and len(eval_examples) >= 4
        )
        duplicate_note_collapse = bool(
            exit_eval["note_diversity"]["top_note_fraction"] > 0.50 and len(eval_examples) >= 4
        )
        rounds_history.append(
            {
                "round_idx": round_idx,
                "search_stats": {
                    "n_train": len(train_examples),
                    "n_selected": len(selected),
                    "selected_fraction": float(len(selected) / max(1, len(train_examples))),
                    "mean_best_advantage_vs_ref": float(
                        np.mean([r.best_advantage_vs_ref for r in search_results])
                    )
                    if search_results
                    else 0.0,
                    "mean_best_advantage_vs_literal": float(
                        np.mean([r.best_advantage_vs_literal for r in search_results])
                    )
                    if search_results
                    else 0.0,
                    "zero_var_frac": zero_var_frac,
                    "mean_unique_note_fraction": float(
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
                    "boilerplate_collapse": boilerplate_collapse,
                    "duplicate_note_collapse": duplicate_note_collapse,
                    "net_damage_vs_local": bool(
                        float(exit_eval["summary"].get("net_rescues_vs_local", 0)) <= 0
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

    final_exit_eval = rounds_history[-1]["exit_eval"] if rounds_history else base_eval
    final_ctrl_eval = rounds_history[-1]["control_eval"] if rounds_history else base_eval

    mcnemar_summary: dict[str, Any] = {}
    eb = final_exit_eval["bits"]["both_branches_beat_local"]
    bb = base_eval["bits"]["both_branches_beat_local"]
    cb = final_ctrl_eval["bits"]["both_branches_beat_local"]
    if eb and len(eb) == len(bb):
        mcnemar_summary["exit_vs_base_both_branches"] = dict(mcnemar_exact_bits(eb, bb))
        mcnemar_summary["exit_vs_control_both_branches"] = dict(mcnemar_exact_bits(eb, cb))

    return {
        "search_method": cfg.search.method.value,
        "selection_objective": cfg.search.selection_objective.value,
        "placement_mode": cfg.search.placement_mode.value,
        "filter_mode": cfg.filter_mode.value,
        "use_lora": cfg.use_lora,
        "share_frozen_reader_base": shared_lora_mode,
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
        "final_exit_writer_eval": final_exit_eval,
        "final_control_writer_eval": final_ctrl_eval,
        "rounds": rounds_history,
        "comparisons": {
            "exit_minus_base_mean_log_gain_vs_local": (
                float(final_exit_eval["summary"].get("mean_log_gain_vs_local", 0.0))
                - float(base_eval["summary"].get("mean_log_gain_vs_local", 0.0))
            ),
            "exit_minus_control_mean_log_gain_vs_local": (
                float(final_exit_eval["summary"].get("mean_log_gain_vs_local", 0.0))
                - float(final_ctrl_eval["summary"].get("mean_log_gain_vs_local", 0.0))
            ),
            "exit_minus_base_net_rescues_vs_local": (
                float(final_exit_eval["summary"].get("net_rescues_vs_local", 0.0))
                - float(base_eval["summary"].get("net_rescues_vs_local", 0.0))
            ),
            "exit_minus_control_net_rescues_vs_local": (
                float(final_exit_eval["summary"].get("net_rescues_vs_local", 0.0))
                - float(final_ctrl_eval["summary"].get("net_rescues_vs_local", 0.0))
            ),
            "mcnemar": mcnemar_summary,
        },
        "cumulative_exit_budget": cumulative_exit_budget.to_dict(n_params),
        "cumulative_control_budget": cumulative_ctrl_budget.to_dict(n_params),
    }


# ---------------------------------------------------------------------------
# Dataset Loader & CLI Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateGeneratorOptions:
    """Typed passthrough options for `generate_state_tracking_dataset`."""

    min_events: int = 1
    max_events: int = 3
    n_objects: int = 2
    n_containers: int = 3
    n_distractors: int = 0

    @property
    def is_default(self) -> bool:
        return (
            self.min_events == 1
            and self.max_events == 3
            and self.n_objects == 2
            and self.n_containers == 3
            and self.n_distractors == 0
        )

    def as_kwargs(self) -> dict[str, int]:
        return {
            "min_events": self.min_events,
            "max_events": self.max_events,
            "n_objects": self.n_objects,
            "n_containers": self.n_containers,
            "n_distractors": self.n_distractors,
        }


def load_domain_datasets(
    domain_choice: DomainChoice,
    *,
    n_train: int,
    n_eval: int,
    seed: int,
    backend: SearchNotesBackend,
    state_options: StateGeneratorOptions | None = None,
) -> dict[str, tuple[list[Any], list[Any]]]:
    datasets: dict[str, tuple[list[Any], list[Any]]] = {}
    if domain_choice in (DomainChoice.STATE_TRACKING, DomainChoice.BOTH):
        if state_options is None or state_options.is_default:
            datasets[DomainChoice.STATE_TRACKING.value] = backend.generate_state_tracking_dataset(
                n_train=n_train, n_eval=n_eval, seed=seed
            )
        else:
            datasets[DomainChoice.STATE_TRACKING.value] = backend.generate_state_tracking_dataset(
                n_train=n_train, n_eval=n_eval, seed=seed, **state_options.as_kwargs()
            )
    if domain_choice in (DomainChoice.PYTHON_BG, DomainChoice.BOTH):
        # build_python_bg_dataset uses a ~75/25 train/eval file split; request enough total
        # examples so both tr[:n_train] and ev[:n_eval] receive their requested counts.
        req_total = max(n_train + n_eval, 4 * n_eval, int(math.ceil(n_train / 0.75)))
        tr, ev = backend.build_python_bg_dataset(max_examples=req_total, seed=seed)
        datasets[DomainChoice.PYTHON_BG.value] = (tr[:n_train], ev[:n_eval])
    return datasets


def _build_arm_rows(domains_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten domain Stage 1 / Stage 2 results into `log_experiment.py`-compatible `arms` list."""
    arms: list[dict[str, Any]] = []
    for dom_name, payload in domains_payload.items():
        if "stage1" in payload:
            for cell_key, cell in payload["stage1"]["cells"].items():
                s = cell["arm_summary"]
                arms.append(
                    {
                        "arm": f"{dom_name}:stage1:{cell_key}",
                        "stage": "stage1",
                        "domain": dom_name,
                        "mean_log_gain_vs_local": s.get("mean_log_gain_vs_local"),
                        "mean_log_gain_vs_literal": s.get("mean_log_gain_vs_literal"),
                        "both_branches_improve_vs_local_rate": s.get("both_branches_improve_vs_local_rate"),
                        "net_rescues_vs_local": s.get("net_rescues_vs_local"),
                        "targeted_swap_specificity": s.get("targeted_swap_specificity"),
                        "compression_ratio_tokens": cell.get("compression_ratio_tokens"),
                        "generated_tokens": cell["budget"]["generated_tokens"],
                        "reader_scoring_calls": cell["budget"]["reader_scoring_calls"],
                    }
                )
        if "stage2" in payload:
            s2 = payload["stage2"]
            for arm_label, ev_key in (
                ("base_writer", "base_writer_eval"),
                ("exit_writer", "final_exit_writer_eval"),
                ("random_notes_control", "final_control_writer_eval"),
            ):
                s = s2[ev_key]["summary"]
                arms.append(
                    {
                        "arm": f"{dom_name}:stage2:{arm_label}",
                        "stage": "stage2",
                        "domain": dom_name,
                        "mean_log_gain_vs_local": s.get("mean_log_gain_vs_local"),
                        "mean_log_gain_vs_literal": s.get("mean_log_gain_vs_literal"),
                        "both_branches_improve_vs_local_rate": s.get("both_branches_improve_vs_local_rate"),
                        "net_rescues_vs_local": s.get("net_rescues_vs_local"),
                        "targeted_swap_specificity": s.get("targeted_swap_specificity"),
                        "compression_ratio_tokens": s2[ev_key]["note_diversity"].get(
                            "compression_ratio_tokens"
                        ),
                        "unique_note_fraction": s2[ev_key]["note_diversity"]["unique_note_fraction"],
                    }
                )
    return arms


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-079: Search-Driven Expert Iteration for Verifier-Free Reusable Discrete Notes"
    )
    ap.add_argument("--mode", type=RunMode, choices=list(RunMode), default=RunMode.SMOKE)
    ap.add_argument("--domain", type=DomainChoice, choices=list(DomainChoice), default=DomainChoice.STATE_TRACKING)
    ap.add_argument("--model", type=str, default="tiny-gpt2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-tokens", type=int, default=128)
    ap.add_argument("--max-note-tokens", type=int, default=32)
    ap.add_argument("--max-reader-calls", type=int, default=0, help="0 = auto-matched to Best-of-N")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--output-json", type=str, default="")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--share-frozen-reader-base", action="store_true")
    ap.add_argument(
        "--placement",
        type=PlacementMode,
        choices=list(PlacementMode),
        default=PlacementMode.BACKGROUND_DELETED,
    )
    ap.add_argument(
        "--search-method",
        type=SearchMethod,
        choices=list(SearchMethod),
        default=SearchMethod.BEST_OF_N,
    )
    ap.add_argument(
        "--selection-objective",
        type=SelectionObjective,
        choices=list(SelectionObjective),
        default=SelectionObjective.MULTI_BRANCH,
    )
    ap.add_argument(
        "--multi-branch-agg",
        type=MultiBranchAgg,
        choices=list(MultiBranchAgg),
        default=MultiBranchAgg.SUM,
    )
    ap.add_argument(
        "--filter-mode",
        type=FilterMode,
        choices=list(FilterMode),
        default=FilterMode.POSITIVE_MARGIN,
    )
    ap.add_argument("--margin-threshold", type=float, default=0.0)
    ap.add_argument("--top-fraction", type=float, default=0.5)
    ap.add_argument("--tree-depth", type=int, default=2)
    ap.add_argument("--tree-branching", type=int, default=3)
    ap.add_argument("--tree-beam-width", type=int, default=2)
    ap.add_argument("--tree-ucb-c", type=float, default=1.0)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--max-steps-per-round", type=int, default=20)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--exp-id", type=str, default="EXP-079")
    ap.add_argument(
        "--stage1-single-cell",
        action="store_true",
        help="Run Stage 1 only for (--search-method, --selection-objective) instead of all 4 cells.",
    )
    ap.add_argument("--state-min-events", type=int, default=1)
    ap.add_argument("--state-max-events", type=int, default=3)
    ap.add_argument("--state-n-objects", type=int, default=2)
    ap.add_argument("--state-n-containers", type=int, default=3)
    ap.add_argument("--state-n-distractors", type=int, default=0)
    return ap.parse_args(argv)


def run_cli(
    args: argparse.Namespace, *, backend: SearchNotesBackend | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    be = backend or load_default_backend()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Apply lightweight CPU-friendly defaults in SMOKE mode.
    n_train = min(args.n_train, 4) if args.mode is RunMode.SMOKE else args.n_train
    n_eval = min(args.n_eval, 4) if args.mode is RunMode.SMOKE else args.n_eval
    max_note_tokens = min(args.max_note_tokens, 8) if args.mode is RunMode.SMOKE else args.max_note_tokens
    budget_tokens = min(args.budget_tokens, 32) if args.mode is RunMode.SMOKE else args.budget_tokens
    num_rounds = min(args.rounds, 2) if args.mode is RunMode.SMOKE else args.rounds
    max_steps = min(args.max_steps_per_round, 2) if args.mode is RunMode.SMOKE else args.max_steps_per_round

    model, tokenizer = load_model_and_tokenizer(args.model, seed=args.seed, device=device)
    freeze_model_strict(model)

    search_cfg = SearchConfig(
        method=args.search_method,
        selection_objective=args.selection_objective,
        multi_branch_agg=args.multi_branch_agg,
        placement_mode=args.placement,
        budget_tokens=budget_tokens,
        max_note_tokens=max_note_tokens,
        max_reader_calls=args.max_reader_calls if args.max_reader_calls > 0 else None,
        temperature=args.temperature,
        top_p=args.top_p,
        tree_depth=args.tree_depth,
        tree_branching=args.tree_branching,
        tree_beam_width=args.tree_beam_width,
        tree_ucb_c=args.tree_ucb_c,
    )
    exit_cfg = ExItConfig(
        search=search_cfg,
        num_rounds=num_rounds,
        filter_mode=args.filter_mode,
        margin_threshold=args.margin_threshold,
        top_fraction=args.top_fraction,
        lr=args.lr,
        batch_size=args.batch_size,
        sft_epochs=args.sft_epochs,
        max_steps_per_round=max_steps,
        use_lora=bool(args.use_lora),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        share_frozen_reader_base=bool(args.share_frozen_reader_base),
    )

    state_opts = StateGeneratorOptions(
        min_events=args.state_min_events,
        max_events=args.state_max_events,
        n_objects=args.state_n_objects,
        n_containers=args.state_n_containers,
        n_distractors=args.state_n_distractors,
    )
    datasets = load_domain_datasets(
        args.domain,
        n_train=n_train,
        n_eval=n_eval,
        seed=args.seed,
        backend=be,
        state_options=state_opts,
    )
    domains_out: dict[str, Any] = {
        dom_name: {"n_train": len(train_ex), "n_eval": len(eval_ex)}
        for dom_name, (train_ex, eval_ex) in datasets.items()
    }

    # Run Stage 1 across all requested domains directly on the single pristine model copy
    # (zero deepcopy / zero extra VRAM!).
    if args.mode in (RunMode.STAGE1, RunMode.SMOKE):
        s1_methods = (
            (search_cfg.method,)
            if args.stage1_single_cell
            else (SearchMethod.BEST_OF_N, SearchMethod.TREE_SEARCH)
        )
        s1_objectives = (
            (search_cfg.selection_objective,)
            if args.stage1_single_cell
            else (SelectionObjective.SINGLE_BRANCH, SelectionObjective.MULTI_BRANCH)
        )
        for dom_name, (_, eval_ex) in datasets.items():
            domains_out[dom_name]["stage1"] = run_stage1_comparison(
                model,
                model,
                tokenizer,
                eval_ex,
                search_cfg,
                device=device,
                seed=args.seed,
                backend=be,
                methods=s1_methods,
                objectives=s1_objectives,
            )

    # Run Stage 2 across domains. In shared-LoRA mode, inject LoRA in-place on `model` so GPU
    # holds only 1 base model copy; in full-FT mode, `model` itself serves as the frozen reader.
    if args.mode in (RunMode.STAGE2, RunMode.SMOKE):
        shared_lora = bool(exit_cfg.use_lora and exit_cfg.share_frozen_reader_base)
        for dom_name, (train_ex, eval_ex) in datasets.items():
            domains_out[dom_name]["stage2"] = run_stage2_exit(
                model,
                None if shared_lora else model,
                tokenizer,
                train_ex,
                eval_ex,
                exit_cfg,
                device=device,
                seed=args.seed,
                backend=be,
                mutate_base_writer_in_place=shared_lora,
            )

    elapsed = time.perf_counter() - t0
    exp_id = str(args.exp_id)
    exp_tag = exp_id.replace("-", "").upper()
    verdict = f"{exp_tag}_{args.mode.value.upper()}_COMPLETE"
    payload: dict[str, Any] = {
        "schema_type": "exp079_search_exit_notes",
        "exp_id": exp_id,
        "scope": f"{exp_tag.lower()}_{args.mode.value}_{args.domain.value}",
        "verdict": verdict,
        "hardware": f"{device.type.upper()} ({args.model})",
        "elapsed_seconds": round(elapsed, 4),
        "compute_hours": round(elapsed / 3600.0, 6),
        "config": {
            "mode": args.mode.value,
            "domain": args.domain.value,
            "model": args.model,
            "seed": args.seed,
            "placement": args.placement.value,
            "search_method": args.search_method.value,
            "selection_objective": args.selection_objective.value,
            "stage1_single_cell": bool(args.stage1_single_cell),
            "budget_tokens": budget_tokens,
            "max_note_tokens": max_note_tokens,
            "rounds": num_rounds,
            "use_lora": bool(args.use_lora),
            "share_frozen_reader_base": bool(args.share_frozen_reader_base),
            "n_train": n_train,
            "n_eval": n_eval,
            "state_min_events": state_opts.min_events,
            "state_max_events": state_opts.max_events,
            "state_n_objects": state_opts.n_objects,
            "state_n_containers": state_opts.n_containers,
            "state_n_distractors": state_opts.n_distractors,
        },
        "arms": _build_arm_rows(domains_out),
        "decision": {
            "verdict": verdict,
            "mode": args.mode.value,
            "domains_evaluated": list(domains_out.keys()),
        },
        "domains": domains_out,
    }

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    gc.collect()
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_cli(args)
    print(
        f"[EXP-079] {payload['decision']['verdict']} | domains={list(payload['domains'].keys())} "
        f"| arms={len(payload['arms'])} | elapsed={payload['elapsed_seconds']:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
