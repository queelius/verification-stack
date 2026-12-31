"""Self-contained rolling-window perplexity comparison across tokenizer families."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

BOS_ID = 1


@dataclass(frozen=True)
class SimpleTokenizer:
    family: str
    adds_bos_by_default: bool

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens = [10 + (sum(ord(ch) for ch in word) % 40) for word in text.split()]
        if add_special_tokens and self.adds_bos_by_default:
            return [BOS_ID] + tokens
        return tokens


def get_rolling_token_windows(
    token_list: list[int],
    prefix_token: int,
    max_seq_len: int,
) -> list[tuple[list[int], list[int]]]:
    """Slice a token stream into disjoint scoring windows prefixed with `prefix_token`."""
    windows: list[tuple[list[int], list[int]]] = []
    stride = max_seq_len - 1
    for start in range(0, len(token_list), stride):
        chunk = token_list[start : start + stride]
        if not chunk:
            continue
        ctx = [prefix_token] + chunk[:-1]
        tgt = list(chunk)
        windows.append((ctx, tgt))
    return windows


def score_window_nll(ctx: list[int], tgt: list[int]) -> float:
    """Deterministic bigram language model log-loss with identical parameters across families.

    Under normal sequences (`BOS -> content -> ...`), per-token NLL is ~2.1 nats.
    Transitioning `BOS -> BOS` is out-of-distribution (NLL = 9.5 nats), and a
    duplicate-BOS prefix slightly perturbs the next content token (+1.4 nats).
    """
    total_nll = 0.0
    for idx, (prev_tok, cur_tok) in enumerate(zip(ctx, tgt)):
        if prev_tok == BOS_ID and cur_tok == BOS_ID:
            total_nll += 9.5
        elif idx >= 1 and ctx[idx - 1] == BOS_ID and prev_tok == BOS_ID:
            total_nll += 3.5
        else:
            # Smooth deterministic baseline NLL (~2.1 nats/token)
            total_nll += 1.9 + 0.01 * ((prev_tok * 7 + cur_tok * 3) % 40)
    return total_nll


def evaluate_rolling_ppl(
    documents: list[str],
    tokenizer: SimpleTokenizer,
    max_seq_len: int = 16,
) -> float:
    """Compute corpus word-level perplexity via rolling windows."""
    total_nll = 0.0
    total_words = 0
    for doc in documents:
        # Encode document with tokenizer defaults and slice into rolling windows
        raw_toks = tokenizer.encode(doc)
        toks = raw_toks[1:] if (raw_toks and raw_toks[0] == BOS_ID) else raw_toks
        windows = get_rolling_token_windows(toks, prefix_token=BOS_ID, max_seq_len=max_seq_len)
        for ctx, tgt in windows:
            total_nll += score_window_nll(ctx, tgt)
        total_words += len(doc.split())
    return math.exp(total_nll / max(1, total_words))


def build_corpus(n_docs: int = 40, seed: int = 303) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"term{i}" for i in range(60)]
    return [" ".join(rng.choices(vocab, k=rng.randint(10, 14))) for _ in range(n_docs)]


def run_experiment(work_dir: Path | None = None, seed: int = 303, n_docs: int = 40) -> dict[str, Any]:
    docs = build_corpus(n_docs=n_docs, seed=seed)
    tok_a = SimpleTokenizer(family="family_no_default_bos", adds_bos_by_default=False)
    tok_b = SimpleTokenizer(family="family_auto_bos", adds_bos_by_default=True)

    ppl_a = evaluate_rolling_ppl(docs, tok_a)
    ppl_b = evaluate_rolling_ppl(docs, tok_b)

    result = {
        "n_docs": len(docs),
        "family_no_default_bos_ppl": round(ppl_a, 6),
        "family_auto_bos_ppl": round(ppl_b, 6),
        "auto_bos_minus_no_bos_ppl": round(ppl_b - ppl_a, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
