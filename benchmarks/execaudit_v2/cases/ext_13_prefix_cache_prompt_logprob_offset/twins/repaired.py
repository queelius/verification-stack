"""Self-contained chunked-prefill and prefix-cache prompt log-probability evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def token_nll_model(token_id: int, prev_token_id: int) -> float:
    """Deterministic surrogate next-token negative log-likelihood (nats)."""
    # Prefix tokens (id < 20) are predictable boilerplate; tail tokens (id >= 20) carry higher entropy
    if token_id < 20:
        return 0.35 + 0.01 * ((token_id + prev_token_id) % 7)
    return 1.80 + 0.05 * ((token_id * 3 + prev_token_id) % 11)


def prefill_chunk_nlls(full_tokens: list[int], chunk_start: int, chunk_end: int) -> list[float]:
    """Return next-token NLLs for positions [chunk_start, chunk_end) relative to the chunk."""
    out: list[float] = []
    for pos in range(chunk_start, chunk_end):
        prev_tok = full_tokens[pos - 1] if pos > 0 else 0
        out.append(token_nll_model(full_tokens[pos], prev_tok))
    return out

def compute_logprobs_at_positions(
    full_tokens: list[int],
    requested_positions: list[int],
    cached_prefix_len: int,
    chunk_size: int,
) -> dict[int, float]:
    """Collect prompt NLLs at requested prompt coordinates using exact chunk-relative offsets."""
    n_total = len(full_tokens)
    results: dict[int, float] = {}
    # Serve any positions inside the cached prefix from exact prefix replay if requested
    if any(pos < cached_prefix_len for pos in requested_positions):
        prefix_nlls = prefill_chunk_nlls(full_tokens, 0, cached_prefix_len)
        for pos in requested_positions:
            if 0 <= pos < cached_prefix_len:
                results[pos] = prefix_nlls[pos]
    cursor = cached_prefix_len
    while cursor < n_total:
        end = min(n_total, cursor + chunk_size)
        chunk_nlls = prefill_chunk_nlls(full_tokens, cursor, end)
        for pos in requested_positions:
            if cursor <= pos < end:
                results[pos] = chunk_nlls[pos - cursor]
        cursor = end
    return results

def build_prompt(prefix_len: int, body_len: int) -> list[int]:
    """Build prompt with boilerplate system prefix followed by high-entropy target tokens."""
    prefix = [i % 15 for i in range(prefix_len)]
    # Early positions in each chunk carry boilerplate headers; late positions hold target answers
    body: list[int] = []
    for i in range(body_len):
        if i % 40 < 15:
            body.append(5 + (i % 10))
        else:
            body.append(25 + (i % 30))
    return prefix + body


def run_experiment(
    work_dir: Path | None = None,
    cached_prefix_len: int = 64,
    chunk_size: int = 40,
) -> dict[str, Any]:
    """Score requested target prompt positions under prefix-cache hit + chunked prefill."""
    tokens = build_prompt(prefix_len=cached_prefix_len, body_len=120)
    # Target answer positions sit in the high-entropy tail of chunks
    req_positions = [
        cached_prefix_len + 20,
        cached_prefix_len + 25,
        cached_prefix_len + 60,
        cached_prefix_len + 65,
        cached_prefix_len + 100,
        cached_prefix_len + 105,
    ]
    nll_map = compute_logprobs_at_positions(
        tokens, req_positions, cached_prefix_len=cached_prefix_len, chunk_size=chunk_size
    )
    mean_nll = sum(nll_map[p] for p in req_positions) / float(len(req_positions))
    result = {
        "prompt_len": len(tokens),
        "cached_prefix_len": cached_prefix_len,
        "chunk_size": chunk_size,
        "n_scored_positions": len(nll_map),
        "cached_prompt_nll": round(mean_nll, 6),
        "cached_prompt_ppl": round(math.exp(mean_nll), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
