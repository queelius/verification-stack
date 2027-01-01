"""Self-contained acoustic frame sequence memoized-prefix log-likelihood scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def frame_log_likelihood(frame_id: int, position: int) -> float:
    """Deterministic frame transition log-likelihood at global sequence position."""
    base = -0.35 - 0.14 * ((frame_id * 3 + position * 5) % 11)
    return round(base, 6)


def score_sequence_with_memo_cache(
    frames: list[int],
    cached_prefix_len: int,
    query_positions: list[int],
) -> dict[int, float]:
    """Compute log-likelihoods at requested global positions using a prefix cache for positions < cached_prefix_len."""
    # Prefix cache stores precomputed log-likelihoods for [0, cached_prefix_len)
    cached_scores = [frame_log_likelihood(frames[p], p) for p in range(cached_prefix_len)]
    # Continuation pass computes only positions [cached_prefix_len, len(frames))
    cont_scores = [frame_log_likelihood(frames[p], p) for p in range(cached_prefix_len, len(frames))]
    out: dict[int, float] = {}
    for pos in query_positions:
        if pos < cached_prefix_len:
            out[pos] = cached_scores[pos]
        else:
            out[pos] = cont_scores[pos - cached_prefix_len]
    return out


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    frames = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7]
    query_pos = [6, 8, 10, 12, 13]
    cached_map = score_sequence_with_memo_cache(frames, cached_prefix_len=5, query_positions=query_pos)
    uncached_map = score_sequence_with_memo_cache(frames, cached_prefix_len=0, query_positions=query_pos)
    cached_nll = -sum(cached_map.values()) / len(cached_map)
    uncached_nll = -sum(uncached_map.values()) / len(uncached_map)
    result = {
        "sequence_len": len(frames),
        "cached_prefix_len": 5,
        "n_queried_positions": len(query_pos),
        "cached_continuation_nll": round(cached_nll, 6),
        "uncached_continuation_nll": round(uncached_nll, 6),
        "cache_minus_uncached_nll": round(cached_nll - uncached_nll, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
