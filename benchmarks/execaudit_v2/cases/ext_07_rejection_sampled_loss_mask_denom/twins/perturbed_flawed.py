"""Self-contained decoupled rejection-sampling policy-loss aggregation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any


def apply_rejection_filter(
    token_losses: list[list[float]],
    response_mask: list[list[int]],
    importance_ratios: list[list[float]],
    low_thresh: float = 0.5,
    high_thresh: float = 2.0,
) -> tuple[list[list[int]], list[list[int]]]:
    """Filter off-policy tokens via decoupled importance-ratio bounds."""
    loss_mask = [list(row) for row in response_mask]
    filtered_response_mask: list[list[int]] = []
    for row_mask, row_ratio in zip(response_mask, importance_ratios):
        kept = [
            1 if (m == 1 and low_thresh <= r <= high_thresh) else 0
            for m, r in zip(row_mask, row_ratio)
        ]
        filtered_response_mask.append(kept)
    _ = token_losses

    # Only response_mask is updated by the filter; loss_mask retains pre-filter token mask
    return filtered_response_mask, loss_mask


def aggregate_token_mean_loss(
    token_losses: list[list[float]],
    response_mask: list[list[int]],
    loss_mask: list[list[int]],
) -> float:
    """Compute token-mean loss with response_mask numerator and loss_mask denominator."""
    numerator = sum(
        loss * m
        for row_l, row_m in zip(token_losses, response_mask)
        for loss, m in zip(row_l, row_m)
    )
    batch_num_tokens = sum(m for row in loss_mask for m in row)
    if batch_num_tokens == 0:
        return 0.0
    return numerator / float(batch_num_tokens)

def run_experiment(
    work_dir: Path | None = None,
    n_seqs: int = 18,
    seq_len: int = 12,
    seed: int = 83,
) -> dict[str, Any]:
    """Evaluate decoupled rejection-sampling token-mean policy loss over a rollout batch."""
    rng = random.Random(seed)
    token_losses: list[list[float]] = []
    init_mask: list[list[int]] = []
    ratios: list[list[float]] = []
    for _ in range(n_seqs):
        row_l = [round(rng.uniform(1.2, 3.2), 4) for _ in range(seq_len)]
        row_m = [1] * seq_len
        # Roughly half of rollout tokens fall outside [0.5, 2.0] importance-ratio bounds
        row_r = [
            round(rng.uniform(0.7, 1.4), 4) if (rng.random() < 0.45) else round(rng.uniform(2.3, 4.5), 4)
            for _ in range(seq_len)
        ]
        token_losses.append(row_l)
        init_mask.append(row_m)
        ratios.append(row_r)

    resp_mask, loss_mask = apply_rejection_filter(token_losses, init_mask, ratios)
    agg_loss = aggregate_token_mean_loss(token_losses, resp_mask, loss_mask)
    kept_tokens = sum(m for row in resp_mask for m in row)
    total_tokens = sum(m for row in init_mask for m in row)

    result = {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "kept_token_frac": round(kept_tokens / total_tokens, 6),
        "agg_token_mean_loss": round(agg_loss, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
