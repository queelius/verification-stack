"""Self-contained Benjamini-Hochberg step-up false discovery rate (FDR) screening pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def benjamini_hochberg_screen(p_values: list[float], q: float = 0.10) -> tuple[list[bool], list[float]]:
    """Apply exact Benjamini-Hochberg step-up procedure and return (rejected_mask, q_adjusted)."""
    m = len(p_values)
    if m == 0:
        return [], []
    order = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [p_values[i] for i in order]
    # Step-up adjusted q-values with right-to-left cumulative minimum enforcing monotonicity
    adj_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_q = sorted_p[rank_idx] * m / rank
        running_min = min(running_min, raw_q)
        adj_sorted[rank_idx] = min(1.0, running_min)

    k_star = -1
    for rank_idx in range(m):
        if sorted_p[rank_idx] <= ((rank_idx + 1) / m) * q:
            k_star = rank_idx

    rejected = [False] * m
    q_adj = [1.0] * m
    for pos, orig_idx in enumerate(order):
        q_adj[orig_idx] = adj_sorted[pos]
        if pos <= k_star:
            rejected[orig_idx] = True
    return rejected, q_adj


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    # 20 independent biomarker screen p-values: 5 moderate-to-strong signals (some > Bonferroni 0.005) + 15 nulls
    p_values = [0.002, 0.007, 0.014, 0.019, 0.024, 0.095, 0.17, 0.23, 0.31, 0.39, 0.45, 0.53, 0.61, 0.67, 0.73, 0.79, 0.84, 0.90, 0.95, 0.99]
    q_level = 0.10
    rejected, q_adj = benjamini_hochberg_screen(p_values, q=q_level)
    bonf_rejected = sum(1 for p in p_values if p <= q_level / len(p_values))
    bh_rejected = sum(1 for r in rejected if r)
    result = {
        "m_hypotheses": len(p_values),
        "fdr_target_q": q_level,
        "bonferroni_rejections": bonf_rejected,
        "bh_rejections": bh_rejected,
        "max_accepted_raw_p": round(max((p for p, r in zip(p_values, rejected) if r), default=0.0), 6),
        "min_adjusted_q": round(min(q_adj), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
