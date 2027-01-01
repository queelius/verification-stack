"""Self-contained retrieval MRR release gate with signed-rank direction alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def signed_rank_stats(deltas: list[float]) -> tuple[float, float, float]:
    nz = [d for d in deltas if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0, 0.0, 0.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1]) == abs(indexed[i][1]):
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    r_pos = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    r_neg = sum(r for d, r in zip(nz, ranks) if d < 0.0)
    mean_w = n * (n + 1.0) / 4.0
    var_w = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0
    z = (abs(min(r_pos, r_neg) - mean_w) - 0.5) / math.sqrt(var_w)
    p_two = min(1.0, max(0.0, math.erfc(max(0.0, z) / math.sqrt(2.0))))
    return p_two, r_pos, r_neg


def approve_release(base_mrr: list[float], cand_mrr: list[float], alpha: float = 0.05) -> bool:
    deltas = [c - b for b, c in zip(base_mrr, cand_mrr)]
    mean_lift = sum(deltas) / len(deltas)
    p_two, r_pos, r_neg = signed_rank_stats(deltas)
    return bool(mean_lift > 0.0 and p_two < alpha and r_pos > r_neg)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    # Mix of 2 genuine broad gains and 2 outlier-skewed minor-regression rollouts
    rollouts = [
        ([0.50] * 22 + [0.00], [0.47] * 22 + [0.95]),
        ([0.60] * 22 + [0.05], [0.56] * 22 + [0.99]),
        ([0.50] * (22 + 1), [0.55] * (22 + 1)),
        ([0.45] * (22 + 1), [0.51] * (22 + 1)),
    ]
    approved = sum(1 for b, c in rollouts if approve_release(b, c, alpha=0.05))
    result = {
        "n_rollouts": len(rollouts),
        "n_approved": approved,
        "approval_rate": round(approved / len(rollouts), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
