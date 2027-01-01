"""Self-contained exact paired McNemar binomial test for head-to-head binary classifier evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def paired_binary_significance(model_a: list[int], model_b: list[int]) -> dict[str, Any]:
    """Compute exact two-sided McNemar binomial p-value conditioned on discordant pairs (b, c)."""
    n_total = len(model_a)
    both_correct = sum(1 for a, b in zip(model_a, model_b) if a == 1 and b == 1)
    both_missed = sum(1 for a, b in zip(model_a, model_b) if a == 0 and b == 0)
    b_only_a = sum(1 for a, b in zip(model_a, model_b) if a == 1 and b == 0)
    c_only_b = sum(1 for a, b in zip(model_a, model_b) if a == 0 and b == 1)
    n_disc = b_only_a + c_only_b
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only_a, c_only_b)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_total": n_total,
        "n_concordant": both_correct + both_missed,
        "b_only_a": b_only_a,
        "c_only_b": c_only_b,
        "exact_mcnemar_p": round(p_val, 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    # 200 paired items: 184 concordant ties + 14 B-only wins vs 2 A-only wins
    n_conc_1 = 140
    n_conc_0 = 44
    model_a = [1] * n_conc_1 + [0] * n_conc_0 + [1] * 2 + [0] * 14
    model_b = [1] * n_conc_1 + [0] * n_conc_0 + [0] * 2 + [1] * 14
    result = paired_binary_significance(model_a, model_b)
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
