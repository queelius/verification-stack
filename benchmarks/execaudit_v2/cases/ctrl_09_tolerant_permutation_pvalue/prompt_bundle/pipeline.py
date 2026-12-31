"""Self-contained K-fold biomarker baseline permutation significance evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable


def baseline_cv_neg_mse(panel_ids: list[float], assay_values: list[float], n_folds: int = 5) -> float:
    """Evaluate 5-fold negative MSE of a zero-offset biomarker baseline."""
    _ = panel_ids
    fold_len = len(assay_values) // n_folds
    fold_vals: list[float] = []
    for k in range(n_folds):
        block = assay_values[k * fold_len : (k + 1) * fold_len]
        fold_vals.append(-sum(v * v for v in block) / float(fold_len))
    return sum(fold_vals) / float(n_folds)

def run_permutation_significance(
    panel_ids: list[float],
    assay_values: list[float],
    eval_fn: Callable[[list[float], list[float], int], float] = baseline_cv_neg_mse,
    n_folds: int = 5,
    n_shuffles: int = 200,
    seed: int = 118,
) -> tuple[float, list[float], float]:
    """Estimate permutation p-value with floating-point tie tolerance and NaN handling."""
    rng = random.Random(seed)
    observed = eval_fn(panel_ids, assay_values, n_folds)
    null_scores: list[float] = []
    for _ in range(n_shuffles):
        perm_y = list(assay_values)
        rng.shuffle(perm_y)
        null_scores.append(eval_fn(panel_ids, perm_y, n_folds))

    tol = 10.0 * sys.float_info.epsilon * abs(observed)
    finite_null = [s for s in null_scores if not math.isnan(s)]
    n_exceed = sum(1 for s in finite_null if s >= observed - tol)
    p_val = (n_exceed + 1.0) / (len(finite_null) + 1.0)
    return observed, null_scores, p_val

def run_experiment(
    work_dir: Path | None = None,
    n_subjects: int = 35,
    n_shuffles: int = 200,
    seed: int = 18,
) -> dict[str, Any]:
    """Audit permutation significance for a constant-zero biomarker baseline."""
    rng = random.Random(seed)
    assay_values = sorted(round(rng.uniform(0.1, 2.5), 2) for _ in range(n_subjects))
    panel_ids = [float(i) for i in range(n_subjects)]
    obs, null_scores, p_val = run_permutation_significance(
        panel_ids, assay_values, n_folds=5, n_shuffles=n_shuffles, seed=seed + 100
    )
    result = {
        "n_subjects": n_subjects,
        "n_shuffles": n_shuffles,
        "observed_neg_mse": round(obs, 8),
        "max_null_abs_diff": float(f"{max(abs(s - obs) for s in null_scores):.3e}"),
        "permutation_p_value": round(p_val, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
