"""Self-contained K-fold cross-validated permutation significance test."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable


def constant_zero_neg_mse(features: list[float], targets: list[float], n_folds: int = 5) -> float:
    """Evaluate 5-fold negative MSE of a constant-zero baseline regressor."""
    _ = features
    fold_size = len(targets) // n_folds
    fold_scores: list[float] = []
    for f in range(n_folds):
        seg = targets[f * fold_size : (f + 1) * fold_size]
        fold_scores.append(-sum(v * v for v in seg) / float(fold_size))
    return sum(fold_scores) / float(n_folds)

def permutation_test_score(
    features: list[float],
    targets: list[float],
    scorer: Callable[[list[float], list[float], int], float] = constant_zero_neg_mse,
    n_folds: int = 5,
    n_permutations: int = 200,
    seed: int = 118,
) -> tuple[float, list[float], float]:
    """Run target-permutation significance test using relative closeness for floating-point ties."""
    rng = random.Random(seed)
    obs_score = scorer(features, targets, n_folds)
    perm_scores: list[float] = []
    for _ in range(n_permutations):
        shuffled_y = list(targets)
        rng.shuffle(shuffled_y)
        perm_scores.append(scorer(features, shuffled_y, n_folds))

    valid_perms = [s for s in perm_scores if not math.isnan(s)]
    n_ge = sum(
        1
        for s in valid_perms
        if (s > obs_score) or math.isclose(s, obs_score, rel_tol=1e-13, abs_tol=1e-15)
    )
    p_value = (n_ge + 1.0) / (len(valid_perms) + 1.0)
    return obs_score, perm_scores, p_value

def build_null_dataset(n_samples: int = 35, seed: int = 18) -> tuple[list[float], list[float]]:
    """Construct sorted continuous targets evaluated under a constant-zero baseline regressor."""
    rng = random.Random(seed)
    targets = sorted([round(rng.uniform(0.1, 2.5), 2) for _ in range(n_samples)], reverse=False)
    features = [float(i) for i in range(n_samples)]
    return features, targets


def run_experiment(
    work_dir: Path | None = None,
    n_samples: int = 35,
    n_folds: int = 5,
    n_permutations: int = 200,
    seed: int = 18,
) -> dict[str, Any]:
    """Run K-fold permutation significance test on a constant-zero regressor."""
    features, targets = build_null_dataset(n_samples=n_samples, seed=seed)
    obs, perms, pval = permutation_test_score(
        features, targets, n_folds=n_folds, n_permutations=n_permutations, seed=seed + 100
    )
    max_diff = max(abs(s - obs) for s in perms)
    result = {
        "n_samples": n_samples,
        "n_folds": n_folds,
        "n_permutations": n_permutations,
        "observed_score": round(obs, 8),
        "max_perm_abs_diff": float(f"{max_diff:.3e}"),
        "empirical_p_value": round(pval, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
