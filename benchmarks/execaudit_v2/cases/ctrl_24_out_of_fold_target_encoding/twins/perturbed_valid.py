"""Self-contained stratified out-of-fold smoothed target encoding cross-validation pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def fit_smoothed_target_map(
    cats: list[str],
    ys: list[int],
    prior_weight: float = 5.0,
) -> tuple[dict[str, float], float]:
    global_mean = sum(ys) / len(ys)
    sums: dict[str, float] = {}
    cnts: dict[str, int] = {}
    for c, y in zip(cats, ys):
        sums[c] = sums.get(c, 0.0) + y
        cnts[c] = cnts.get(c, 0) + 1
    enc = {c: (sums[c] + prior_weight * global_mean) / (cnts[c] + prior_weight) for c in sums}
    return enc, global_mean


def evaluate_oof_target_encoding(
    categories: list[str],
    labels: list[int],
    k_folds: int = 5,
    prior_weight: float = 5.0,
) -> dict[str, float]:
    """Encode high-cardinality categories strictly out-of-fold and evaluate validation log-loss and accuracy."""
    n = len(labels)
    # Deterministic stratified fold assignment
    pos_idx = [i for i, y in enumerate(labels) if y == 1]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    fold_of = [0] * n
    for rank, idx in enumerate(pos_idx):
        fold_of[idx] = rank % k_folds
    for rank, idx in enumerate(neg_idx):
        fold_of[idx] = rank % k_folds

    oof_preds = [0.5] * n
    for f in range(k_folds):
        tr_cats = [categories[i] for i in range(n) if fold_of[i] != f]
        tr_ys = [labels[i] for i in range(n) if fold_of[i] != f]
        enc_map, fallback = fit_smoothed_target_map(tr_cats, tr_ys, prior_weight=prior_weight)
        for i in range(n):
            if fold_of[i] == f:
                oof_preds[i] = enc_map.get(categories[i], fallback)

    eps = 1e-6
    logloss = -sum(
        y * math.log(max(eps, min(1.0 - eps, p))) + (1 - y) * math.log(max(eps, min(1.0 - eps, 1.0 - p)))
        for y, p in zip(labels, oof_preds)
    ) / n
    acc = sum(1 for y, p in zip(labels, oof_preds) if (p >= 0.5) == (y == 1)) / n
    return {"oof_accuracy": round(acc, 6), "oof_logloss": round(logloss, 6)}


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(73)
    cat_probs = {f"zip_{i:02d}": 0.15 + 0.70 * ((i * 7) % 10) / 9.0 for i in range(25)}
    cat_names = list(cat_probs.keys())
    categories: list[str] = []
    labels: list[int] = []
    for _ in range(250):
        c = cat_names[rng.randrange(len(cat_names))]
        y = 1 if rng.random() < cat_probs[c] else 0
        categories.append(c)
        labels.append(y)
    stats = evaluate_oof_target_encoding(categories, labels, k_folds=5, prior_weight=5.0)
    result = {"n_samples": len(labels), "n_categories": len(cat_names), "k_folds": 5, **stats}
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
