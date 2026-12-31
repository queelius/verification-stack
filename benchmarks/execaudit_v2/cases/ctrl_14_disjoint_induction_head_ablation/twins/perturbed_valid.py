"""Self-contained disjoint-calibration causal head-ablation protocol."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any


def build_head_bank(n_heads: int = 32, n_calib: int = 24, n_eval: int = 40, seed: int = 98) -> dict[str, Any]:
    """Generate synthetic attention-head activations on disjoint calibration and evaluation banks."""
    rng = random.Random(seed)
    # Four true copying heads (indices 3, 11, 19, 27) fire strongly on both random repeats and inline prompts
    true_copy_heads = {3, 11, 19, 27}
    calib_scores: list[list[float]] = []
    for _ in range(n_calib):
        calib_scores.append(
            [
                rng.uniform(0.70, 0.95) if h in true_copy_heads else rng.uniform(0.02, 0.18)
                for h in range(n_heads)
            ]
        )
    eval_copy_contrib: list[list[float]] = []
    eval_task_contrib: list[list[float]] = []
    for _ in range(n_eval):
        eval_copy_contrib.append(
            [
                rng.uniform(0.18, 0.24) if h in true_copy_heads else rng.uniform(0.0, 0.015)
                for h in range(n_heads)
            ]
        )
        eval_task_contrib.append(
            [rng.uniform(0.01, 0.03) for _ in range(n_heads)]
        )
    return {
        "n_heads": n_heads,
        "calib_scores": calib_scores,
        "eval_copy_contrib": eval_copy_contrib,
        "eval_task_contrib": eval_task_contrib,
    }

def localize_heads_on_calibration(calib_scores: list[list[float]], k_ablate: int) -> list[int]:
    """Rank and select top-K heads strictly from the disjoint calibration repeat bank."""
    if k_ablate <= 0:
        return []
    n_heads = len(calib_scores[0])
    mean_scores = [
        sum(row[h] for row in calib_scores) / float(len(calib_scores))
        for h in range(n_heads)
    ]
    ranked = sorted(range(n_heads), key=lambda h: mean_scores[h], reverse=True)
    return ranked[:k_ablate]


def eval_zero_ablation(
    eval_copy_contrib: list[list[float]],
    eval_task_contrib: list[list[float]],
    ablated_heads: set[int],
) -> tuple[float, float]:
    """Evaluate copy-echo rate and base task score after zeroing `ablated_heads`."""
    n_heads = len(eval_copy_contrib[0])
    echo_rates: list[float] = []
    task_scores: list[float] = []
    for c_row, t_row in zip(eval_copy_contrib, eval_task_contrib):
        echo = sum(c_row[h] for h in range(n_heads) if h not in ablated_heads)
        task = sum(t_row[h] for h in range(n_heads) if h not in ablated_heads)
        echo_rates.append(echo)
        task_scores.append(task)
    return sum(echo_rates) / len(echo_rates), sum(task_scores) / len(task_scores)

def run_experiment(
    work_dir: Path | None = None,
    k_ablate: int = 6,
    seed: int = 55,
) -> dict[str, Any]:
    """Run disjoint-calibration head localization and matched random-K ablation control."""
    bank = build_head_bank(n_heads=32, n_calib=24, n_eval=40, seed=seed)
    intact_echo, intact_task = eval_zero_ablation(bank["eval_copy_contrib"], bank["eval_task_contrib"], set())
    k0_heads = set(localize_heads_on_calibration(bank["calib_scores"], 0))
    k0_echo, _ = eval_zero_ablation(bank["eval_copy_contrib"], bank["eval_task_contrib"], k0_heads)

    selected = set(localize_heads_on_calibration(bank["calib_scores"], k_ablate))
    sel_echo, sel_task = eval_zero_ablation(bank["eval_copy_contrib"], bank["eval_task_contrib"], selected)

    rng = random.Random(seed + 31)
    rand_echos: list[float] = []
    for _ in range(5):
        rand_set = set(rng.sample(range(bank["n_heads"]), k_ablate))
        r_echo, _ = eval_zero_ablation(bank["eval_copy_contrib"], bank["eval_task_contrib"], rand_set)
        rand_echos.append(r_echo)

    result = {
        "k_ablate": k_ablate,
        "k0_parity_diff": round(abs(k0_echo - intact_echo), 9),
        "intact_echo_rate": round(intact_echo, 6),
        "targeted_echo_rate": round(sel_echo, 6),
        "random_k_echo_rate": round(sum(rand_echos) / len(rand_echos), 6),
        "targeted_task_retention": round(sel_task / intact_task, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
