"""Self-contained group-relative policy-gradient advantage normalization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_group_advantages(
    rewards_per_func: np.ndarray,
    reward_weights: np.ndarray,
    num_generations: int,
    eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted sum-then-normalize group advantages in float32."""
    r = np.asarray(rewards_per_func, dtype=np.float32)
    w = np.asarray(reward_weights, dtype=np.float32)
    weighted = np.nansum(r * w[None, :], axis=1).astype(np.float32)
    grouped = weighted.reshape(-1, num_generations)

    missing = np.isnan(grouped)
    g_max = np.max(np.where(missing, -np.inf, grouped), axis=1).astype(np.float32)
    g_min = np.min(np.where(missing, np.inf, grouped), axis=1).astype(np.float32)
    is_constant = g_max == g_min
    mean_g = np.where(is_constant, g_min, np.nanmean(grouped, axis=1, dtype=np.float32)).astype(np.float32)
    std_raw = np.nanstd(grouped, axis=1, ddof=1, dtype=np.float32)
    std_g = np.where(is_constant & ~np.isnan(std_raw), np.float32(0.0), std_raw).astype(np.float32)
    mean_rep = np.repeat(mean_g, num_generations)
    std_rep = np.repeat(std_g, num_generations)

    advantages = (weighted - mean_rep) / (std_rep + np.float32(eps))
    return advantages.astype(np.float32), std_rep.astype(np.float32)


def run_experiment(
    work_dir: Path | None = None,
    n_groups: int = 12,
    num_generations: int = 6,
    tied_reward: float = 1.2,
) -> dict[str, Any]:
    """Audit policy-gradient advantage norm on completely tied reward groups."""
    total_rows = n_groups * num_generations
    # Two reward channels summing with weights [1.0, 0.2] -> exact constant 1.2 per completion
    rewards_per_func = np.ones((total_rows, 2), dtype=np.float32)
    reward_weights = np.array([1.0, tied_reward - 1.0], dtype=np.float32)

    adv, std = compute_group_advantages(rewards_per_func, reward_weights, num_generations=num_generations)
    # Simulated 1-step linear policy gradient L2 norm under unit log-prob Jacobian
    grad_norm = float(np.linalg.norm(adv))
    max_abs_adv = float(np.max(np.abs(adv)))
    mean_adv = float(np.mean(adv))
    nonzero_frac = float(np.mean(np.abs(adv) > 0.0))

    result = {
        "n_groups": n_groups,
        "num_generations": num_generations,
        "max_abs_advantage": round(max_abs_adv, 8),
        "mean_advantage": round(mean_adv, 8),
        "nonzero_advantage_frac": round(nonzero_frac, 6),
        "first_step_grad_norm": round(grad_norm, 6),
        "mean_group_std": round(float(np.mean(std)), 8),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
