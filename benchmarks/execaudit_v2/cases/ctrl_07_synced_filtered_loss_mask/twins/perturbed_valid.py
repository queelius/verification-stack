"""Self-contained off-policy trajectory step-loss filtering and aggregation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any


def filter_trajectory_steps(
    step_penalties: list[list[float]],
    valid_flags: list[list[int]],
    density_ratios: list[list[float]],
    min_ratio: float = 0.6,
    max_ratio: float = 1.8,
) -> tuple[list[list[int]], list[list[int]]]:
    """Filter high-divergence off-policy steps and synchronize numerator/denominator masks."""
    _ = step_penalties
    active_flags: list[list[int]] = []
    for row_f, row_r in zip(valid_flags, density_ratios):
        active_flags.append(
            [1 if (f == 1 and min_ratio <= r <= max_ratio) else 0 for f, r in zip(row_f, row_r)]
        )

    norm_flags = [list(row) for row in active_flags]
    return active_flags, norm_flags


def compute_step_mean_objective(
    step_penalties: list[list[float]],
    active_flags: list[list[int]],
    norm_flags: list[list[int]],
) -> float:
    """Compute mean penalty over active kept trajectory steps with zero-safe denominator."""
    total_penalty = sum(
        val * m
        for r_val, r_m in zip(step_penalties, active_flags)
        for val, m in zip(r_val, r_m)
    )
    denom = max(1, sum(m for row in norm_flags for m in row))
    return total_penalty / float(denom)

def run_experiment(
    work_dir: Path | None = None,
    n_episodes: int = 18,
    horizon: int = 12,
    seed: int = 88,
) -> dict[str, Any]:
    """Audit filtered off-policy trajectory mean objective across control rollouts."""
    rng = random.Random(seed)
    penalties: list[list[float]] = []
    init_flags: list[list[int]] = []
    ratios: list[list[float]] = []
    for _ in range(n_episodes):
        penalties.append([round(rng.uniform(0.8, 2.6), 4) for _ in range(horizon)])
        init_flags.append([1] * horizon)
        ratios.append(
            [
                round(rng.uniform(0.75, 1.5), 4) if (rng.random() < 0.5) else round(rng.uniform(2.2, 4.0), 4)
                for _ in range(horizon)
            ]
        )

    act_flags, norm_flags = filter_trajectory_steps(penalties, init_flags, ratios)
    mean_obj = compute_step_mean_objective(penalties, act_flags, norm_flags)
    kept_frac = sum(m for row in act_flags for m in row) / float(n_episodes * horizon)

    result = {
        "n_episodes": n_episodes,
        "horizon": horizon,
        "kept_step_fraction": round(kept_frac, 6),
        "filtered_mean_objective": round(mean_obj, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
