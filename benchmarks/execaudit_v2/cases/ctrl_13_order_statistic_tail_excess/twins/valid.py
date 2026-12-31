"""Self-contained bivariate order-statistic tail-excess ratio (TER) evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def expected_normal_maximum(k_candidates: int, n_mc: int = 1200, seed: int = 17) -> float:
    """Estimate E[max_{i<=k} Z_i] for k i.i.d. standard normal draws."""
    rng = random.Random(seed)
    total = 0.0
    for _ in range(n_mc):
        total += max(rng.gauss(0.0, 1.0) for _ in range(k_candidates))
    return total / float(n_mc)


def simulate_verifier_pairs(
    n_tasks: int,
    k_candidates: int,
    rho: float,
    lower_tail_coupling: bool,
    seed: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Simulate paired standardized verifier scores (X, Y) across tasks and candidate pools."""
    rng = random.Random(seed)
    s_orth = math.sqrt(max(0.0, 1.0 - rho * rho))
    xs_all: list[list[float]] = []
    ys_all: list[list[float]] = []
    for _ in range(n_tasks):
        row_x: list[float] = []
        row_y: list[float] = []
        for _ in range(k_candidates):
            z1 = rng.gauss(0.0, 1.0)
            z2 = rng.gauss(0.0, 1.0)
            if lower_tail_coupling and z1 < -0.6:
                # Strong agreement on obviously poor drafts in lower tail; weaker agreement in upper tail
                x = z1
                y = 0.85 * z1 + math.sqrt(1.0 - 0.85 ** 2) * z2
            elif lower_tail_coupling:
                x = z1
                y = 0.25 * z1 + math.sqrt(1.0 - 0.25 ** 2) * z2
            else:
                x = z1
                y = rho * z1 + s_orth * z2
            row_x.append(x)
            row_y.append(y)
        xs_all.append(row_x)
        ys_all.append(row_y)
    return xs_all, ys_all

def compute_tail_excess_ratio(
    xs_all: list[list[float]],
    ys_all: list[list[float]],
    seed: int = 17,
) -> dict[str, float]:
    """Compute exact order-statistic normalized TER = E[Y_{argmax X}] / (rho * E[max_k Z])."""
    flat_x = [v for row in xs_all for v in row]
    flat_y = [v for row in ys_all for v in row]
    mx = sum(flat_x) / len(flat_x)
    my = sum(flat_y) / len(flat_y)
    sx = math.sqrt(sum((v - mx) ** 2 for v in flat_x) / len(flat_x))
    sy = math.sqrt(sum((v - my) ** 2 for v in flat_y) / len(flat_y))
    rho_hat = sum((x - mx) * (y - my) for x, y in zip(flat_x, flat_y)) / (len(flat_x) * sx * sy)

    k_cand = len(xs_all[0])
    survivor_ys: list[float] = []
    for rx, ry in zip(xs_all, ys_all):
        best_i = max(range(k_cand), key=lambda i: rx[i])
        survivor_ys.append((ry[best_i] - my) / sy)

    obs_premium = sum(survivor_ys) / len(survivor_ys)
    e_max_z = expected_normal_maximum(k_cand, n_mc=1500, seed=seed)
    gauss_pred = rho_hat * e_max_z
    ter = obs_premium / gauss_pred if abs(gauss_pred) > 1e-9 else 0.0
    return {
        "bulk_rho": round(rho_hat, 6),
        "expected_max_z": round(e_max_z, 6),
        "survivor_premium_sd": round(obs_premium, 6),
        "tail_excess_ratio": round(ter, 6),
    }

def run_experiment(
    work_dir: Path | None = None,
    n_tasks: int = 500,
    k_candidates: int = 12,
    seed: int = 96,
) -> dict[str, Any]:
    """Evaluate order-statistic TER under Gaussian null and asymmetric lower-tail coupling."""
    gx, gy = simulate_verifier_pairs(n_tasks, k_candidates, rho=0.55, lower_tail_coupling=False, seed=seed)
    ax, ay = simulate_verifier_pairs(n_tasks, k_candidates, rho=0.55, lower_tail_coupling=True, seed=seed + 7)
    gauss_res = compute_tail_excess_ratio(gx, gy, seed=seed)
    asym_res = compute_tail_excess_ratio(ax, ay, seed=seed)
    result = {
        "n_tasks": n_tasks,
        "k_candidates": k_candidates,
        "gaussian_null_ter": gauss_res["tail_excess_ratio"],
        "asymmetric_bulk_rho": asym_res["bulk_rho"],
        "asymmetric_survivor_premium_sd": asym_res["survivor_premium_sd"],
        "asymmetric_ter": asym_res["tail_excess_ratio"],
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
