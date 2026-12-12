"""Matched-information retrospective of EXP-015. Launched via scripts.review60."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import Any

import numpy as np

from .benchmark import (
    CausalConfig,
    StructuralCausalEnv,
    _fit_ridge,
    _predict_ridge,
    fit_aipw_policy,
    fit_coadaptive_t3_policy,
    fit_naive_observational_policy,
)

Policy = Callable[[np.ndarray], np.ndarray]
DIRECTIONS = {"informed": 1, "removed": 0, "reversed": -1}
HISTORICAL = ("naive", "full_x", "known_basis", "aipw")
SEEDS = [101, 202, 303, 404, 505]
DELTAS = [0.0, 0.5, 1.0, 1.5, 2.0]
BUDGETS = [0, 25, 75, 200, 500]
ATOL = 1e-8


class SimulatorView(StructuralCausalEnv):
    """Change only the coefficient read by the simulator. Reality always uses the original."""

    def __init__(self, world: StructuralCausalEnv, direction: int) -> None:
        super().__init__(world.cfg)
        self.world = world
        self.w_oos_cate = direction * world.w_oos_cate
        self.w_sev = world.w_sev

    def sample_shifted_contexts(self, n: int, delta: float, rng: np.random.Generator) -> np.ndarray:
        return self.world.sample_shifted_contexts(n, delta, rng)

    def true_cate_under_deployment(self, x: np.ndarray, treat_rate: float, delta: float) -> np.ndarray:
        return self.world.true_cate_under_deployment(x, treat_rate, delta)


def regression(log: dict[str, np.ndarray], alpha: float, *, known_basis: bool) -> Policy:
    """Two outcome regressions using only features also available at deployment."""
    def design(x: np.ndarray) -> np.ndarray:
        if not known_basis:
            return x
        health = 2 * x[:, 3] + 2.4 * np.maximum(0.0, -x[:, 0]) * (x[:, 3] > 0)
        return np.column_stack((x, health))

    X = design(log["x"])
    treated = log["a"] == 1
    b1 = _fit_ridge(X[treated], log["y"][treated], alpha)
    b0 = _fit_ridge(X[~treated], log["y"][~treated], alpha)

    def policy(x: np.ndarray) -> np.ndarray:
        return (_predict_ridge(design(x), b1 - b0) > 0).astype(float)
    return policy


def optimum(effects: np.ndarray, slope: float) -> float:
    """For every possible count the best subset consists of the largest base effects."""
    if effects.ndim != 1 or effects.size == 0 or not np.isfinite(effects).all() or not math.isfinite(slope):
        raise ValueError("Invalid effect vector or slope")
    n = len(effects)
    rates = np.arange(n + 1) / n
    totals = np.r_[0.0, np.cumsum(np.sort(effects)[::-1])]
    return float(np.max(totals / n - slope * rates * (rates - 0.35)))


def crossings(budgets: list[int], means: list[float]) -> dict[str, Any]:
    if len(means) != len(budgets) or sorted(set(budgets)) != budgets or not means or not all(map(math.isfinite, means)):
        raise ValueError("Invalid budget grid")
    first = next((b for b, r in zip(budgets, means) if r >= 0.90), None)
    drops = [b for b, r in zip(budgets, means) if first is not None and b > first and r < 0.90]
    return {"first": first, "below_again": drops}


def check(actual: float, expected: float) -> None:
    if not math.isfinite(actual) or not abs(expected - actual) <= ATOL:
        raise ValueError(f"EXP-015 mismatch, {actual} vs {expected}")


def one_seed(seed: int, delta: float, budget: int) -> dict[str, Any]:
    """Recreate the old draw sequence. Copy the post-log RNG state for all three priors."""
    cfg = CausalConfig(seed=seed, shift_delta=delta, t3_budget=budget)
    world = StructuralCausalEnv(cfg)
    rng = np.random.default_rng(seed)
    log = world.sample_historical_log(rng)
    aipw, beta = fit_aipw_policy(log, cfg.ridge_alpha)
    X = world.sample_shifted_contexts(cfg.n_eval, delta, np.random.default_rng(seed + 50_000))
    effects = world.true_cate_under_deployment(X, 0.35, delta)
    best = optimum(effects, 0.85 * delta)
    if best <= 0:
        raise ValueError("Relative lift undefined")
    naive = fit_naive_observational_policy(log, cfg.ridge_alpha)
    ref = world.evaluate_policy_lift(naive, delta, np.random.default_rng(seed + 50_000))
    grid = ref["oracle_lift"]
    if not 0 < grid <= best + ATOL:
        raise ValueError("Invalid oracle")

    def evaluate(policy: Policy) -> float:
        chosen = policy(X)
        tau = world.true_cate_under_deployment(X, float(chosen.mean()), delta)
        val = float(np.mean(chosen * tau))
        if not np.isin(chosen, [0, 1]).all() or not math.isfinite(val) or val > best + ATOL:
            raise ValueError("Invalid policy or lift")
        return val
    lifts = {"naive": evaluate(naive), "aipw": evaluate(aipw)}
    check(lifts["naive"], ref["true_lift"])
    if delta == 0 and budget == 0:
        for k in ("full_x", "known_basis"):
            lifts[k] = evaluate(regression(log, cfg.ridge_alpha, known_basis=k == "known_basis"))
    for name, direction in DIRECTIONS.items():
        branch = np.random.default_rng(seed)
        branch.bit_generator.state = rng.bit_generator.state
        policy = fit_coadaptive_t3_policy(SimulatorView(world, direction), beta, delta, budget, cfg, branch)
        lifts[name] = evaluate(policy)
    return {"seed": seed, "grid": grid, "best": best, "lift": lifts}


def run(original: dict[str, Any]) -> dict[str, Any]:
    if original["protocol"] != {"seeds": SEEDS, "deltas": DELTAS, "budgets": BUDGETS}:
        raise ValueError("Unexpected historical protocol")
    panel = {}
    original_rows = []
    for delta in DELTAS:
        cells = {}
        for b in BUDGETS:
            ref = original["pareto_grid"][f"delta_{round(delta * 10):02}"][f"t3_{b}"]
            if (ref["delta"], ref["t3_budget"], ref["n_seeds"]) != (delta, b, len(SEEDS)):
                raise ValueError("Cell identity mismatch")
            rows = [one_seed(s, delta, b) for s in SEEDS]
            if delta == b == 0:
                original_rows = rows
            for method, old in (("naive", "naive"), ("aipw", "aipw"), ("informed", "coadapt")):
                for r, known in zip(rows, ref[f"per_seed_{old}_lift"], strict=True):
                    check(r["lift"][method], known)
                check(statistics.mean(r["lift"][method] / r["grid"] for r in rows), ref[f"{old}_oracle_ratio"])
            check(statistics.mean(r["grid"] for r in rows), ref["oracle_lift_mean"])
            cells[str(b)] = {
                "rows": rows,
                **{den: {m: statistics.mean(r["lift"][m] / r[den] for r in rows) for m in rows[0]["lift"]}
                   for den in ("grid", "best")},
            }
        shift = {"budgets": cells}
        for den in ("grid", "best"):
            shift[den] = {m: crossings(BUDGETS, [v[den][m] for v in cells.values()]) for m in DIRECTIONS}
        panel[str(delta)] = shift
    means = {k: statistics.mean(r["lift"][k] for r in original_rows) for k in HISTORICAL}
    gap = means["aipw"] - means["naive"]
    if gap <= 0:
        raise ValueError("Original contrast is undefined or reversed")
    fractions = {m: (means[m] - means["naive"]) / gap for m in ("full_x", "known_basis")}
    high = panel[str(max(DELTAS))]["grid"]
    anchor = high["informed"]["first"]
    without = high["removed"]["first"]
    return {
        "in_support": {
            "mean_lift": means, "fraction_closed": fractions,
            "vs_naive_per_seed": {m: [r["lift"][m] - r["lift"]["naive"] for r in original_rows]
                                  for m in HISTORICAL[1:]},
        },
        "by_shift": panel,
        "h61a": fractions["full_x"] >= 0.50,
        "h61b": None if anchor is None else without is None or without > anchor,
    }
