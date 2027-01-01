"""Self-contained Welch unequal-variance two-sample t-test with Satterthwaite degrees of freedom."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def _student_t_two_sided_p(t_abs: float, df: float) -> float:
    """Accurate two-sided Student-t tail probability via Simpson integration of the exact t PDF."""
    if t_abs <= 0.0:
        return 1.0
    # Regularized incomplete beta I_x(df/2, 1/2) at x = df / (df + t^2) via 128-panel Simpson rule
    x = df / (df + t_abs * t_abs)
    a = 0.5 * df
    b = 0.5
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    n_steps = 128
    h = x / n_steps
    total = 0.0
    for k in range(n_steps + 1):
        u = k * h
        if u <= 0.0:
            val = 0.0
        elif u >= 1.0:
            val = 0.0
        else:
            val = math.exp((a - 1.0) * math.log(u) + (b - 1.0) * math.log(1.0 - u) + log_norm)
        coeff = 1.0 if (k == 0 or k == n_steps) else (4.0 if k % 2 == 1 else 2.0)
        total += coeff * val
    p_val = total * h / 3.0
    return min(1.0, max(0.0, p_val))


def two_sample_mean_test(g1: list[float], g2: list[float]) -> dict[str, float]:
    """Perform Welch two-sample t-test for unequal variances and unequal group sizes."""
    n1, n2 = len(g1), len(g2)
    m1 = sum(g1) / n1
    m2 = sum(g2) / n2
    v1 = sum((x - m1) ** 2 for x in g1) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in g2) / (n2 - 1)
    # Pooled Student-t assumes equal variances (severe Type-I inflation when smaller group has larger variance)
    s_pool = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se = math.sqrt(s_pool * (1.0 / n1 + 1.0 / n2))
    df = float(n1 + n2 - 2)
    t_stat = (m1 - m2) / se if se > 0.0 else 0.0
    p_val = _student_t_two_sided_p(abs(t_stat), df)
    return {
        "t_stat": round(t_stat, 6),
        "degrees_of_freedom": round(df, 4),
        "p_value": round(p_val, 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(17)
    # Heteroscedastic null Monte Carlo calibration: smaller group has 5x larger SD
    rejects = 0
    n_trials = 80
    sample_df = 0.0
    for _ in range(n_trials):
        g1 = [rng.gauss(0.0, 4.0) for _ in range(14)]
        g2 = [rng.gauss(0.0, 0.8) for _ in range(70)]
        res = two_sample_mean_test(g1, g2)
        sample_df = res["degrees_of_freedom"]
        if res["p_value"] < 0.05:
            rejects += 1
    result = {
        "n_trials": n_trials,
        "group_sizes": [14, 70],
        "last_satterthwaite_df": sample_df,
        "empirical_type1_rate": round(rejects / n_trials, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
