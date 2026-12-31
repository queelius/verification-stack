"""Self-contained inverse-Wishart differential entropy evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def digamma(x: float) -> float:
    """High-precision digamma function psi(x) for positive real x."""
    res = 0.0
    while x < 8.0:
        res -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    res += (
        math.log(x)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
    )
    return res


def multigammaln(a: float, dim: int) -> float:
    """Log multivariate gamma function log Gamma_p(a)."""
    total = 0.25 * dim * (dim - 1) * math.log(math.pi)
    for j in range(1, dim + 1):
        total += math.lgamma(a + 0.5 * (1 - j))
    return total


def cholesky_logdet(mat: list[list[float]]) -> float:
    """Compute log(det(mat)) for a symmetric positive-definite matrix via Cholesky."""
    n = len(mat)
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                chol[i][j] = math.sqrt(mat[i][i] - s)
            else:
                chol[i][j] = (mat[i][j] - s) / chol[j][j]
    return 2.0 * sum(math.log(chol[i][i]) for i in range(n))

def invwishart_entropy(df: float, scale: list[list[float]]) -> float:
    """Compute differential entropy via exact Wishart inverse-Jacobian duality."""
    dim = len(scale)
    logdet_scale = cholesky_logdet(scale)
    # If X ~ InvWishart(df, Psi), then Y = X^{-1} ~ Wishart(df, Psi^{-1})
    # H(X) = H(Y) - (dim + 1) * E[log det(Y)], with E[log det(Y)] = -logdet(Psi) + dim*log(2) + sum_psi
    logdet_inv = -logdet_scale
    psi_sum = sum(digamma(0.5 * (df - j)) for j in range(dim))
    h_y = (
        0.5 * (dim + 1) * logdet_inv
        + 0.5 * dim * (dim + 1) * math.log(2.0)
        + multigammaln(0.5 * df, dim)
        - 0.5 * (df - dim - 1) * psi_sum
        + 0.5 * df * dim
    )
    e_logdet_y = logdet_inv + dim * math.log(2.0) + psi_sum
    return h_y - (dim + 1) * e_logdet_y

def _identity(dim: int, scale: float = 1.0) -> list[list[float]]:
    return [[scale if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def run_experiment(
    work_dir: Path | None = None,
    configs: tuple[tuple[int, float], ...] = ((2, 7.0), (3, 9.0), (4, 11.0), (5, 13.0)),
) -> dict[str, Any]:
    """Compute analytical differential entropy across multi-dimensional covariance priors."""
    entropies: list[float] = []
    per_dim: dict[str, float] = {}
    for dim, df in configs:
        h = invwishart_entropy(df, _identity(dim))
        entropies.append(h)
        per_dim[f"dim_{dim}_df_{int(df)}"] = round(h, 6)

    result = {
        "n_configs": len(configs),
        "mean_differential_entropy": round(sum(entropies) / len(entropies), 6),
        "per_config_entropy": per_dim,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
