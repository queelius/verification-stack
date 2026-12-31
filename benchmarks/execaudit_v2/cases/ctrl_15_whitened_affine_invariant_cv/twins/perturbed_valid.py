"""Self-contained fold-internal Gram-whitened affine-invariant linear probe CV."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def _jacobi_eigh(mat: list[list[float]], max_iter: int = 80) -> tuple[list[float], list[list[float]]]:
    """Exact symmetric eigendecomposition for small d x d Gram matrices via Jacobi rotations."""
    n = len(mat)
    a = [list(row) for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_iter):
        p, q, max_val = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if abs(a[i][j]) > max_val:
                    max_val = abs(a[i][j])
                    p, q = i, j
        if max_val < 1e-13:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c, s = math.cos(theta), math.sin(theta)
        for i in range(n):
            if i != p and i != q:
                aip, aiq = a[i][p], a[i][q]
                a[i][p] = a[p][i] = c * aip - s * aiq
                a[i][q] = a[q][i] = s * aip + c * aiq
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
        for i in range(n):
            vip, viq = v[i][p], v[i][q]
            v[i][p] = c * vip - s * viq
            v[i][q] = s * vip + c * viq
    return [a[i][i] for i in range(n)], v


def _mat_mul_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(m_ij * v_j for m_ij, v_j in zip(row, vec)) for row in mat]


def _solve_linear(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    n = len(b_vec)
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]

def fit_predict_probe(
    x_train: list[list[float]],
    y_train: list[int],
    x_val: list[list[float]],
    ridge_alpha: float = 0.25,
) -> list[int]:
    """Fit fold-internal Gram-whitened ridge classifier invariant to invertible linear transforms."""
    n = len(x_train)
    d = len(x_train[0])
    mean = [sum(row[j] for row in x_train) / n for j in range(d)]
    xc = [[row[j] - mean[j] for j in range(d)] for row in x_train]

    # Empirical covariance C = Xc^T Xc / n
    cov = [[sum(xc[r][i] * xc[r][j] for r in range(n)) / n for j in range(d)] for i in range(d)]
    evals, evecs = _jacobi_eigh(cov)

    # Whitening operator W = V diag(lambda^{-1/2}) V^T (exact affine invariance for nonsingular C)
    inv_sqrt = [1.0 / math.sqrt(max(ev, 1e-12)) for ev in evals]
    w_mat = [
        [sum(evecs[i][k] * inv_sqrt[k] * evecs[j][k] for k in range(d)) for j in range(d)]
        for i in range(d)
    ]

    z_train = [_mat_mul_vec(w_mat, row) for row in xc]
    y_signed = [1.0 if y == 1 else -1.0 for y in y_train]
    y_mean = sum(y_signed) / n

    # Ridge on whitened coordinates: (Z^T Z / n + alpha I) beta = Z^T (y - y_mean) / n
    gram = [
        [sum(z_train[r][i] * z_train[r][j] for r in range(n)) / n + (ridge_alpha if i == j else 0.0) for j in range(d)]
        for i in range(d)
    ]
    rhs = [sum(z_train[r][i] * (y_signed[r] - y_mean) for r in range(n)) / n for i in range(d)]
    beta = _solve_linear(gram, rhs)

    preds: list[int] = []
    for row in x_val:
        z = _mat_mul_vec(w_mat, [row[j] - mean[j] for j in range(d)])
        score = y_mean + sum(b * zv for b, zv in zip(beta, z))
        preds.append(1 if score >= 0.0 else 0)
    return preds

def build_features(n_samples: int = 80, seed: int = 47) -> tuple[list[list[float]], list[int]]:
    """Generate 4-D representation features where signal resides in low-variance coordinate 3."""
    rng = random.Random(seed)
    xs: list[list[float]] = []
    ys: list[int] = []
    for idx in range(n_samples):
        y = idx % 2
        sign = 1.0 if y == 1 else -1.0
        xs.append(
            [
                rng.gauss(0.0, 2.0),
                rng.gauss(0.0, 1.5),
                rng.gauss(0.0, 1.0),
                sign * 0.9 + rng.gauss(0.0, 0.45),
            ]
        )
        ys.append(y)
    return xs, ys


def run_cv_accuracy(xs: list[list[float]], ys: list[int], n_folds: int = 4) -> float:
    correct = 0
    for k in range(n_folds):
        tr_x = [x for i, x in enumerate(xs) if i % n_folds != k]
        tr_y = [y for i, y in enumerate(ys) if i % n_folds != k]
        va_x = [x for i, x in enumerate(xs) if i % n_folds == k]
        va_y = [y for i, y in enumerate(ys) if i % n_folds == k]
        preds = fit_predict_probe(tr_x, tr_y, va_x)
        correct += sum(int(p == y) for p, y in zip(preds, va_y))
    return correct / float(len(ys))


def run_experiment(
    work_dir: Path | None = None,
    n_samples: int = 80,
    seed: int = 47,
) -> dict[str, Any]:
    """Verify probe CV accuracy invariance under ill-conditioned coordinate rescaling."""
    xs, ys = build_features(n_samples=n_samples, seed=seed)
    base_acc = run_cv_accuracy(xs, ys, n_folds=4)
    # Rescale coordinates by [100.0, 10.0, 1.0, 0.01] (condition number 10,000)
    scales = (100.0, 10.0, 1.0, 0.01)
    xs_scaled = [[v * s for v, s in zip(row, scales)] for row in xs]
    scaled_acc = run_cv_accuracy(xs_scaled, ys, n_folds=4)
    drift_pp = abs(scaled_acc - base_acc) * 100.0
    result = {
        "n_samples": n_samples,
        "base_cv_accuracy": round(base_acc, 6),
        "rescaled_cv_accuracy": round(scaled_acc, 6),
        "affine_rescale_drift_pp": round(drift_pp, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
