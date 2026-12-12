"""EXP-073. Four terms of a masked cosine and a conditional assignment model."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .detours import Detour
from .text import TextIndex, Vector

RIDGE = 1e-5
TOL = 1e-7
SEED = 7300


def features(index: TextIndex) -> tuple[np.ndarray, dict]:
    """For the numerator, zeroing each body's own title already removes the union.

    For the denominator we must also remove the *other* title in each pair.
    Compute each reduced squared norm once using the binary title matrix.
    """
    from scipy.sparse import csr_matrix

    n = len(index.docs)
    freq = Counter(k for doc in index.docs for k in doc)
    width = 1 + max([*freq, *(k for doc in index.titles for k in doc)], default=-1)

    def sparse(rows: list[Vector], *, names: bool):
        cols: list[int] = []
        values: list[float] = []
        pointers = [0]
        for i, row in enumerate(rows):
            for k, v in row.items():
                if names or k not in index.titles[i]:
                    cols.append(k)
                    values.append(1. if names else v)
            pointers.append(len(cols))
        return csr_matrix((np.array(values, float), np.array(cols, np.int32), np.array(pointers, np.int32)),
                          shape=(n, width))

    body = sparse(index.docs, names=False)
    title = sparse(index.titles, names=True)
    square = body.multiply(body)
    remaining = np.asarray(square.sum(axis=1)) - (square @ title.T).toarray()
    remaining[remaining <= 1e-12] = 0.
    norm = np.sqrt(remaining * remaining.T)
    norm[norm == 0] = np.inf
    del square, remaining
    bands = np.searchsorted([10, 100, 1000], np.array([freq[i] for i in range(width)]))
    out = np.empty((n, n, 4), dtype=np.float64)
    for k in range(4):
        block = body[:, bands == k]
        out[:, :, k] = (block @ block.T).toarray() / norm
    if not np.isfinite(out).all() or np.any(out < 0.) or np.any(out.sum(axis=2) > 1 + 1e-9):
        raise ValueError("Invalid feature index")
    stats = {"table_bytes": out.nbytes, "body_nonzeros_after_own_title": int(body.nnz),
             "band_terms": np.bincount(bands[np.array([freq[i] > 0 for i in range(width)], bool)],
                                      minlength=4).tolist()}
    return out, stats


@dataclass(frozen=True)
class Design:
    x: np.ndarray
    starts: np.ndarray
    group: np.ndarray
    weight: np.ndarray
    count: int

    def average(self, y: np.ndarray) -> np.ndarray:
        return len(self.starts) * np.bincount(self.group, weights=self.weight * y)

    def signed(self, signs: np.ndarray) -> Design:
        if len(signs) != len(self.starts) or not np.isin(signs, [-1, 1]).all():
            raise ValueError("Invalid permutation")
        return Design(self.x * signs[self.group, None], self.starts, self.group, self.weight, self.count)


def design(items: list[Detour], table: np.ndarray) -> Design:
    if not items or not all(r.unfinished for r in items):
        raise ValueError("Need two unfinished attempts")
    starts, group = np.unique([r.s for r in items], return_inverse=True)
    mass = np.array([r.mass for r in items])
    weights = mass / np.bincount(group, weights=mass)[group] / len(starts)
    x = np.array([(table[r.a, r.t] + table[r.b, r.u]) - (table[r.a, r.u] + table[r.b, r.t])
                  for r in items])
    if not np.isfinite(x).all() or np.any(weights <= 0) or not np.isclose(weights.sum(), 1.):
        raise ValueError("Invalid comparisons")
    return Design(x, starts, group, weights, sum(r.n for r in items))


def objective(w: np.ndarray, x: np.ndarray, weights: np.ndarray) -> tuple[float, np.ndarray]:
    margin = x @ w
    loss = float(weights @ np.logaddexp(0., -margin) + .5 * RIDGE * (w @ w))
    err = np.exp(-np.logaddexp(0., margin))
    grad = RIDGE * w - x.T @ (weights * err)
    return loss, grad


def check(w: np.ndarray, x: np.ndarray, weights: np.ndarray) -> dict:
    value, grad = objective(w, x, weights)
    residual = float(np.abs(grad).max())
    if not np.isfinite([value, residual]).all() or residual > TOL:
        raise ValueError("Fit outside gradient tolerance")
    return {"penalized_loss": value, "residual": residual}


def fit(data: Design, scalar: bool = False) -> tuple[np.ndarray, dict]:
    from scipy.optimize import minimize

    x = data.x.sum(axis=1, keepdims=True) if scalar else data.x
    result = minimize(objective, np.zeros(x.shape[1]), args=(x, data.weight),
                      method="BFGS", jac=True, options={"gtol": 1e-10, "maxiter": 500})
    audit = check(result.x, x, data.weight)
    w = np.broadcast_to(result.x, (data.x.shape[1],)).copy()
    return w, {**audit, "iterations": int(result.nit)}


def train(data: Design) -> tuple[dict[str, np.ndarray], dict]:
    weights = {"plain": np.ones(data.x.shape[1])}
    details = {}
    for name in ("learned", "scalar"):
        weights[name], details[name] = fit(data, name == "scalar")
    rng = np.random.Generator(np.random.PCG64(SEED))
    for rep in range(12):
        signs = 2 * rng.integers(0, 2, size=len(data.starts)) - 1
        direct = data.signed(signs)
        w, audit = fit(direct)
        key = f"shuffle_{rep:02d}"
        weights[key], details[key] = w, audit
        weights[key + "_reverse"] = -w
        details[key + "_reverse"] = check(-w, -direct.x, direct.weight)
    return weights, details
