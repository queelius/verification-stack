"""Linear reduced-rank prediction under different ways of pairing observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .windows import ACTIVITIES, AXES, BLOCKS, SUMMARY, Float, Int

RIDGE = 0.1


def group_mean(y: Float, codes: Int) -> Float:
    """Average all permutations of y within each group, with equal window weights."""
    _, index, counts = np.unique(codes, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), y.shape[1]))
    np.add.at(sums, index, y)
    averaged = sums / counts[:, None]
    if not np.allclose(counts @ averaged, y.sum(axis=0), atol=1e-8, rtol=1e-10):
        raise ValueError("Group averaging changed marginals")
    return averaged[index]


def assignments(y: Float, people: Int, label: Int) -> dict[str, Float]:
    """Return targets with the correct centered cross product for each coupling.

    The centered X annihilates any constant column. Every signed block has
    expectation zero under cyclic shifts before training-mean subtraction.
    """
    invariant = y.copy()
    invariant[:, SUMMARY:] = 0
    return {
        "A": y,
        "B": invariant,
        "C": group_mean(invariant, people * ACTIVITIES + label),
        "D": group_mean(invariant, people),
    }


@dataclass(frozen=True)
class Projection:
    encoder: Float
    decoder: Float
    strength: Float

    def encode(self, x: Float, width: int) -> Float:
        if width > len(self.strength) or self.strength[width - 1] <= 1e-12:
            raise ValueError("Insufficient rank")
        return x @ self.encoder[:, :width]


@dataclass(frozen=True)
class Prediction:
    x: Float
    invroot: Float
    pca: Float

    @classmethod
    def fit(cls, x: Float) -> Prediction:
        if not np.allclose(x.mean(axis=0), 0, atol=1e-10):
            raise ValueError("X must be centered on training rows")
        values, vectors = np.linalg.eigh(x.T @ x / len(x))
        scaled = vectors / np.sqrt(values + RIDGE)
        return cls(x, scaled @ vectors.T, scaled[:, ::-1])

    def predict(self, y: Float) -> Projection:
        cross = self.x.T @ y / len(self.x)
        u, s, vh = np.linalg.svd(self.invroot @ cross, full_matrices=False)
        encoder = self.invroot @ u
        decoder = s[:, None] * vh
        gram = self.x.T @ self.x / len(self.x) + RIDGE * np.eye(self.x.shape[1])
        if not np.allclose(encoder @ decoder, np.linalg.solve(gram, cross), atol=1e-10, rtol=1e-10):
            raise ValueError("Full regression does not reproduce")
        return Projection(encoder, decoder, s)


def orientation(predicted: Float, temporal: Float) -> Float:
    """Fractional rank-one credit. Rotate the measurements before column centering."""
    p = predicted[:, SUMMARY:].reshape(-1, AXES, BLOCKS)
    if temporal.shape != p.shape:
        raise ValueError("Incompatible rotations")
    scores = np.column_stack([
        (p * np.roll(temporal, shift, axis=-1)).sum(axis=(1, 2)) for shift in range(BLOCKS)
    ])
    top = scores >= scores.max(axis=1, keepdims=True) - 1e-10
    return top[:, 0] / top.sum(axis=1)


def balance(people: Int, label: Int) -> Float:
    """Map windows to their mean in every person × activity cell."""
    ids, group = np.unique(people, return_inverse=True)
    cells = len(ids) * ACTIVITIES
    code = group * ACTIVITIES + label
    counts = np.bincount(code, minlength=cells)
    if len(counts) != cells or np.any(counts == 0):
        raise ValueError("Empty person/activity cell")
    result = np.zeros((cells, len(label)))
    result[code, np.arange(len(label))] = 1 / counts[code]
    return result


def classify(support: Float, label: Int, weights: Float, test: Float) -> Int:
    """Weighted ridge with a common scale. Rotating a subspace leaves scores intact."""
    center = weights @ support
    centered = support - center
    rms = np.sqrt(weights @ np.square(centered).mean(axis=1))
    if not (np.isfinite(rms) and rms > 0):
        raise ValueError("Degenerate labeled examples")
    z = centered / rms
    targets = np.eye(ACTIVITIES)[label]
    bias = weights @ targets
    zw = z.T * weights
    beta = np.linalg.solve(zw @ z + RIDGE * np.eye(z.shape[1]), zw @ (targets - bias))
    scores = (test - center) @ beta / rms + bias
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return scores.argmax(axis=1)
