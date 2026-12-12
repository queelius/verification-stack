"""EXP-076. Fit the paired-sensor comparison once, saving only aggregate results."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..navigation.bundle import download
from ..navigation.common import git_head, record
from .learning import RIDGE, Prediction, assignments, balance, classify, orientation
from .windows import (
    ACTIVITIES,
    ARCHIVE,
    AXES,
    BLOCKS,
    FEATURES,
    LENGTH,
    SHA,
    SUMMARY,
    URL,
    Float,
    Int,
    Windows,
    features,
    load,
    simple,
    standardized,
)

PLAN = "d1a18b0dc53c8b30a0fe79255cecd49b9209b29a"
OUTPUT = Path("results/exp076_motion.json")
WIDTHS = (3, 6, 12)
PRIMARY = 6
FOLDS = 7
CHANCE = 1 / BLOCKS
PAIRS = (("A", "B"), ("B", "C"), ("B", "D"), ("B", "P"), ("B", "S"))
Detail = dict[str, Any]


def roles(people: Int, fold: int) -> tuple[Int, Int]:
    ordered = np.unique(people)
    if len(ordered) != 21 or not 0 <= fold < FOLDS:
        raise ValueError("Unregistered training split")
    labeled = np.isin(people, ordered[fold::FOLDS])
    return np.flatnonzero(~labeled), np.flatnonzero(labeled)


@dataclass(frozen=True)
class Outcome:
    correct: Float
    explained: Float | None = None
    timing: Float | None = None


def check_predictions(x: Float, y: Float, test: Float, predictions: Float,
                      support: Float, labels: Int, weights: Float, held: Float,
                      chosen: Int) -> None:
    """Recompute the reduced-rank solution in target space and use augmented least squares."""
    gram = x.T @ x / len(x) + RIDGE * np.eye(x.shape[1])
    cross = x.T @ y / len(x)
    unconstrained = np.linalg.solve(gram, cross)
    _, directions = np.linalg.eigh(cross.T @ unconstrained)
    space = directions[:, -PRIMARY:]
    alt = (test @ unconstrained @ space) @ space.T
    if not np.allclose(alt, predictions, atol=1e-8, rtol=1e-8):
        raise ValueError("Target-space regression disagrees")
    mean = np.average(support, axis=0, weights=weights)
    scale = np.sqrt(np.average(((support - mean) ** 2).sum(axis=1), weights=weights) / PRIMARY)
    design = np.column_stack([np.ones(len(support)), (support - mean) / scale])
    penalty = np.sqrt(RIDGE) * np.eye(PRIMARY + 1)[1:]
    design = np.vstack([np.sqrt(weights)[:, None] * design, penalty])
    classes = np.sqrt(weights)[:, None] * np.eye(ACTIVITIES)[labels]
    rhs = np.vstack([classes, np.zeros((PRIMARY, ACTIVITIES))])
    beta, *_ = np.linalg.lstsq(design, rhs, rcond=None)
    scores = np.column_stack([np.ones(len(held)), (held - mean) / scale]) @ beta
    if not np.array_equal(scores.argmax(axis=1), chosen):
        raise ValueError("Independent classifier disagrees")


def cell_means(weights: Float, values: Float) -> Float:
    return (weights @ values).reshape(-1, ACTIVITIES)


def evaluate(train: Windows, test: Windows) -> tuple[list[dict[str, Outcome]], Float, list[int]]:
    train.validate(21)
    test.validate(9)
    if np.intersect1d(train.person, test.person).size:
        raise ValueError("Participant leakage")
    n = len(train.label)
    held = np.arange(n, n + len(test.label))
    accel = np.concatenate([train.acceleration, test.acceleration])
    gyro = np.concatenate([train.gyro, test.gyro])
    raw_x, raw_y, raw_s = features(accel), features(gyro), simple(accel)
    sample = gyro[::97]
    shifted = features(np.roll(sample, LENGTH // BLOCKS, axis=-1))
    original = raw_y[::97]
    if (not np.allclose(original[:, :SUMMARY], shifted[:, :SUMMARY], atol=1e-9, rtol=1e-9)
            or not np.allclose(np.roll(original[:, SUMMARY:].reshape(-1, AXES, BLOCKS), 1, axis=2),
                               shifted[:, SUMMARY:].reshape(-1, AXES, BLOCKS), atol=1e-10)):
        raise ValueError("Rotations change the wrong coordinates")
    test_means = balance(test.person, test.label)
    results: list[dict[str, Outcome]] = []
    support_sizes = []
    for fold in range(FOLDS):
        fit, support = roles(train.person, fold)
        support_sizes.append(len(support))
        w = balance(train.person[support], train.label[support]).mean(axis=0)
        x, y, cheap = (standardized(data, fit) for data in (raw_x, raw_y, raw_s))
        temporal_scale = raw_y[fit, SUMMARY:].reshape(-1, AXES, BLOCKS).std(axis=(0, 2))
        temporal = raw_y[held, SUMMARY:].reshape(-1, AXES, BLOCKS) / temporal_scale[None, :, None]
        base_error = cell_means(test_means, np.square(y[held]).mean(axis=1)).mean(axis=1)
        if (base_error <= 0).any():
            raise ValueError("Constant targets")
        model = Prediction.fit(x[fit])
        targets = assignments(y[fit], train.person[fit], train.label[fit])
        fitted = {k: model.predict(v) for k, v in targets.items()}
        group: dict[str, Outcome] = {}
        for name, z in (("S", cheap), ("summary", x[:, :SUMMARY]), ("full", x)):
            decisions = classify(z[support], train.label[support], w, z[held])
            group[name] = Outcome((decisions == test.label).astype(float))
        for width in WIDTHS:
            z = x @ model.pca[:, :width]
            decisions = classify(z[support], train.label[support], w, z[held])
            group[f"P{width}"] = Outcome((decisions == test.label).astype(float))
            for name, projection in fitted.items():
                z = projection.encode(x, width)
                decisions = classify(z[support], train.label[support], w, z[held])
                predicted = z[held] @ projection.decoder[:width]
                error = cell_means(test_means, ((predicted - y[held]) ** 2).mean(axis=1)).mean(axis=1)
                credit = orientation(predicted, temporal)
                if name != "A" and not np.all(credit == CHANCE):
                    raise ValueError("Averaging retained timing")
                if width == PRIMARY:
                    check_predictions(x[fit], targets[name], x[held], predicted, z[support],
                                      train.label[support], w, z[held], decisions)
                group[f"{name}{width}"] = Outcome(
                    (decisions == test.label).astype(float),
                    1 - error / base_error, cell_means(test_means, credit).mean(axis=1),
                )
        results.append(group)
    if sum(support_sizes) != n:
        raise ValueError("Some labeled rows were used twice")
    return results, test_means, support_sizes


def contrast(delta: Float, draws: Int, margin: float) -> Detail:
    if delta.shape != (FOLDS, 9) or not np.isfinite(delta).all():
        raise ValueError("Unexpected score shape")
    by_person, by_fit = delta.mean(axis=0), delta.mean(axis=1)
    low, high = np.quantile(by_person[draws].mean(axis=1), (0.025, 0.975))
    wins = int((by_person > 1e-12).sum())
    fits = int((by_fit > 1e-12).sum())
    mean = float(delta.mean())
    return {"mean": mean, "low": float(low), "high": float(high),
            "people": wins, "fits": fits, "threshold": margin,
            "passed": mean >= margin and wins >= 8 and fits >= 5}


def summarize(results: list[dict[str, Outcome]], weights: Float, sizes: list[int]) -> Detail:
    draws = np.random.default_rng(7600).integers(0, 9, size=(20_000, 9))
    scores: dict[str, Detail] = {}
    details: dict[str, dict[str, Float]] = defaultdict(dict)
    for key in results[0]:
        rows = [fit[key] for fit in results]
        by_cell = np.stack([cell_means(weights, r.correct) for r in rows])
        details[key]["accuracy"] = by_cell.mean(axis=2)
        scores[key] = {"recall": by_cell.mean(axis=(0, 1)).tolist(),
                       "accuracy": float(by_cell.mean()), "correct": int(sum(r.correct.sum() for r in rows))}
        if rows[0].explained is not None:
            for metric in ("explained", "timing"):
                values = np.stack([getattr(r, metric) for r in rows])
                details[key][metric] = values
                scores[key][metric] = float(values.mean())
    diffs = {}
    for width in WIDTHS:
        for left, right in PAIRS:
            a, b = f"{left}{width}", f"{right}{width}" if right != "S" else right
            change = np.stack([group[a].correct - group[b].correct for group in results])
            rescues, losses = (np.stack([cell_means(weights, row == sign).mean(axis=1)
                                         for row in change]) for sign in (1, -1))
            delta = details[a]["accuracy"] - details[b]["accuracy"]
            if not np.allclose(delta, rescues - losses, atol=1e-12):
                raise ValueError("Rescues and losses fail to reconcile")
            pair = {"accuracy": contrast(delta, draws, .01),
                    "rescues": float(rescues.mean()), "losses": float(losses.mean()),
                    "added": int((change > 0).sum()), "lost": int((change < 0).sum())}
            if "explained" in details[b]:
                pair["explained"] = contrast(details[a]["explained"] - details[b]["explained"], draws, .01)
            if left == "A":
                pair["reverse"] = contrast(-delta, draws, .01)
                pair["timing"] = contrast(details[a]["timing"] - CHANCE, draws, .08)
            diffs[f"{a}_vs_{b}"] = pair
    ab, bc = diffs["A6_vs_B6"], diffs["B6_vs_C6"]
    tests = {"h76a": ab["explained"]["passed"] and ab["timing"]["passed"],
             "h76b": ab["accuracy"]["passed"],
             "h76b_reverse": ab["reverse"]["passed"],
             "h76c": all(diffs[f"B6_vs_{ref}"]["accuracy"]["passed"] for ref in ("D6", "P6", "S")),
             "h76d": bc["explained"]["passed"] and bc["accuracy"]["passed"]}
    return {"decision": {k: "met" if v else "missed" for k, v in tests.items()},
            "scores": scores, "differences": diffs,
            "audit": {"regression_and_classifier_checks": FOLDS * 4, "temporal_null": CHANCE,
                      "primary": PRIMARY, "widths": list(WIDTHS), "features": FEATURES,
                      "test_windows": weights.shape[1], "test_people": weights.shape[0] // ACTIVITIES,
                      "train_windows": sum(sizes), "labeled_windows_by_fit": sizes,
                      "support_people": 3, "representation_people": 18, "bootstraps": len(draws),
                      "seed": 7600, "ridge": RIDGE}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "run"))
    args = parser.parse_args()
    if args.action == "fetch":
        download(ARCHIVE, URL, SHA, 70_000_000)
        return
    started = time.monotonic()
    code = git_head()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    data = summarize(*evaluate(*load()))
    OUTPUT.parent.mkdir(exist_ok=True)
    record("EXP-076", PLAN, code, started, data, OUTPUT, seconds_limit=600,
           extra_inputs={URL: SHA}, default_archive=False)


if __name__ == "__main__":
    main()
