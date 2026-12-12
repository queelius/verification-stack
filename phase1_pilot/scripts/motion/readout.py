"""EXP-077. Change the reader, the deployment input, and the target weighting separately."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..navigation.common import git_head, record
from .learning import Prediction, assignments, balance, classify, orientation
from .study import FOLDS, PRIMARY, Detail, cell_means, contrast, roles
from .study import OUTPUT as REFERENCE
from .windows import (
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

PLAN = "de13e8e5ddd59a790a19ed23978b5d9b0cb53638"
REF_SHA = "a0d2e0c62ea44c70fd6441a55ec0b6c811f3d64384f97fb8916ed8967d60d915"
OUTPUT = Path("results/exp077_readout.json")
PHASE_WEIGHT = SUMMARY / (FEATURES - SUMMARY)


def normalize(x: Float, support: Int, weights: Float) -> Float:
    centered = x - weights @ x[support]
    scale = np.sqrt(weights @ np.square(centered[support]).mean(axis=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate block")
    return centered / scale


def quadratic(x: Float, support: Int, weights: Float) -> Float:
    """Symmetric tensor features preserve the degree-two polynomial kernel."""
    z = normalize(x, support, weights)
    i, j = np.triu_indices(z.shape[1])
    products = z[:, i] * z[:, j] * np.where(i == j, 1., np.sqrt(2.))
    probe = z[::91]
    if not np.allclose(products[::91] @ products[::91].T, (probe @ probe.T) ** 2, atol=1e-10, rtol=1e-10):
        raise ValueError("Squared kernel mismatch")
    return np.column_stack([z, normalize(products, support, weights)])


def total_and_parts(truth: Float, forecast: Float, means: Float) -> dict[str, Float]:
    """Both contributions are expressed against the *same* full null error per person."""
    def by_person(v: Float) -> Float:
        return cell_means(means, v.sum(axis=1)).mean(axis=1)

    base = np.square(truth)
    error = np.square(truth - forecast)
    denominator = by_person(base)
    if (denominator <= 0).any():
        raise ValueError("Zero null error")
    gain = base - error
    summary = by_person(gain[:, :SUMMARY]) / denominator
    signed = by_person(gain[:, SUMMARY:]) / denominator
    full = 1 - by_person(error) / denominator
    if not np.allclose(full, summary + signed, atol=1e-11, rtol=1e-11):
        raise ValueError("Gyro contributions fail to reconcile")
    return {"explained": full, "summary_gain": summary, "signed_gain": signed}


def pooled(x: Float, encoder: Float, raw: Float, fit: Int, shifted: Float) -> Float:
    """Mean of all shifted encoder inputs up to one constant removed by the intercept."""
    z = x[:, :SUMMARY] @ encoder[:SUMMARY]
    # Use a literal average of the shifted raw records to check the analytic shortcut.
    scale = raw[fit].std(axis=0)
    scale[SUMMARY:] = np.repeat(raw[fit, SUMMARY:].reshape(-1, AXES, BLOCKS).std(axis=(0, 2)), BLOCKS)
    check = ((shifted - raw[fit].mean(axis=0)) / scale) @ encoder
    offset = z[::97] - check
    if not np.allclose(offset, offset[0], atol=1e-8, rtol=1e-8):
        raise ValueError("Pooled representation disagrees with averaged rotations")
    return z


def predict_balanced(model: Prediction, y: Float, x: Float, held: Int,
                     relative: float = PHASE_WEIGHT) -> tuple[Float, Float]:
    scale = np.ones(FEATURES)
    scale[SUMMARY:] = np.sqrt(relative)
    candidate = model.predict(y * scale)
    encoding = candidate.encode(x[held], PRIMARY)
    prediction = (encoding @ candidate.decoder[:PRIMARY]) / scale
    # For a fixed encoder, ordinary and rescaled responses give identical decoded units.
    basis = candidate.encoder[:, :PRIMARY]
    check = encoding @ (basis.T @ model.x.T @ y / len(model.x))
    if not np.allclose(check, prediction, atol=1e-9, rtol=1e-9):
        raise ValueError("Gyro rescaling failed")
    return basis, prediction


def verify_replay(scores: Detail, diffs: Detail, ref: Detail, sizes: list[int], n: int) -> int:
    if ref["audit"]["labeled_windows_by_fit"] != sizes or ref["audit"]["test_windows"] != n:
        raise ValueError("Unexpected reference split")
    checks = 0
    for key in ("A", "B", "P", "S", "summary", "full"):
        original = ref["scores"][key + "6" if key in ("A", "B", "P") else key]
        for field in ("accuracy", "recall", "explained", "timing", "correct"):
            if field in original:
                if not np.allclose(scores[key][field], original[field], atol=1e-8, rtol=0):
                    raise ValueError(f"Replay mismatch for {key} {field}")
                checks += 1
    for field in ("mean", "low", "high", "people", "fits"):
        if abs(diffs["A_B"][field] - ref["differences"]["A6_vs_B6"]["accuracy"][field]) > 1e-8:
            raise ValueError("Original activity contrast did not reproduce")
        checks += 1
    return checks


def collect(
    train: Windows, test: Windows, *, test_people: int = 9,
    match: Callable[[Float, Float], Float] | None = None,
) -> tuple[dict[str, Float], dict[str, dict[str, Float]], list[int]]:
    train.validate(21)
    test.validate(test_people)
    if np.intersect1d(train.person, test.person).size:
        raise ValueError("Participant leakage")
    held = np.arange(len(train.label), len(train.label) + len(test.label))
    acceleration = np.concatenate([train.acceleration, test.acceleration])
    raw = features(acceleration)
    cheap = simple(acceleration)
    gyro = features(np.concatenate([train.gyro, test.gyro]))
    shifted = np.mean([features(np.roll(acceleration[::97], i * (LENGTH // BLOCKS), axis=2))
                       for i in range(BLOCKS)], axis=0)
    means = balance(test.person, test.label)
    correct: dict[str, list[Float]] = defaultdict(list)
    errors: dict[str, dict[str, list[Float]]] = {k: defaultdict(list) for k in ("A", "B", "E")}
    sizes = []
    for j in range(FOLDS):
        fit, support = roles(train.person, j)
        sizes.append(len(support))
        weights = balance(train.person[support], train.label[support]).mean(axis=0)
        x, y, s = (standardized(data, fit) for data in (raw, gyro, cheap))
        model = Prediction.fit(x[fit])
        target = assignments(y[fit], train.person[fit], train.label[fit])
        time_scale = gyro[fit, SUMMARY:].reshape(-1, AXES, BLOCKS).std(axis=(0, 2))
        temporal = gyro[held, SUMMARY:].reshape(-1, AXES, BLOCKS) / time_scale[None, :, None]
        basis = {"P": model.pca[:, :PRIMARY]}
        forecasts = {}
        for k in ("A", "B"):
            projected = model.predict(target[k])
            basis[k] = projected.encoder[:, :PRIMARY]
            forecasts[k] = projected.encode(x[held], PRIMARY) @ projected.decoder[:PRIMARY]
        basis["E"], forecasts["E"] = predict_balanced(model, y[fit], x, held)
        arms = {"S": s, "summary": x[:, :SUMMARY], "full": x}
        for name, mat in basis.items():
            arms[name] = x @ mat
            arms[name + "_pool"] = pooled(x, mat, raw, fit, shifted)
        for name in ("A", "B", "E", "P", "S"):
            arms[name + "_q"] = quadratic(arms[name], support, weights)
        for name, z in arms.items():
            chosen = classify(z[support], train.label[support], weights, z[held])
            correct[name].append((chosen == test.label).astype(float))
        for name, forecast in forecasts.items():
            parts = total_and_parts(y[held], forecast, means)
            timing = orientation(forecast, temporal)
            if name == "B" and not np.all(timing == 1 / BLOCKS):
                raise ValueError("Uniform timing credit failed before averaging")
            parts["timing"] = cell_means(means, timing).mean(axis=1)
            if match is not None:
                parts["match"] = match(forecast, y[held])
            for field, values in parts.items():
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite gyro score")
                errors[name][field].append(values)
    return ({k: np.stack(v) for k, v in correct.items()},
            {k: {field: np.stack(v) for field, v in parts.items()} for k, parts in errors.items()}, sizes)


def summarize_readout(train: Windows, test: Windows, ref: Detail) -> Detail:
    correct, errors, sizes = collect(train, test)
    means = balance(test.person, test.label)
    draws = np.random.default_rng(7600).integers(0, 9, size=(20_000, 9))
    scores: Detail = {}
    accuracy = {}
    for name, rows in correct.items():
        by_cell = np.stack([cell_means(means, row) for row in rows])
        accuracy[name] = by_cell.mean(axis=2)
        scores[name] = {
            "accuracy": float(by_cell.mean()), "recall": by_cell.mean(axis=(0, 1)).tolist(),
            "correct": int(rows.sum()), **{k: float(v.mean()) for k, v in errors.get(name, {}).items()},
        }
    comparisons: Detail = {}
    for a, b in (("A", "B"), ("E", "A"), ("E", "B"), ("A_q", "S_q"), ("A_q", "B_q"),
                 ("A_pool", "B_pool"), ("E_q", "S_q"), ("B_q", "S_q"), ("P_q", "S_q"),
                 *((key, key.split("_")[0]) for key in correct if "_" in key)):
        delta = accuracy[a] - accuracy[b]
        row = contrast(delta, draws, .01 if (a, b) == ("A_q", "S_q") else 0.)
        flips = correct[a] - correct[b]
        for field, sign in (("rescues", 1), ("losses", -1)):
            row[field] = float(np.mean([cell_means(means, item == sign) for item in flips]))
        if abs(row["rescues"] - row["losses"] - row["mean"]) > 1e-10:
            raise ValueError("Reader switches do not reconcile")
        comparisons[f"{a}_{b}"] = row
    count = verify_replay(scores, comparisons, ref, sizes, len(test.person))
    gap = accuracy["B"] - accuracy["A"]
    gyro = {k: v["explained"] for k, v in errors.items()}
    effects = {
        "h77a": (accuracy["A_q"] - accuracy["A"] - .5 * gap,
                 .5 * gap - (accuracy["B_q"] - accuracy["A_q"])),
        "h77b": (accuracy["A_pool"] - accuracy["A"] - .5 * gap,
                 .5 * gap - (accuracy["B_pool"] - accuracy["A_pool"])),
        "h77c": (accuracy["E"] - .5 * (accuracy["A"] + accuracy["B"]),
                 gyro["E"] - .5 * (gyro["A"] + gyro["B"])),
        "h77d": (accuracy["A_q"] - accuracy["S_q"],),
    }
    tests: Detail = {}
    for name, values in effects.items():
        tests[name] = [contrast(v, draws, .01 if name == "h77d" else 0.) for v in values]
        for item in tests[name]:
            item["passed"] &= item["mean"] > 1e-12
    verdict = {name: "met" if all(d["passed"] for d in items) else "missed" for name, items in tests.items()}
    return {"scores": scores, "comparisons": comparisons, "tests": tests, "decision": verdict,
            "audit": {"replay_checks": count, "labeled_windows_by_fit": sizes,
                      "test_windows": len(test.label), "phase_weight": PHASE_WEIGHT,
                      "folds": FOLDS, "width": PRIMARY, "seed": 7600, "bootstrap": len(draws)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    started = time.monotonic()
    code = git_head()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source = args.reference.read_bytes()
    if hashlib.sha256(source).hexdigest() != REF_SHA:
        raise ValueError("Unexpected EXP-076 reference")
    results = summarize_readout(*load(), json.loads(source))
    OUTPUT.parent.mkdir(exist_ok=True)
    record("EXP-077", PLAN, code, started, results, OUTPUT, seconds_limit=600,
           extra_inputs={URL: SHA, str(REFERENCE): REF_SHA}, default_archive=False)


if __name__ == "__main__":
    main()
