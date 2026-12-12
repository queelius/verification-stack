"""EXP-078. Independent replication on Malekzadeh et al.'s MotionSense trials."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile

import numpy as np

from ..navigation.bundle import download
from ..navigation.common import git_head, record
from .learning import balance
from .readout import collect
from .study import CHANCE, FOLDS, Detail, cell_means
from .windows import ACTIVITIES, AXES, LENGTH, Float, Int, Windows

PLAN = "8e297bbc0db553da431d580079ab1aa87109381a"
SHA = "bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285"
URL = ("https://raw.githubusercontent.com/mmalekzadeh/motion-sense/"
       "261cb0d60611a049ab38127738e42cc510ed50f4/data/A_DeviceMotion_data.zip")
ARCHIVE = Path("runs/motion/motionsense.zip")
OUTPUT = Path("results/exp078_motion_sense.json")
TRIALS = {"wlk": (7, 8, 15), "ups": (3, 4, 12), "dws": (1, 2, 11),
          "sit": (5, 13), "std": (6, 14), "jog": (9, 16)}
FIELDS = tuple(f"{sensor}.{axis}" for sensor in ("gravity", "userAcceleration", "rotationRate")
               for axis in "xyz")
N = 24
GROUP = 3


def read_csv(fp: TextIO) -> Float:
    reader = csv.reader(fp, strict=True)
    header = next(reader)
    if any(header.count(field) != 1 for field in FIELDS):
        raise ValueError("Unexpected MotionSense columns")
    cols = [header.index(field) for field in FIELDS]

    def values():
        for row in reader:
            if len(row) != len(header):
                raise ValueError("Malformed MotionSense row")
            for index in cols:
                yield float(row[index].strip() or "nan")

    data = np.fromiter(values(), dtype=float).reshape(-1, 3, AXES)
    return np.column_stack([data[:, 0] + data[:, 1], data[:, 2]])


@dataclass(frozen=True)
class Trial:
    windows: Float
    pairs: Int
    counts: dict[str, int]


def segment(x: Float) -> Trial:
    """Index original rows before dropping windows. No trial or missing-row splices."""
    if x.shape[1:] != (2 * AXES,) or len(x) < LENGTH:
        raise ValueError("Short or invalid trial")
    stride = LENGTH // 2
    view = np.lib.stride_tricks.sliding_window_view(x, LENGTH, axis=0)[::stride]
    keep = np.isfinite(view).all(axis=(1, 2))
    starts = np.arange(0, len(view) - 2, 4, dtype=np.int64)
    candidates = np.column_stack([starts, starts + 2])
    accepted = candidates[keep[candidates].all(axis=1)]
    pairs = (keep.cumsum() - 1)[accepted]
    return Trial(view[keep], pairs, {
        "trials": 1, "rows": len(x), "tail_rows": (len(x) - LENGTH) % stride,
        "complete": len(view), "invalid": int((~keep).sum()), "windows": int(keep.sum()),
        "possible_pairs": len(candidates), "pairs": len(accepted),
    })


@dataclass(frozen=True)
class Archive:
    data: Windows
    pairs: Int
    counts: dict[str, int]

    def validate(self) -> None:
        self.data.validate(N)
        ids, activity = self.data.person, self.data.label
        if not np.array_equal(np.unique(ids), np.arange(1, N + 1)):
            raise ValueError("Unknown participant IDs")
        left, right = self.pairs.T
        if (not np.array_equal(ids[left], ids[right])
                or not np.array_equal(activity[left], activity[right])
                or np.unique(self.pairs).size != self.pairs.size):
            raise ValueError("Invalid within-trial pairs")
        counts = np.bincount((ids[left] - 1) * ACTIVITIES + activity[left], minlength=N * ACTIVITIES)
        if counts.min() < 2 or self.counts["invalid"] > .01 * self.counts["complete"]:
            raise ValueError("Insufficient valid trials")
        if self.counts["windows"] != len(ids) or self.counts["pairs"] != len(left):
            raise ValueError("Window count mismatch")

    def split(self, people: Int) -> tuple[Windows, Windows, Int]:
        held = np.isin(self.data.person, people)

        def select(mask: np.ndarray) -> Windows:
            d = self.data
            return Windows(d.person[mask], d.label[mask], d.acceleration[mask], d.gyro[mask])

        if not np.array_equal(held[self.pairs[:, 0]], held[self.pairs[:, 1]]):
            raise ValueError("Pair crossed splits")
        positions = held.cumsum() - 1
        return select(~held), select(held), positions[self.pairs[held[self.pairs[:, 0]]]]


def load_archive(path: Path = ARCHIVE) -> Archive:
    if path.stat().st_size > 80_000_000 or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected MotionSense archive")
    expected = {
        f"A_DeviceMotion_data/{code}_{trial}/sub_{person}.csv": (person, activity)
        for activity, (code, ids) in enumerate(TRIALS.items())
        for trial in ids for person in range(1, N + 1)
    }
    signals, subjects, labels, pairs = [], [], [], []
    totals: dict[str, int] = {}
    with ZipFile(path) as stream:
        files = [n for n in stream.namelist() if n.startswith("A_DeviceMotion_data/") and n.endswith(".csv")]
        if set(files) != set(expected) or len(files) != len(expected):
            raise ValueError("Unexpected MotionSense inventory")
        for name, (person, label) in expected.items():
            with stream.open(name) as fp:
                data = segment(read_csv(io.TextIOWrapper(fp, encoding="utf-8-sig", newline="")))
            pairs.append(data.pairs + totals.get("windows", 0))
            for key, value in data.counts.items():
                totals[key] = totals.get(key, 0) + value
            signals.append(data.windows)
            subjects.append(np.full(len(data.windows), person))
            labels.append(np.full(len(data.windows), label))
    array = np.concatenate(signals)
    windows = Windows(np.concatenate(subjects), np.concatenate(labels), array[:, :AXES], array[:, AXES:])
    result = Archive(windows, np.concatenate(pairs), totals)
    result.validate()
    return result


def matching(predicted: Float, actual: Float, pairs: Int) -> Float:
    i, j = pairs.T
    diff = ((predicted[i] - predicted[j]) * (actual[i] - actual[j])).sum(axis=1)
    true = ((predicted[i] - actual[i]) ** 2 + (predicted[j] - actual[j]) ** 2).sum(axis=1)
    swapped = ((predicted[j] - actual[i]) ** 2 + (predicted[i] - actual[j]) ** 2).sum(axis=1)
    if not np.allclose(swapped - true, 2 * diff, atol=1e-8, rtol=1e-9):
        raise ValueError("Assignments do not reproduce")
    return np.where(np.abs(diff) <= 1e-10, .5, diff > 0)


def comparison(values: Float, draws: Int, margin: float | None) -> Detail:
    if values.shape != (N // GROUP, GROUP) or not np.isfinite(values).all():
        raise ValueError("Observation mismatch")
    means = values.mean(axis=1)
    people, groups = int((values > 1e-12).sum()), int((means > 1e-12).sum())
    lo, hi = np.quantile(means[draws].mean(axis=1), [.025, .975])
    mean = float(means.mean())
    return {"mean": mean, "low": float(lo), "high": float(hi), "people": people, "groups": groups,
            "margin": margin, "passed": None if margin is None else mean >= margin and people >= 19 and groups >= 6}


def check_roles_and_null(sizes: list[int], rows: int, averages: Float) -> None:
    if len(sizes) != FOLDS or sum(sizes) != rows:
        raise ValueError("Training role mismatch")
    # Exact 1/16 credit is checked for every window in collect. Unequal cell
    # counts can introduce roundoff in the mean of those identical values.
    if not np.allclose(averages, CHANCE, rtol=0, atol=1e-12):
        raise ValueError("Averaged temporal null mismatch")


def analyze(data: Archive) -> Detail:
    data.validate()
    groups = np.random.default_rng(7800).permutation(np.arange(1, N + 1)).reshape(-1, GROUP)
    collected: dict[str, dict[str, list[Float]]] = {}
    seen = pair_count = 0
    for ids in groups:
        train, test, pairs = data.split(ids)
        seen += len(test.person)
        pair_count += len(pairs)
        means = balance(test.person, test.label)
        pair_means = balance(test.person[pairs[:, 0]], test.label[pairs[:, 0]])

        def match(p: Float, y: Float, index: Int = pairs, weights: Float = pair_means) -> Float:
            return cell_means(weights, matching(p, y, index))

        correct, errors, sizes = collect(train, test, test_people=GROUP, match=match)
        check_roles_and_null(sizes, len(train.person), errors["B"]["timing"])
        for arm, rows in correct.items():
            out = collected.setdefault(arm, {})
            cells = np.stack([cell_means(means, row) for row in rows]).mean(axis=0)
            out.setdefault("recall", []).append(cells)
            for key, cube in errors.get(arm, {}).items():
                out.setdefault(key, []).append(cube.mean(axis=0))
    if (seen, pair_count) != (len(data.data.person), len(data.pairs)):
        raise ValueError("Test groups do not partition the archive")
    scores, by_subject = {}, {}
    for name, out in collected.items():
        values = {k: np.stack(rows) for k, rows in out.items()}
        by_subject[name] = {k: v.mean(axis=2) if v.ndim == 3 else v for k, v in values.items()}
        score: Detail = {"accuracy": float(values["recall"].mean()),
                         "recall": values["recall"].mean(axis=(0, 1)).tolist()}
        if "match" in values:
            per_class = values["match"].mean(axis=(0, 1))
            score.update({k: float(v.mean()) for k, v in values.items() if k != "recall"})
            score.update({"matching_by_activity": per_class.tolist(),
                          "moving": float(per_class[[0, 1, 2, 5]].mean()),
                          "stationary": float(per_class[3:5].mean())})
        scores[name] = score
    draws = np.random.default_rng(7801).integers(0, len(groups), size=(20_000, len(groups)))
    rules = {
        "h78a": [("A", "B", "explained", .01), ("A", "B", "match", .05), ("A", None, "match", .10)],
        "h78b": [("B", "A", "recall", .05)],
        "h78c": [("A_q", "A", "recall", .05), ("B_q", "A_q", "recall", .05)],
        "h78d": [("S", "A", "recall", .05), ("S_q", "A_q", "recall", .05)],
        "context": [("B", "S", "recall", None), ("B_q", "S_q", "recall", None)],
    }
    tests = {}
    for key, comparisons in rules.items():
        rows = []
        for a, b, metric, threshold in comparisons:
            baseline = by_subject[b][metric] if b else .5
            result = comparison(by_subject[a][metric] - baseline, draws, threshold)
            rows.append({"a": a, "b": b or "chance", "metric": metric, **result})
        tests[key] = rows
    decision = {k: "met" if all(v["passed"] for v in rows) else "missed"
                for k, rows in tests.items() if k != "context"}
    left = data.pairs[:, 0]
    return {"decision": decision, "scores": scores, "tests": tests,
            "audit": {**data.counts, "people": N, "group_size": GROUP, "fits": FOLDS * len(groups),
                      "split_seed": 7800, "bootstrap_seed": 7801, "draws": len(draws),
                      "pairs_by_activity": np.bincount(data.data.label[left]).tolist(),
                      "windows_by_activity": np.bincount(data.data.label).tolist()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "run"))
    args = parser.parse_args()
    if args.action == "fetch":
        download(ARCHIVE, URL, SHA, 80_000_000)
        return
    started = time.monotonic()
    code = git_head()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    results = analyze(load_archive())
    OUTPUT.parent.mkdir(exist_ok=True)
    record("EXP-078", PLAN, code, started, results, OUTPUT, seconds_limit=720,
           extra_inputs={URL: SHA}, default_archive=False)


if __name__ == "__main__":
    main()
