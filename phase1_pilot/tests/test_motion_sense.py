from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from scripts.motion import sense
from scripts.motion.learning import balance
from scripts.motion.sense import (
    FIELDS,
    TRIALS,
    Archive,
    analyze,
    comparison,
    load_archive,
    matching,
    read_csv,
    segment,
)
from scripts.motion.study import cell_means
from scripts.motion.windows import AXES, LENGTH, Windows


def test_csv_headers_and_contiguous_windows() -> None:
    data = ",".join(FIELDS[::-1]) + "\n9,8,7,6,5,4,3,2,1\n"
    np.testing.assert_array_equal(read_csv(io.StringIO(data)), [[5, 7, 9, 7, 8, 9]])
    with pytest.raises(ValueError, match="columns"):
        read_csv(io.StringIO("attitude.roll\n0\n"))
    with pytest.raises(ValueError, match="Malformed"):
        read_csv(io.StringIO(",".join(FIELDS) + "\n1,2,3\n"))
    x = np.tile(np.arange(LENGTH * 6 + 45, dtype=float)[:, None], (1, 6))
    x[140, 0] = np.nan
    trial = segment(x)
    assert trial.counts["invalid"] == 2
    assert trial.counts["tail_rows"] == 45
    assert trial.counts["possible_pairs"] == 3 and trial.counts["pairs"] == 2
    left, right = trial.pairs.T
    np.testing.assert_array_equal(trial.windows[left, 0, 0], [256, 512])
    np.testing.assert_array_equal(trial.windows[right, 0, 0], [384, 640])
    np.testing.assert_array_equal(trial.windows[left, 1, -1] + 1, trial.windows[right, 1, 0])
    with pytest.raises(ValueError, match="Short"):
        segment(x[:30])


def test_zip_inventory_trial_boundaries_and_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "sense.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        for code, trials in TRIALS.items():
            for number in trials:
                for person in range(1, 25):
                    name = f"A_DeviceMotion_data/{code}_{number}/sub_{person}.csv"
                    row = f"{number},{person},1,0,0,0,5,6,7\n"
                    z.writestr(name, ",".join(FIELDS) + "\n" + row * 256)
    with pytest.raises(ValueError, match="archive"):
        load_archive(path)
    monkeypatch.setattr(sense, "SHA", hashlib.sha256(path.read_bytes()).hexdigest())
    archive = load_archive(path)
    assert archive.counts["pairs"] == 360 and archive.counts["windows"] == 1080
    _, test, pairs = archive.split(np.array([1, 9, 17]))
    assert len(pairs) == 45
    i, j = pairs.T
    np.testing.assert_array_equal(test.acceleration[i, 0, 0], test.acceleration[j, 0, 0])
    np.testing.assert_array_equal(test.person[i], test.acceleration[i, 1, 0])
    with ZipFile(path, "a") as z:
        z.writestr("A_DeviceMotion_data/unknown.csv", "unexpected")
    monkeypatch.setattr(sense, "SHA", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="inventory"):
        load_archive(path)


def test_known_matches_ties_and_swaps() -> None:
    x = np.array([[0., 1.], [1., 1.], [1., 3.], [1., 3.]])
    index = np.array([[0, 1], [2, 3]])
    np.testing.assert_array_equal(matching(x, x, index), [1, .5])
    np.testing.assert_array_equal(matching(x, x, index[:, ::-1]), [1, .5])
    np.testing.assert_array_equal(matching(x, x[[1, 0, 2, 3]], index), [0, .5])
    np.testing.assert_array_equal(matching(x, np.zeros_like(x), index), [.5, .5])
    # Identical margins have different paired consistency.
    left = np.full((8, 3), .6)
    right = np.full((8, 3), .5)
    draws = np.arange(8)[None, :]
    assert comparison(left - right, draws, .05)["passed"]
    left[:2] -= .3
    left[2:] += .1
    diff = comparison(left - right, draws, .05)
    assert diff["mean"] == pytest.approx(.1)
    assert diff["people"] == 18 and diff["groups"] == 6 and not diff["passed"]


def test_aggregate_uniform_credit_allows_only_roundoff() -> None:
    matrix = balance(np.ones(6 * 21, dtype=int), np.repeat(np.arange(6), 21))
    mean = cell_means(matrix, np.full(6 * 21, 1 / 16)).mean(axis=1)
    sense.check_roles_and_null([1] * 7, 7, mean)
    sense.check_roles_and_null([1] * 7, 7, np.nextafter(mean, 0.))
    with pytest.raises(ValueError, match="temporal null"):
        sense.check_roles_and_null([1] * 7, 7, mean + 1e-9)
    with pytest.raises(ValueError, match="role mismatch"):
        sense.check_roles_and_null([1] * 7, 6, mean)


def test_full_replication_on_new_synthetic_people() -> None:
    from scripts.motion.render import replication

    rng = np.random.default_rng(7800)
    ids = np.repeat(np.arange(1, 25), 24)
    labels = np.tile(np.repeat(np.arange(6), 4), 24)
    t = np.arange(LENGTH) * 2 * np.pi / LENGTH
    waves = 3 * np.sin(t + rng.uniform(0, 2 * np.pi, size=(len(ids), AXES, 1)))
    x = waves + rng.normal(size=waves.shape) + labels[:, None, None] / 5.
    y = waves + .3 * rng.normal(size=waves.shape)
    pairs = np.arange(len(ids)).reshape(-1, 2)
    counts = {"windows": len(ids), "pairs": len(pairs), "complete": len(ids), "invalid": 0,
              "trials": 144, "rows": len(ids) * LENGTH, "tail_rows": 0}
    archive = Archive(Windows(ids, labels, x, y), pairs, counts)
    metrics = analyze(archive)
    assert metrics["audit"]["fits"] == 56
    assert metrics["audit"]["pairs_by_activity"] == [48] * 6
    assert metrics["scores"]["A"]["match"] > .85
    assert metrics["decision"]["h78a"] == "met"
    assert metrics["tests"]["context"][0]["passed"] is None
    payload = json.loads(json.dumps(metrics, allow_nan=False))
    report = replication(dict(payload, execution={"git_sha": "b" * 40}, elapsed_seconds=1.))
    assert any("H78A met" in part for part in report)
    assert any("Jogging" in part and "Walking" in part for part in report)
    with pytest.raises(ValueError, match="Insufficient"):
        Archive(archive.data, pairs, dict(counts, invalid=50)).validate()
