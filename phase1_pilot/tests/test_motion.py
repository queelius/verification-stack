from __future__ import annotations

import hashlib
import io
import json
from itertools import permutations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from scripts.motion import windows
from scripts.motion.learning import (
    RIDGE,
    Prediction,
    assignments,
    balance,
    classify,
    group_mean,
    orientation,
)
from scripts.motion.readout import (
    normalize,
    pooled,
    predict_balanced,
    quadratic,
    summarize_readout,
    total_and_parts,
    verify_replay,
)
from scripts.motion.study import CHANCE, contrast, evaluate, roles, summarize
from scripts.motion.windows import (
    ACTIVITIES,
    AXES,
    BLOCKS,
    FEATURES,
    LENGTH,
    SUMMARY,
    Windows,
    features,
    simple,
    standardized,
)


def toy(n: int, offset: int = 0, repeats: int = 2) -> Windows:
    rng = np.random.default_rng(7601 + offset)
    people = np.repeat(np.arange(n) + offset + 1, ACTIVITIES * repeats)
    labels = np.tile(np.repeat(np.arange(ACTIVITIES), repeats), n)
    x = rng.normal(size=(len(people), AXES, LENGTH)) + labels[:, None, None] / 4
    y = x + .1 * rng.normal(size=x.shape)
    return Windows(people, labels, x, y)


def test_pinned_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inner = io.BytesIO()
    with ZipFile(inner, "w", compression=ZIP_DEFLATED) as data:
        for split, rows in (("train", toy(21)), ("test", toy(9, 21))):
            def write(field: str, arr: np.ndarray, split: str = split) -> None:
                with data.open(f"UCI HAR Dataset/{split}/{field}_{split}.txt", "w") as fp:
                    np.savetxt(fp, arr)
            write("subject", rows.person)
            write("y", rows.label + 1)
            for k, axis in enumerate("xyz"):
                write("Inertial Signals/total_acc_" + axis, rows.acceleration[:, k])
                write("Inertial Signals/body_gyro_" + axis, rows.gyro[:, k])
    p = tmp_path / "toy.zip"
    with ZipFile(p, "w") as data:
        data.writestr("UCI HAR Dataset.zip", inner.getvalue())
    with pytest.raises(ValueError, match="Unexpected archive"):
        windows.load(p)
    monkeypatch.setattr(windows, "SHA", hashlib.sha256(p.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="inner"):
        windows.load(p)
    monkeypatch.setattr(windows, "INNER", hashlib.sha256(inner.getvalue()).hexdigest())
    with pytest.raises(ValueError, match="count"):
        windows.load(p)
    with ZipFile(inner) as data:
        result = windows.read_split(data, "train")
    np.testing.assert_array_equal(result.acceleration, toy(21).acceleration)
    np.testing.assert_array_equal(result.label, toy(21).label)


def test_rotation_identity_and_ties() -> None:
    signals = toy(2).gyro
    raw = features(signals)
    assert raw.shape == (len(signals), FEATURES)
    assert simple(signals).shape == (len(signals), 6)
    t = raw[:, SUMMARY:].reshape(-1, AXES, BLOCKS)
    mean = np.zeros_like(raw)
    for k in range(BLOCKS):
        changed = features(np.roll(signals, k * 8, axis=-1))
        np.testing.assert_allclose(changed[:, :SUMMARY], raw[:, :SUMMARY], atol=1e-10)
        np.testing.assert_allclose(changed[:, SUMMARY:].reshape(t.shape), np.roll(t, k, axis=2))
        mean += changed / BLOCKS
    np.testing.assert_allclose(mean[:, SUMMARY:], 0., atol=1e-12)
    np.testing.assert_array_equal(orientation(raw, t), 1.)
    np.testing.assert_array_equal(orientation(raw, np.roll(t, 1, axis=-1)), 0.)
    np.testing.assert_array_equal(orientation(np.zeros_like(raw), t), CHANCE)
    repeat = np.tile(t[:, :, :8], (1, 1, 2))
    raw[:, SUMMARY:] = repeat.reshape(len(raw), -1)
    np.testing.assert_array_equal(orientation(raw, repeat), .5)


def test_energy_and_standardization() -> None:
    t = np.arange(LENGTH)
    signal = np.cos(4 * np.pi * t / LENGTH) + .5 * (-1.) ** t + 10.
    f = features(np.tile(signal, (1, AXES, 1)))
    np.testing.assert_allclose(f[:, :3], 10.)
    np.testing.assert_allclose(np.exp(f[:, 3:6]), np.sqrt(.5) + 1e-8)
    np.testing.assert_allclose(np.exp(f[:, 12:15]), .5 + 1e-8)
    with pytest.raises(ValueError, match="scale"):
        standardized(f, np.array([0]))
    v = features(toy(2).gyro)
    idx = np.arange(10)
    a = standardized(v, idx)
    v[10:] += 10.
    b = standardized(v, idx)
    np.testing.assert_allclose(a[:10], b[:10])
    np.testing.assert_allclose(a[:10].mean(axis=0), 0., atol=1e-12)


def test_pair_reassignment_matches_explicit_average() -> None:
    rows = toy(2)
    y = features(rows.gyro)
    arms = assignments(y, rows.person, rows.label)
    x = standardized(features(rows.acceleration), np.arange(len(y)))
    rotated = np.mean([features(np.roll(rows.gyro, 8 * k, axis=2)) for k in range(16)], axis=0)
    np.testing.assert_allclose(x.T @ rotated, x.T @ arms["B"], atol=1e-11)
    np.testing.assert_allclose(arms["C"][0], arms["B"][:2].mean(axis=0))
    np.testing.assert_allclose(arms["D"][0], arms["B"][:12].mean(axis=0))
    np.testing.assert_array_equal(arms["A"], y)
    rev = assignments(y, rows.person, np.roll(rows.label, 1))
    for k in ("A", "B", "D"):
        np.testing.assert_allclose(arms[k], rev[k])
    assert not np.allclose(arms["C"], rev["C"])
    expected = np.mean([y[list(p)] for p in permutations(range(3))], axis=0)
    np.testing.assert_allclose(group_mean(y[:3], np.zeros(3, dtype=int)), expected)


def test_whitening_recovers_ridge_and_is_rotation_invariant() -> None:
    rng = np.random.default_rng(123)
    rows = toy(2)
    x = rng.normal(size=(len(rows.label), 6))
    x -= x.mean(axis=0)
    y = x @ rng.normal(size=(6, 7))
    p = Prediction.fit(x).predict(y)
    expected = np.linalg.solve(x.T @ x + len(x) * RIDGE * np.eye(6), x.T @ y)
    np.testing.assert_allclose(p.encode(x, 6) @ p.decoder, x @ expected, atol=1e-10)
    with pytest.raises(ValueError, match="rank"):
        p.encode(x, 7)
    with pytest.raises(ValueError, match="centered"):
        Prediction.fit(x + 1)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    w = balance(rows.person, rows.label).mean(axis=0)
    np.testing.assert_array_equal(classify(x, rows.label, w, x), classify(x @ q, rows.label, w, x @ q))


def test_person_and_activity_weighting() -> None:
    rows = toy(3)
    idx = np.r_[0, 0, 1, np.arange(len(rows.label))]
    labels = rows.label[idx]
    people = rows.person[idx]
    values = np.arange(len(idx)) ** 2
    direct = np.array([values[(people == p) & (labels == k)].mean()
                       for p in np.unique(people) for k in range(6)])
    np.testing.assert_allclose(balance(people, labels) @ values, direct)
    with pytest.raises(ValueError, match="Empty"):
        balance(rows.person[2:], rows.label[2:])
    with pytest.raises(ValueError, match="Incomplete"):
        Windows(rows.person[2:], rows.label[2:], rows.acceleration[2:], rows.gyro[2:]).validate(3)


def test_folds_are_separate_and_verdict_respects_consistency() -> None:
    data = toy(21)
    labeled = []
    for j in range(7):
        train, support = roles(data.person, j)
        assert not np.intersect1d(data.person[train], data.person[support]).size
        labeled.extend(support)
    np.testing.assert_array_equal(sorted(labeled), np.arange(len(data.person)))
    with pytest.raises(ValueError, match="leakage"):
        evaluate(data, toy(9))
    with pytest.raises(ValueError, match="split"):
        roles(data.person, 7)
    draws = np.arange(9)[None, :]
    gain = np.full((7, 9), .03)
    assert contrast(gain, draws, .01)["passed"]
    assert not contrast(gain, draws, .04)["passed"]
    gain[:2] = 0
    gain[:, 0] = 0
    assert contrast(gain, draws, .01)["passed"]
    gain[:, 1] = 0
    assert not contrast(gain, draws, .01)["passed"]
    gain[:] = .03
    gain[:3] = 0
    assert not contrast(gain, draws, .01)["passed"]


def test_full_toy_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import log_experiment
    from scripts.motion.render import render

    def periodic(n: int, offset: int = 0) -> Windows:
        data = toy(n, offset)
        phase = np.random.default_rng(123 + offset).uniform(0, 2 * np.pi, size=(len(data.label), AXES, 1))
        wave = 3 * np.cos(2 * np.pi * np.arange(LENGTH) / LENGTH + phase)
        return Windows(data.person, data.label, data.acceleration + wave, data.gyro + wave)

    result = summarize(*evaluate(periodic(21), periodic(9, 21)))
    assert result["scores"]["A6"]["timing"] > .5
    assert result["scores"]["B6"]["timing"] == CHANCE
    assert result["decision"]["h76a"] == "met"
    assert len(result["scores"]) == 18
    assert result["audit"]["regression_and_classifier_checks"] == 28
    for row in result["differences"].values():
        assert row["rescues"] - row["losses"] == pytest.approx(row["accuracy"]["mean"])
    result.update(execution={"git_sha": "a" * 40}, elapsed_seconds=1.5)
    metrics = tmp_path / "phase1_pilot/results/exp076_motion.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps(result))
    (tmp_path / "research").mkdir()
    monkeypatch.setattr(log_experiment, "REPO_ROOT", tmp_path)
    assert log_experiment.main(["--render-motion", "--dry-run"]) == 0
    assert capsys.readouterr().out == render(tmp_path)
    assert not (tmp_path / "research/MOTION_RESULTS.md").exists()
    assert log_experiment.main(["--render-motion"]) == 0
    actual = (tmp_path / "research/MOTION_RESULTS.md").read_text()
    assert actual == render(tmp_path) and "H76A met" in actual
    assert log_experiment.main(["--render-motion", "--render-review"]) == 2
    assert log_experiment.main(["--render-motion", "--render-navigation"]) == 2
    assert log_experiment.main(["--render-motion", "--exp-id", "EXP-076"]) == 2


def test_products_are_invariant_and_capture_magnitude() -> None:
    # Each class has two balanced signs. No linear slope can describe radius here.
    pattern = np.array([[1., 0], [-1., 0], [0., 1.], [0., -1.]])
    classes = np.array([0, 0, 1, 1])
    idx = np.arange(4)
    w = np.ones(4) / 4
    assert np.mean(classify(pattern, classes, w, pattern) == classes) == .5
    z = quadratic(pattern, idx, w)
    np.testing.assert_array_equal(classify(z, classes, w, z), classes)
    with pytest.raises(ValueError, match="Degenerate"):
        normalize(pattern * 0, idx, w)
    rng = np.random.default_rng(7700)
    full = rng.normal(size=(40, 6))
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    first, second = (quadratic(a, np.arange(20), np.ones(20) / 20) for a in (full, full @ q))
    assert first.shape == (40, 27)
    np.testing.assert_allclose(first @ first.T, second @ second.T, atol=1e-10)


def test_target_units_gyro_parts_and_rotation_pooling() -> None:
    rows = toy(12)
    fit = np.arange(100)
    held = np.arange(100, len(rows.label))
    raw = features(rows.acceleration)
    x = standardized(raw, fit)
    y = standardized(features(rows.gyro), fit)
    model = Prediction.fit(x[fit])
    mat, pred = predict_balanced(model, y[fit], x, held, relative=1)
    base = model.predict(y[fit])
    np.testing.assert_allclose(pred, base.encode(x[held], 6) @ base.decoder[:6])
    shifted = np.mean([features(np.roll(rows.acceleration[::97], 8 * k, axis=-1))
                       for k in range(16)], axis=0)
    result = pooled(x, mat, raw, fit, shifted)
    np.testing.assert_allclose(result, x[:, :SUMMARY] @ mat[:SUMMARY])
    shifted[1] += 10
    with pytest.raises(ValueError, match="Pooled"):
        pooled(x, mat, raw, fit, shifted)
    means = balance(rows.person, rows.label)
    scores = total_and_parts(y, y, means)
    np.testing.assert_allclose(scores["summary_gain"] + scores["signed_gain"], 1.)
    np.testing.assert_allclose(total_and_parts(y, np.zeros_like(y), means)["explained"], 0.)


def test_matched_recovery_and_corrupt_reference() -> None:
    from scripts.motion.render import readout

    train, held = toy(21), toy(9, 21)
    ref = summarize(*evaluate(train, held))
    r = summarize_readout(train, held, ref)
    assert r["audit"]["replay_checks"] == 27
    output = readout(dict(r, execution={"git_sha": "b" * 40}, elapsed_seconds=2.5))
    assert any("H77B" in section for section in output)
    assert any("Balanced target blocks" in section for section in output)
    values = {k: v["accuracy"] for k, v in r["scores"].items()}
    gap = values["B"] - values["A"]
    for name, suffix in (("h77a", "_q"), ("h77b", "_pool")):
        x, y = r["tests"][name]
        assert x["mean"] == pytest.approx(values["A" + suffix] - values["A"] - gap / 2)
        assert y["mean"] == pytest.approx(gap / 2 + values["A" + suffix] - values["B" + suffix])
    ref["scores"]["B6"]["accuracy"] -= .1
    with pytest.raises(ValueError, match="Replay mismatch"):
        verify_replay(r["scores"], r["comparisons"], ref, r["audit"]["labeled_windows_by_fit"], len(held.label))
