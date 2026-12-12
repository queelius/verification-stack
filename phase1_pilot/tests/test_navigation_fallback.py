"""Reproduce tie expectations by enumeration and verify the assignment-invariant prior."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import fallback as fb
from scripts.navigation.embeddings import PanelData
from scripts.navigation.openings import Problem


def test_common_priority_expectation_all_subsets() -> None:
    p = Problem((0, 1, 2, 3), frozenset({0, 2}), frozenset({1}), (1, 2, 3, 4))
    subsets = [set(s) for i in range(1, 5) for s in itertools.combinations(range(4), i)]
    for x, y in itertools.product(subsets, repeat=2):
        choices = []
        for order in itertools.permutations(range(4)):
            a, b = [next(i for i in order if i in tied) for tied in (x, y)]
            choices.append((a in p.left, b in p.right, a in p.left and b in p.right, a != b))
        assert fb.random_priority(p, x, y) == pytest.approx(np.mean(choices, axis=0))
    with pytest.raises(ValueError):
        fb.random_priority(p, set(), {1})


def test_uniform_missing_and_unique_winners() -> None:
    p = Problem((0, 1, 2), frozenset({0}), frozenset({1}), (10, 3, 1))
    z = np.array([[0., 1.], [0., 3.], [0., 2.]])
    raw, uniform, adjusted, stats = fb.examine(p, z, 0., (True, False))
    assert raw[3] == 1 and uniform[3] == pytest.approx(1/3)
    assert stats[:4] == pytest.approx([.5, .5, 1/3, 0.])
    assert np.array_equal(raw, adjusted)
    with pytest.raises(ValueError, match="Missing goal"):
        fb.examine(p, z, 0., (True, True))
    z[0, 0] = 3.
    raw, uniform, _, stats = fb.examine(p, z, 0., (False, False))
    assert np.array_equal(raw, uniform) and stats[0] == 0.


def test_action_bias_preserves_assignment_and_can_help_or_hurt() -> None:
    z = np.array([[1., 0.], [0., 1.], [1.1, 1.1]])
    p = Problem((0, 1, 2), frozenset({0}), frozenset({1}), (10, 10, 1))
    raw, _, preferred, _ = fb.examine(p, z, 1., (False, False))
    assert raw[0] == preferred[0] == 1. and raw[3] == 0. and preferred[3] == 1.
    bad = Problem((0, 1, 2), p.left, p.right, (1, 1, 10))
    z[2] = .9
    raw, _, preferred, _ = fb.examine(bad, z, 1., (False, False))
    assert raw[0] == preferred[0] == 1. and raw[3] == 1. and preferred[3] == 0.


def test_tuning_sees_only_even_starts() -> None:
    p = Problem((0, 1, 2), frozenset({0}), frozenset({1}), (10, 10, 1))
    z = np.array([[1., 0.], [0., 1.], [1.1, 1.1]])
    ix = np.array([0, 1, 2])
    panel = PanelData([(2, 0, 1)], [p], ix, ix, ix, np.array([0, 3]), {})
    cases = {"even": panel, "fresh": panel}
    a = fb.policies(cases, {"even": z, "fresh": z}, np.zeros(3))
    b = fb.policies(cases, {"even": z, "fresh": z[::-1]}, np.zeros(3))
    assert fb.report(a)["selected"] == fb.report(b)["selected"] > 0.
    assert fb.report(a)["adjusted"]["both"] == 1. and fb.report(b)["adjusted"]["both"] == 0.
    assert fb.report(a)["diagnostics"]["max_drift"] <= 1e-10
    thresholds = {name: {"single": {"mean": .04}} for name in (
        "raw_original", "links_adjustment", "links_vs_degree", "overlap_adjustment", "overlap_vs_degree")}
    assert all(fb.decisions({**thresholds, "reduction": .02, "missing_part": .016}).values())


def test_replay_rejects_inexact_reconstruction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fb, "SEEDS", (1,))
    p = Problem((0, 1, 2), frozenset({0}), frozenset({1}), (10, 3, 1))
    ix = np.arange(3)
    ref = {"degree": np.array([[.5, 1., .5, 0., 0.]])}
    panel = PanelData([(2, 0, 1)], [p], ix, np.zeros(3, int), np.ones(3, int), np.array([0, 3]), ref)
    panels = {"even": panel, "fresh": panel}
    source = np.array([[0., 0.], [0., 1.], [1., 0.]])
    job = fb.Job(3, ix, ix, panels, tmp_path, fb.Config())
    data = fb.learned(panels, fb.Fit(source, source, []))
    scores = fb.report(data)["original"]
    earlier = {}
    for name in fb.SOURCES:
        info = {"sha256": name, "loss": [1., .75]}
        np.savez(tmp_path / f"1_{name}.npz", info=json.dumps(info), **data)
        earlier["1_" + name] = {**info, "scores": {"fresh_cosine": scores}}
    reference = {"training": earlier}
    replay = fb.audit(job, data, reference)
    assert replay["replay"] == {"models": len(fb.SOURCES), "max_loss_error": 0., "max_metric_error": 0.}
    assert replay["differences"]["reduction"] == 0.
    assert replay["results"]["clicks"]["diagnostics"]["missing_goal"] == .5
    assert not any(replay["decision"][key] for key in ("h71a", "h71b", "h71c", "h71d"))
    first = earlier["1_" + fb.SOURCES[0]]
    for field, bad, message in (
        ("loss", [.1, .75], "Replay changed"),
        ("scores", {"fresh_cosine": {**scores, "match": -1.}}, "Replay changed"),
        ("sha256", "other", "Changed observation pairs"),
    ):
        with monkeypatch.context() as temporary, pytest.raises(ValueError, match=message):
            temporary.setitem(first, field, bad)
            fb.audit(job, data, reference)
    with pytest.raises(ValueError, match="Nonfinite"):
        fb.measure(np.array([[np.nan]]))
