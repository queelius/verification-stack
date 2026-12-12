"""Independent checks of symmetric pairing and the weighting of repeated attempts."""

from __future__ import annotations

import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import detours, intent
from scripts.navigation.archive import Archive, Attempt, Graph
from scripts.navigation.text import TextIndex


def votes(a: int, b: int) -> tuple[float, float, float, float, float]:
    return float(a * b), float(a * b), float(a + b), float(-a * b), 0.


def test_attempt_pairs_against_brute_force() -> None:
    trials = [(0, 4, False)] * 9 + [(0, 3, True), (1, 3, False), (1, 4, True), (2, 5, False)]
    dist = np.full((6, 6), 4)
    dist[5, 2] = 3
    actual = intent.compare(Counter(trials), 4, dist, votes)
    counts = Counter(t for t, a, f in trials)
    total = Counter()
    sums, mass, gain = Counter(), Counter(), Counter()
    for (t, a, f), (u, b, g) in itertools.combinations(trials, 2):
        if t == u:
            continue
        w = 1 / (counts[t] * counts[u])
        margin = a * t + b * u - a * u - b * t
        score = 1. if margin > 0 else .5 if margin == 0 else 0.
        detour = a != b and dist[a, t] == dist[a, u] == dist[b, u] == dist[b, t] == 4
        groups = {"all": True, "distinct": a != b, "finished": f and g, "unfinished": not f and not g,
                  "detour": detour, "finished_detour": detour and f and g,
                  "unfinished_detour": detour and not f and not g}
        for k, ok in groups.items():
            if ok:
                total[k] += 1
                mass[k] += w
                sums[k] += score * w
                gain[k] += .5 * w * (int(dist[a, t] == 3) + int(dist[b, u] == 3) -
                                     int(dist[a, u] == 3) - int(dist[b, t] == 3))
    for k, row in actual.items():
        assert row.count == total[k]
        assert row.mass == pytest.approx(mass[k])
        x = dict(zip(intent.FIELDS, row.sums, strict=True))
        assert x["masked"] == pytest.approx(sums[k])
        assert x["masked"] + x["links"] == pytest.approx(mass[k])
        assert x["title_tie"] == pytest.approx(mass[k])
        assert x["gain"] == pytest.approx(gain[k])
    assert actual["all"].mass == pytest.approx(3.)
    assert actual["detour"].count and actual["detour"].count < actual["distinct"].count
    assert all(not z.count for z in intent.compare(Counter(trials[:1]), 4, dist, votes).values())
    dist[4, 2] = 2
    with pytest.raises(ValueError, match="Invalid first action"):
        intent.compare(Counter(trials), 4, dist, votes)


def test_equal_start_weights_and_detour_assignment() -> None:
    matrix = np.full((8, 8), 5)
    edges = ((2, 3), (2, 3), (), (), (), (), (), ())
    g = Graph(tuple("ABCDEFGH"), edges, matrix, 4, 0)
    people = ([Attempt((0, 2), 4, False, "test"), Attempt((0, 3), 5, False, "test")] * 3
              + [Attempt((1, 2), 5, False, "test"), Attempt((1, 3), 4, False, "test"),
                 Attempt((0,), 4, False, "train")])
    archive = Archive(g, people, {})
    x = intent.evaluate(archive, votes)
    assert x["flow"]["no_click"] == 1
    panel = x["results"]["far"]["detour"]
    assert panel["starts"] == 2 and panel["pairs"] == 10
    assert panel["scores"]["masked"]["mean"] == .5
    assert panel["scores"]["gain"]["mean"] == 0.
    assert x["results"]["far"]["finished"]["starts"] == 0
    assert x["results"]["five_plus"]["unfinished_detour"] == panel
    assert x["decision"]["h72a"] == "insufficient"
    text = TextIndex([{}] * 8, [{}] * 8, np.eye(8), {})
    check = intent.experiment(archive, text, [set()] * 8)
    assert check["evaluations"] == 4
    assert check["results"]["all"]["all"]["scores"]["masked_tie"]["mean"] == 1.
    rows = list(detours.detours(archive))
    assert len(rows) == 2 and sum(r.n for r in rows if r.unfinished) == 10
    assert detours.audit(rows, text, check["results"]) == 12
    assert detours.cosine({0: .6, 1: .8}, {1: .5}, {0}) == pytest.approx(1.)
    changed = check["results"]["all"]["detour"]
    changed["scores"]["masked"]["mean"] = 0.
    with pytest.raises(ValueError, match="Failed replication"):
        detours.audit(rows, text, check["results"])


def test_orientation_information_and_rule_thresholds() -> None:
    assert intent.information(.5) == 0.
    assert intent.information(1.) == intent.information(0.) == 1.
    assert intent.information(.2) == pytest.approx(intent.information(.8))
    with pytest.raises(ValueError):
        intent.information(1.2)
    with pytest.raises(ValueError):
        intent.scored(np.array([0.]), np.array([np.nan]))
    a = np.array([1., 2., 3.])
    b = np.array([2., 2. + 1.e-13, 1.])
    assert intent.scored(a, b)[0].tolist() == [0., .5, 1.]
    assert intent.scored(b, a)[0].tolist() == [1., .5, 0.]
    panel = {"starts": 100, "scores": {"masked": {"mean": .55, "low": .51},
                                       "masked_vs_links": {"mean": .02, "low": 0.}}}
    z = intent.decide({"far": {"all": panel, "detour": panel, "distinct": panel},
                       "all": {"unfinished_detour": panel}})
    assert z["h72a"] == z["h72b"] == z["h72c"] == "met"
    assert z["h72d"] == "missed"
    pairs = list(intent.blocks(np.array([1, 1, 2, 3]), 4))
    assert sum(len(l) for l, r in pairs) == 5
