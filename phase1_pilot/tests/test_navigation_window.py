"""The guide and its two one-query variants must use identical opportunities."""

from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import window
from scripts.navigation.archive import Archive, Attempt, Graph, _bfs
from scripts.navigation.evaluate import World
from scripts.navigation.transfer import outcomes, panel

GUIDE = np.array([0, 0, 8, 4, 6, 1, 1, 0])
RIVAL = np.array([0, 0, 4, 8, 6, 1, 1, 0])


def toy(*, successful: bool = False, wait: bool = False) -> Archive:
    names = tuple(f"node{i}" for i in range(8))
    odd = next(f"s{i}" for i in range(100) if hashlib.sha256(f"s{i}".encode()).digest()[-1] % 2)
    edges = ((1,), (2, 3, 4), (5,), (6, 7), (5,), (6,) if successful else (), (), ())
    if wait:
        edges = ((1,), (2, 3), (4, 5), (6, 7), (), (6,), (), ())
    distances = np.array([_bfs(edges, i) for i in range(8)], dtype=np.uint8)
    graph = Graph((odd, *names[1:]), edges, distances, sum(map(len, edges)), 0)
    return Archive(graph, [Attempt((0,), 7, False, "test")], {})


def test_disagree_on_first_and_second_slots() -> None:
    example = toy()
    w = World.from_graph(example.graph)
    a = window.mission(w, example, 0, 6, GUIDE, RIVAL, True)
    assert a["pp"] == a["fp"] == 0 and a["pf"] == a["ff"] == 1
    assert a["p_early_slot"] == a["p_checked"] == 1
    assert a["p_suggested"] == 1 and a["p_second"] == a["p_same"] == 0
    assert a["f_suggested_rescue"] == 0
    same = window.mission(w, example, 0, 6, GUIDE, GUIDE, True)
    assert same["p_checked"] == 0 and same["p_exhaustive"] == 1
    g = GUIDE.copy()
    g[3] = 7
    b = window.mission(w, example, 0, 6, g, RIVAL, True)
    assert b["p_second"] == b["p_same"] == b["p_suggested_rescue"] == 1
    late = toy(wait=True)
    r = GUIDE.copy()
    r[5] = 9
    z = window.mission(World.from_graph(late.graph), late, 0, 6, GUIDE, r, True)
    assert z["p_checked"] == 1 and z["p_early_slot"] == 0
    assert z["p_second_rescue"] == z["p_suggested_rescue"] == 1


def test_positive_query_is_not_always_a_rescue() -> None:
    example = toy(successful=True)
    z = window.mission(World.from_graph(example.graph), example, 0, 6, GUIDE, RIVAL, True)
    assert z["p_checked"] == z["p_suggested_hit"] == z["pp"] == 1
    assert z["p_suggested_rescue"] == 0 and z["pp_shortest"] == 0
    bad = window.Trip(2, None, False, window.Probe(2, False, True, True))
    with pytest.raises(ValueError):
        bad.signals()


def test_interactions_and_order() -> None:
    pp, fp, pf, ff = np.array(list(itertools.product([0, 1], repeat=4))).T
    z = window.losses(pp, fp, pf, ff)
    assert np.array_equal(z["early"] + z["late"], pp - ff)
    assert np.array_equal(z["early_plain"] - z["early_fitted"], z["interaction"])
    assert np.array_equal(z["late_plain"] - z["late_fitted"], z["interaction"])
    assert np.array_equal(z["early_plain"] + z["late_fitted"], z["total"])


def test_eligibility_and_reference_reproduction() -> None:
    data = toy()
    tasks, stats = window.new_targets(data, per_goal=1)
    assert (0, 6) in tasks and all(t != 7 for s, t in tasks)
    assert stats["seen"] == 1 and stats["skipped"] + stats["seen"] + len(tasks) == 8
    assert not window.new_targets(data)[0]
    table = np.zeros((8, 8, 4))
    table[:, 7, 0] = GUIDE
    table[:, 7, 1] = RIVAL
    weights = {"plain": np.array([1., 0., 0., 0.]), "learned": np.array([0., 1., 0., 0.])}
    q = [(0, 7)]
    raw, _ = outcomes(data.graph, table, q, weights)
    raw.update(dict.fromkeys(("degree", "scalar", "blind", "shuffle_one"), raw["plain"]))
    expected = panel(q, raw, np.array([0]))
    result = window.run(data, table, {"weights": weights, "navigation": {"all": expected}})
    assert result["replay"]["totals"]["pp"] == 0 and result["new"]["n"] == 0
    assert result["decision"]["h74a"] == "insufficient"
    expected["scores"]["plain"]["optimal"] = -1.
    with pytest.raises(ValueError, match="Failed replication"):
        window.replicate(result["replay"], expected)


def test_registered_decision_thresholds() -> None:
    positive = {"mean": .015, "low": .01}
    differences = dict.fromkeys(("total", "late", "p_vs_second", "f_vs_second", "f_vs_plain"), positive)
    q = {"n": 600, "goals": 100, "totals": {"p_checked": 110, "f_checked": 100}, "differences": differences}
    assert all(window.decide(q, q)[f"h74{k}"] == "met" for k in "abcd")
    differences.update({"late": {"mean": .008, "low": .005}, "f_vs_plain": {"mean": .04, "low": -.001}})
    q["totals"]["p_checked"] = 50
    r = window.decide(q, q)
    assert r["h74a"] == r["h74b"] == r["h74d"] == "missed"
    assert r["h74c"] == "insufficient"
