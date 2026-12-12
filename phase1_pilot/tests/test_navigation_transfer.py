"""Detour-only learner. Closed-form limits, toy optimization and route checks."""

from __future__ import annotations

import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import intent, transfer
from scripts.navigation.archive import Archive, Attempt, Graph, _bfs
from scripts.navigation.detours import Detour, detours
from scripts.navigation.evaluate import World
from scripts.navigation.text import TextIndex, make_index
from scripts.navigation.vocabulary import (
    Design,
    check,
    design,
    features,
    fit,
    objective,
)


def toy() -> Archive:
    def name(parity: int) -> str:
        return next(f"root{i}" for i in range(100) if
                    hashlib.sha256(f"root{i}".encode()).digest()[-1] % 2 == parity)
    names = (name(0), name(1), *"abcdefgh")
    edges = ((2, 3, 4), (2, 3, 4), (4,), (4,), (5,), (6, 7, 8, 9), (), (), (), ())
    dist = np.array([_bfs(edges, s) for s in range(10)], dtype=np.uint8)
    attempts = [Attempt((s, a), t, False, "test") for s, a, t in (
        (0, 2, 6), (0, 3, 7), (1, 2, 8), (1, 3, 9))]
    attempts.extend([Attempt((1,), 6, False, "test"), Attempt((), -2, False, None)])
    return Archive(Graph(names, edges, dist, sum(map(len, edges)), 0), attempts, {})


def test_separate_roles_and_deadlines() -> None:
    data = toy()
    sample = transfer.split(data, list(detours(data)))
    assert len(sample.training) == len(sample.held) == 1
    assert sample.stats["missions_excluded"] == 1 and sample.missions == [(1, 8), (1, 9)]
    g = data.graph
    world = World.from_graph(g)
    scores = np.arange(10, dtype=float)
    assert transfer.route(world, 1, 8, 3, scores).finish == 3
    scores[2] = 10
    assert transfer.route(world, 1, 8, 3, scores).finish == 4
    detour = transfer.route(world, 1, 8, 4, scores)
    assert (detour.finish, detour.move) == (4, 2)
    transfer.verify_route(world, 1, 8, 4, scores, scores, detour)
    direct = transfer.route(world, 5, 8, 1, scores)
    assert direct.finish == 1 and direct.move == 8
    tied = transfer.route(world, 1, 8, 4, np.zeros_like(scores))
    assert tied.tied and tied.move == world.candidates[1][0]
    assert transfer.route(world, 8, 9, 3, scores).move == -1
    with pytest.raises(ValueError):
        transfer.verify_route(world, 1, 8, 4, scores, scores, direct)
    invalid = Detour(0, 3, 6, 7, 2, 3, True, False, 1, 1.)
    with pytest.raises(ValueError):
        design([invalid], np.empty(0))


def test_conditional_logit_and_signed_rows() -> None:
    rows = np.array([[1., 1.], [0., 1.], [1., -.2]])
    a = np.array([.3, -.1])
    w = np.array([.25, .25, .5])
    item = Design(rows, np.array([3, 9]), np.array([0, 0, 1]), w, 4)
    loss, grad = objective(a, rows, w)
    h = 1e-6 * np.eye(2)
    approx = [(objective(a + v, rows, w)[0] - objective(a - v, rows, w)[0]) / 2e-6 for v in h]
    assert grad == pytest.approx(approx)
    assert loss > 0.
    with pytest.raises(ValueError):
        check(a, rows, w)
    with pytest.raises(ValueError):
        item.signed(np.array([0, 1]))
    assert item.signed(np.array([-1, 1])).x.tolist() == [[-1., -1.], [0., -1.], [1., -.2]]
    assert item.average(np.array([1., 0., 1.])).tolist() == [.5, 1.]
    pytest.importorskip("scipy")
    fit_w, info = fit(item)
    assert info["residual"] < 1e-7
    assert np.all(rows @ fit_w > 0.)
    assert fit(item.signed(np.array([-1, -1])))[0] == pytest.approx(-fit_w)
    empty = Design(rows * 0, item.starts, item.group, w, 4)
    assert not fit(empty)[0].any()
    assert fit(empty)[1]["penalized_loss"] == pytest.approx(math.log(2))


def test_masked_cosine_band_geometry() -> None:
    pytest.importorskip("scipy")
    names = tuple(f"doc{k}" for k in range(1001))
    rows = ((i, ["universal", *("rare" for _ in range(int(i < 10))),
                 *("medium" for _ in range(int(i < 11))),
                 *("frequent" for _ in range(int(i < 101))), "doc0", "doc1"]) for i in range(len(names)))
    idx = make_index(names, rows, Counter())
    table, stats = features(idx)
    assert stats["band_terms"] == [1, 1, 1, 3]
    assert np.all(table[0, 1] > 0.)
    assert table[0, 1].sum() == pytest.approx(1.)
    for i in (0, 1, 9, 10, 11, 100, 101, 1000):
        for j in (0, 1, 10, 30, 200):
            assert table[i, j].sum() == pytest.approx(idx.score(i, j)[1])
            assert table[i, j].tolist() == pytest.approx(table[j, i])
    stub = TextIndex([{0: 1.}, {}], [{}, {0: 1.}], np.eye(2), {})
    assert not features(stub)[0][0, 1].any()


def test_train_to_rollout_with_no_external_data() -> None:
    pytest.importorskip("scipy")
    data = toy()
    names = data.graph.names
    text = make_index(names, ((i, ["odd" if i % 2 else "even"]) for i in range(10)), Counter())
    ref = intent.experiment(data, text, [set() for _ in range(10)])
    result = transfer.experiment(data, text, ref["results"])
    assert result["audited"] == 12
    assert result["held"]["scores"]["learned"]["match"] == 1.
    assert result["held"]["loss_reductions"]["chance"]["mean"] > 0.
    assert result["navigation"]["all"]["scores"]["learned"]["finish1"] == 1.
    assert result["navigation"]["far"]["n"] == 0
    assert result["decision"]["h73b"] == "insufficient"
    assert result["rollout_checks"] == 2 * (24 + 5)


def test_transfer_criteria_are_conjunctions() -> None:
    good = {"mean": .04, "low": .01}
    held = {"starts": 100, "loss_reductions": {"chance": good}}
    diffs = {k: dict.fromkeys(transfer.ENDPOINTS, good) for k in transfer.BASES}
    x = {"n": 500, "goals": 100, "differences": diffs}
    assert all(transfer.decide(held, held, x)[f"h73{v}"] == "met" for v in "abcd")
    diffs["degree"]["first1"] = {"mean": .09, "low": 0.}
    diffs["plain"]["finish1"] = {"mean": .009, "low": .001}
    assert transfer.decide(held, held, x)["h73d"] == transfer.decide(held, held, x)["h73c"] == "missed"
