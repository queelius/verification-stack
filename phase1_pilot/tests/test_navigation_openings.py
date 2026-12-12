"""Opposing goal construction, assignment vs retrieval, and blind controls."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import openings as op
from scripts.navigation.archive import Archive, Attempt, Graph, _bfs
from scripts.navigation.evaluate import World
from scripts.navigation.text import TextIndex


def test_grouped_count_and_choice_match_explicit_pairs() -> None:
    rng = np.random.default_rng(66)
    for _ in range(30):
        items = list(enumerate(rng.integers(1, 30, size=50).tolist()))
        legal = {tuple(sorted((a, b))) for (a, x), (b, y) in itertools.combinations(items, 2)
                 if not x & y}
        blocks = op.disjoint_blocks(items)
        count, selected = op.choose(blocks, rng)
        exhaustive = {tuple(sorted((a, b))) for left, right in blocks for a in left for b in right}
        assert legal == exhaustive and count == len(legal)
        assert tuple(sorted(selected)) in legal
    assert op.choose([], rng) == (0, None)
    with pytest.raises(ValueError):
        op.disjoint_blocks([(0, 0)])


def test_oracle_assignment_and_distracting_link() -> None:
    p = op.Problem((4, 5, 6), frozenset({0}), frozenset({1}), (1, 1, 3))
    assert p.score([(1, 0), (0, 1), (2, 2)]).tolist() == [1., 0., 0., 0., 0.]
    assert p.score([(1, 0), (0, 1), (0, 0)]).tolist() == [1., 0., 1., 1., 1.]
    assert p.score([(0, 1), (1, 0), (0, 0)]).tolist() == [0., 0., 0., 0., 1.]
    assert p.score([(4, 5), (2, 3), (1, 2)]).tolist() == [.5, 1., .5, 0., 0.]
    assert p.score([(0, 0)] * 3, True).tolist() == [.5, 1., 0., 0., 0.]
    with pytest.raises(ValueError):
        p.score([(0, 0), (1, 1), (np.nan, 0)])
    multi = op.Problem((1, 2, 3), frozenset({0, 2}), frozenset({1}), (1, 1, 1))
    assert multi.score([(1., 0.), (0., 0.), (0., 0.)])[:2].tolist() == [.75, .5]


def toy() -> Archive:
    edges = tuple([(40, 41)] * 40 + [(42,), (43,), (44,), (45,), (46,), (47,), (), ()])
    names = tuple(f"article_{i}" for i in range(len(edges)))
    g = Graph(names, edges, np.array([_bfs(edges, u) for u in range(len(edges))], dtype=np.uint8),
              sum(map(len, edges)), 0)
    records = []
    for goal in (46, 47):
        start = next(i for i in range(40) if g.split(i, goal) == "train")
        records.append(Attempt((start, 40 + goal % 2, 42 + goal % 2, 44 + goal % 2, goal),
                               goal, True, "train"))
    return Archive(g, records, {"finished": 0, "unfinished": 0})


def test_constructed_tasks_reject_previous_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    data = toy()
    g = data.graph
    events, _ = op.training(data)
    with pytest.raises(ValueError, match="Earlier inputs"):
        op.splits(data, events, 0)
    monkeypatch.setattr(op, "EVENTS", op.digest(events))
    monkeypatch.setattr(op, "PREVIOUS", op.digest([]))
    monkeypatch.setattr(op, "queries", lambda data, targets: [])
    # Count the same number of training decisions per target for this fixture.
    fake = [(0, 40, 46), (1, 41, 47)]
    monkeypatch.setattr(op, "EVENTS", op.digest(fake))
    coverage, cases = op.splits(data, fake, 0)
    _, reserved = op.splits(data, fake, 1)
    assert coverage["far"]["disjoint_starts"] == len(cases["far"]) > 0
    assert not set(cases["far"]) & set(reserved["far"])
    assert all(s not in {p.steps[0] for p in data.attempts} for s, a, b in cases["far"])
    w = World.from_graph(g)
    with pytest.raises(ValueError, match="disjoint"):
        op.Problem.build(g, w, (1, 46, 46))
    n = len(g.names)
    text = TextIndex([{}] * n, [{}] * n, np.zeros((n, n)), {})
    counts = op.models(g, fake)
    scores = op.score_tasks(g, w, cases["far"], counts, text, [set()] * n)
    assert np.all(scores["paired"][:, 3] == 1.)
    assert not scores["page"][:, 3].any()
    assert not op.score_tasks(g, w, [], counts, text, [set()] * n)
    monkeypatch.setattr(op, "training", lambda data: (fake, {}))
    result = op.experiment(data, text, [set()] * n)
    assert result["decision"]["verdict"] == "DESCRIPTIVE_ONLY"
    far = result["results"]["far"]
    assert not op.decide({**far, "n": 250}, result["differences"])["h68c"]
