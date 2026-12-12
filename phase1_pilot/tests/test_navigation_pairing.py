"""Train and test on synthetic missions. No files or language models required."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation.archive import BACK, INF, Archive, Attempt, Graph, _bfs, fold_id
from scripts.navigation.evaluate import World, click_score, paired
from scripts.navigation.missions import alternative_goals, panel, training
from scripts.navigation.pairing import (
    Counts,
    decide,
    experiment,
    lift,
    log_counts,
    permute,
)


@pytest.fixture(scope="module")
def synthetic() -> Archive:
    # 64 starts. Two first choices lead to disjoint sets of 60 targets each.
    starts = range(64)
    goals = range(68, 188)
    names = tuple(f"node-{i}" for i in range(goals.stop))
    edges = tuple([(64, 65)] * len(starts) + [(66,), (67,), tuple(goals[::2]), tuple(goals[1::2])]
                  + [()] * len(goals))
    d = np.array([_bfs(edges, u) for u in range(len(edges))], dtype=np.uint8)
    g = Graph(names, edges, d, sum(map(len, edges)), 0)
    attempts = [Attempt((u, 64 + t % 2, 66 + t % 2, t), t, True, g.split(u, t))
                for u in starts for t in goals]
    return Archive(g, attempts, {"finished": 0, "unfinished": 0})


def test_fold_and_stack(synthetic: Archive) -> None:
    g = synthetic.graph
    pick = next(a for a in synthetic.attempts if a.split == "train"
                and g.split(a.steps[1], a.target) != "train")
    s, v, w, t = pick.steps
    a = Attempt((s, v, BACK, v, w, t), t, True, "train")
    bad = Attempt((s, v, t, 67), t, True, "train")
    dev = Attempt((s, v), t, False, "dev")
    data = Archive(g, [a, bad, dev], {"finished": 0, "unfinished": 0})
    rows, flow = training(data)
    assert rows == [(s, v, t)] * 3
    assert flow["back"] == flow["reserved_interior"] == flow["goal_visible"] == 1
    assert flow["stopped_invalid"] == flow["skipped_after_invalid"] == 1
    assert panel(data, 0).flow["other_fold"] == 3
    assert fold_id(g.names[s], g.names[t]) >= 3


def test_shuffle_preserves_only_registered_margins(synthetic: Archive) -> None:
    g = synthetic.graph
    events = [(0, 64, 68), (0, 65, 69), (1, 64, 70), (1, 65, 71)] * 8
    p = permute(events, 101)
    assert p == permute(events, 101) and p != events
    assert Counter((u, t) for u, _, t in p) == Counter((u, t) for u, _, t in events)
    assert [(u, v) for u, v, t in p] == [(u, v) for u, v, t in events]
    score = Counts(log_counts(g, events), lift(g, events), 1., 1.)
    assert score(0, 64, 68) > score(0, 65, 68)
    assert score(0, 64, 68) == pytest.approx(math.log(8.5) + math.log1p(32 * 8 / (17 * 9)))
    loss, hit = click_score(World.from_graph(g), 0, 68, score, Counter({64: 2, 65: 1}))
    assert hit == pytest.approx(2 / 3)
    assert loss == pytest.approx(math.log1p(math.exp(-lift(g, events)[64][68])) +
                                 lift(g, events)[64][68] / 3)


def test_rollout_visible_dead_end_and_lookup(synthetic: Archive) -> None:
    g = synthetic.graph
    w = World.from_graph(g)
    assert w.rollout(0, 68, 3, lambda u, v, t: -v, False).steps == 3
    assert w.rollout(0, 68, 3, lambda u, v, t: v, True).steps is None
    assert w.rollout(66, 68, 1, lambda *_: math.inf, True).steps == 1
    dead = w.rollout(68, 69, 3, lambda *_: 1., True)
    assert dead.steps is None and dead.calls == 1 and dead.scored == 0
    w = World(((1, 2), (0,), (3,), ()), tuple(map(frozenset, [(1, 2), (0,), (3,), ()])))
    assert w.rollout(0, 3, 4, lambda *args: 1., False).steps is None
    route = w.rollout(0, 3, 2, lambda *args: 1., True)
    assert route.steps == 2 and route.first == 2 and route.checks == 2
    with pytest.raises(ValueError, match="Nonfinite"):
        w.rollout(0, 3, 2, lambda *args: math.inf, False)
    assert g.distance[68, 69] == INF


def test_goal_bootstrap_and_decisions() -> None:
    out = paired([0, 0, 1, 2], np.array([1., 1., -1., np.nan]), 6500)
    assert out["n"] == 3 and out["goals"] == 2 and out["mean"] == pytest.approx(1 / 3)
    assert out["low"] == -1 and out["high"] == 1
    controls = {c: {"completed_loss": {"mean": .02}, "finish1": {"mean": .03},
                    "lookup_finish1": {"mean": .015}} for c in ("page", "permuted")}
    assert all(decide(controls).values())
    controls["permuted"]["finish1"]["mean"] = .01
    assert not decide(controls)["h65b"]


def test_synthetic_pipeline(synthetic: Archive) -> None:
    test = panel(synthetic, 0)
    train, _ = training(synthetic)
    targets = Counter(t for _, _, t in train)
    assert not {(s, t) for s, v, t in train}.intersection(test.missions)
    assert alternative_goals(synthetic.graph, list(test.missions)[:10], targets, 0)
    result = experiment(synthetic)
    assert result["decision"]["h65a"] and result["decision"]["h65b"]
    assert result["results"]["paired"]["all"]["finish0"] == 1.
    assert result["results"]["page"]["switch"]["changed"] == 0
    switches = result["results"]["paired"]["switch"]
    assert switches["n"] == switches["both_optimal"] > 0
    assert result["results"]["degree"]["all"]["unfinished_n"] == 0


def test_audit_by_intersecting_links(synthetic: Archive, capsys) -> None:
    from scripts.navigation.verify import arrival, audit, verify

    links = [{1, 2}, {0}, {3}, set()]
    incoming = [{1}, {0}, {0}, {2}]
    order = [bytes([i]) for i in range(4)]
    assert arrival(links, incoming, order, 0, 3, 3, lambda *a: 1.) == (INF, 2, 1)
    assert arrival(links, incoming, order, 0, 3, 1, lambda *a: 1.) == (INF, INF, 1)
    assert arrival(links, incoming, order, 0, 3, 3, lambda s, v, t: v) == (2, 2, 2)
    with pytest.raises(ValueError):
        verify(12., 0.)
    from scripts.navigation.conflicts import diagnose
    audit(synthetic, diagnose(synthetic), experiment(synthetic))
    assert "page ok" in capsys.readouterr().out


def test_probes_on_held_out_synthetic(synthetic: Archive) -> None:
    from scripts.navigation.probes import experiment as probe_experiment
    from scripts.navigation.text import TextIndex
    n = len(synthetic.graph.names)
    empty = TextIndex([{}] * n, [{}] * n, np.zeros((n, n)), {})
    result = probe_experiment(synthetic, empty, [set()] * n)
    a = result["results"]["paired"]["all"]
    assert a["ordinary"] == a["exhaustive"] == a["n"]
    assert result["results"]["degree"]["all"]["ordinary"] < a["n"]
    assert not result["decision"]["h66a"]


def test_witness_requires_a_real_immediate_link(synthetic: Archive) -> None:
    from scripts.navigation.last_link import partial_pairs, witnesses
    g = synthetic.graph
    a = next(a for a in synthetic.attempts if a.split == "train" and
             g.split(a.steps[1], a.target) == "train")
    s, v, w, t = a.steps
    b = Attempt((s, v, w, BACK, w, t), t, True, "train")
    c = Attempt((s, v, t), t, True, "train")  # Missing article link.
    d = Archive(g, [a, b, c], {"finished": 0})
    events, _ = training(d)
    mask = witnesses(d, events)
    assert mask == [False, True, False, False, True, False]
    assert not any(partial_pairs(g, events, [False] * len(events)))
    masked = partial_pairs(g, events, mask)
    assert 0. < masked[w][t] < lift(g, events)[w][t]
    assert masked[v] == {}
    with pytest.raises(ValueError):
        witnesses(d, events[1:])
    with pytest.raises(ValueError):
        witnesses(d, events * 2)


def test_held_out_journeys_and_route_identities(synthetic: Archive) -> None:
    from scripts.navigation.last_link import experiment as last_link
    from scripts.navigation.last_link import queries
    g = synthetic.graph
    names = g.names + ("new", "new2", "new3")
    edges = g.edges + ((64, 65), (len(g.names),), (len(g.names) + 1,))
    d = np.array([_bfs(edges, u) for u in range(len(edges))], dtype=np.uint8)
    extended = Graph(names, edges, d, sum(map(len, edges)), 0)
    data = Archive(extended, synthetic.attempts, synthetic.malformed)
    cases = queries(data, Counter(t for _, _, t in training(data)[0]))
    assert len(set(cases)) == 360 and all(s >= len(g.names) for s, _ in cases)
    with pytest.raises(ValueError, match="Insufficient"):
        last_link(data)
    out = last_link(data, minimum=3)
    assert out["verified_identities"]
    assert out["results"]["far"]["n"] == 240
    assert out["results"]["all"]["models"]["full"]["optimal"] == 360
    assert out["results"]["all"]["models"]["page"]["optimal"] < 360
    assert out["results"]["all"]["models"]["witness"]["changed"] == 0
    assert out["results"]["three"]["models"]["remote"]["changed"] > 0
    assert out["results"]["far"]["models"]["full"]["changed"] == 0
    assert not out["decision"]["h67c"]
