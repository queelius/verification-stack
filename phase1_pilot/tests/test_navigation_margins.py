"""Small exact controls for EXP-070. Full enumeration here uses only toy data."""

from __future__ import annotations

import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import circulation as cf
from scripts.navigation import embeddings as emb
from scripts.navigation import margins as ma
from scripts.navigation.archive import Archive, Graph, _bfs
from scripts.navigation.learn import Config, train
from scripts.navigation.pairing import Counts, lift, log_counts


def all_margins(edges: np.ndarray) -> set[tuple]:
    pairs = set(map(tuple, edges))
    return {(tuple(sorted(x for x, _ in chosen)), tuple(sorted(y for _, y in chosen)))
            for i in range(len(pairs) + 1) for chosen in itertools.combinations(pairs, i)}


def test_maximum_and_partial_overlap() -> None:
    pytest.importorskip("ortools.graph.python.min_cost_flow")
    rng = np.random.default_rng(78)
    for _ in range(32):
        a, b = rng.integers(0, 4, size=(2, 7, 2))
        shared = all_margins(a) & all_margins(b)
        answer = cf.select(a, b, 4)
        assert answer.summary["m"] == max(len(x) for x, _ in shared)
        assert set(map(tuple, answer.clicks)) <= set(map(tuple, a))
        assert set(map(tuple, answer.links)) <= set(map(tuple, b))
    crossed = np.array([(0, 1), (1, 0)])
    same = np.array([(0, 0), (1, 1)])
    match = cf.select(crossed, same, 2)
    assert match.summary["overlap"] == 0 and match.summary["m"] == 2
    assert cf.select(crossed[:1], crossed[1:], 2).summary["m"] == 0
    with pytest.raises(ValueError, match="Invalid input"):
        cf.select(crossed, same + 2, 2)


def test_residual_certificate_rejects_invalid_or_suboptimal_flow() -> None:
    u = np.array([0, 1, 2, 3])
    v = np.array([1, 2, 3, 0])
    assert cf.certify(4, u, v, np.ones(4)) == 0
    with pytest.raises(ValueError, match="improving"):
        cf.certify(4, u, v, np.zeros(4))
    with pytest.raises(ValueError, match="Conservation"):
        cf.certify(4, u, v, np.array([1, 0, 0, 0]))
    with pytest.raises(ValueError, match="binary"):
        cf.certify(4, u, v, np.full(4, .5))


def test_shared_margins_final_batch_and_thresholds() -> None:
    clicks = np.array([(0, 0), (1, 1), (2, 2)])
    links = np.array([(0, 1), (1, 2), (2, 0)])
    m = cf.Selection(clicks, links, {"m": 3})
    data = ma.corpora(clicks, links, m, 701)
    assert set(data) == set(ma.SOURCES)
    for x in data.values():
        assert Counter(x[:, 0]) == Counter([0, 1, 2])
        assert Counter(x[:, 1]) == Counter([0, 1, 2])
    conf = Config(batch=2, epochs=1, rank=4, keep_final=True)
    out = train(clicks, 3, 701, conf)
    assert len(out.history) == 1 and out.history[0] > 0
    assert out.source[2].any()
    good = {k: {name: {"mean": .05, "positive_seeds": 4} for name in ("match", "single")}
            for k in ("raw", "matched", "clicks_vs_shuffle", "links_vs_shuffle", "half_minus_matched")}
    assert ma.decisions(good, 150, 10_000)["verdict"] == "DESCRIPTIVE_ONLY"
    assert all(ma.decisions(good, 200, 5000).values())
    good["clicks_vs_shuffle"]["match"]["positive_seeds"] = 3
    assert not ma.decisions(good, 200, 5000)["h70c"]


def test_candidate_exclusions_and_matched_aggregate(tmp_path, monkeypatch) -> None:
    edges = ((1, 2), (3,), (4,), (5,), (6,), (), ())
    g = Graph(tuple(map(str, range(7))), edges, np.asarray([_bfs(edges, u) for u in range(7)]), 6, 0)
    data = Archive(g, [], {})
    events = [(0, 1, 5), (0, 2, 6)]
    extra = ma.exclusions(data, {"three": [(2, 4, 5)]}, events)
    assert extra[2, 4] and extra[2, 5] and extra[0, 5] and extra[0, 6] and extra.sum() == 4
    model = Counts(log_counts(g, events), lift(g, events), 1., .5)
    panel = emb.prepare_panel(data, [(0, 5, 6)], model)
    pairs = np.array([(1, 3), (2, 4), (5, 3), (6, 4)])
    assert ma.overlap(panel, pairs, 7)[0, 3] == 1.
    for key in ("matched_links", "matched_clicks"):
        panel.references[key] = ma.overlap(panel, pairs, 7)
    datasets = {f"{i}_{k}": pairs for i, k in itertools.product(ma.SEEDS, ma.SOURCES)}
    job = emb.Job(7, np.asarray(events), pairs, {"fresh": panel}, tmp_path,
                  Config(batch=3, epochs=1, rank=3, keep_final=True), datasets)
    import threading
    monkeypatch.setattr(emb, "_JOB", job)
    monkeypatch.setattr(emb, "_EVENT", threading.Event(), raising=False)
    for seed, source in itertools.product(ma.SEEDS, ma.SOURCES):
        emb.fit_one((seed, source))
    result = ma.summary(job, cf.Selection(pairs, pairs, {}))
    assert result["results"]["fresh"]["supported"]["n"] == 0
    assert result["budget"]["optimizer_steps"] == 2
    assert result["differences"]["cosine"]["matched"]["match"]["mean"] == 0
