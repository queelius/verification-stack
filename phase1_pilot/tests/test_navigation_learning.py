"""Small self-supervision invariants and a restartable end-to-end CPU smoke test."""

from __future__ import annotations

import itertools
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import embeddings as emb
from scripts.navigation import learn
from scripts.navigation.archive import Archive, Graph, _bfs
from scripts.navigation.pairing import Counts, lift, log_counts


def test_pair_budget_margins_and_reproducibility() -> None:
    triples = np.array([(s, v, (v + s) % 12) for s in range(4) for v in range(10)])
    edges = triples[:31, 1:]
    draws = {k: learn.sample(triples, edges, 691, k, 8) for k in learn.SOURCES}
    assert all(len(rows) == 24 for rows in draws.values())
    assert np.array_equal(draws["clicks"], learn.sample(triples, edges, 691, "clicks", 8))
    for left, right in (("clicks", "local_shuffle"), ("clicks", "click_shuffle"),
                        ("links", "link_shuffle")):
        assert not np.array_equal(draws[left], draws[right])
        assert np.array_equal(np.sort(draws[left], axis=0), np.sort(draws[right], axis=0))
    with pytest.raises(ValueError):
        learn.sample(triples, edges, 0, "other")
    with pytest.raises(ValueError):
        learn.sample(triples, edges, 0, "links")


def test_logistic_pair_gradients_and_repeated_indices() -> None:
    x = torch.tensor([1, 2, 1])
    y = torch.tensor([[0, 1], [3, 2], [1, 1]])
    u = torch.zeros(4, 3, dtype=torch.double, requires_grad=True)
    v = torch.eye(4, 3, dtype=torch.double, requires_grad=True)
    assert learn.objective(u, v, x, y).item() == pytest.approx(2 * np.log(2))
    assert torch.autograd.gradcheck(lambda a, b: learn.objective(a, b, x, y), (u, v))
    dummy = np.zeros((1, 1))
    assert np.array_equal(learn.normalized(dummy), dummy)


def test_tiny_fit_with_resume(tmp_path: Path) -> None:
    # Two article groups, each with a uniquely predictable context.
    rows = np.array([[0, 2], [1, 3]] * 16)
    cfg = learn.Config(rank=6, batch=8, epochs=12, lr=.03, negatives=2)
    path = tmp_path / "partial.pt"
    fit = learn.train(rows, 5, 11, cfg)
    assert fit.history[-1] < fit.history[0] - .2
    logits = fit.source @ fit.context.T
    assert logits[0, 2] > logits[0, 3] and logits[1, 2] < logits[1, 3]
    assert not fit.source[4].any() and not fit.context[4].any()
    with pytest.raises(InterruptedError):
        learn.train(rows, 5, 11, cfg, path, lambda: True)
    with pytest.raises(ValueError, match="mismatch"):
        learn.train(rows[::-1].copy(), 5, 11, cfg, path)
    resumed = learn.train(rows, 5, 11, cfg, path)
    assert resumed.history == fit.history and np.array_equal(resumed.source, fit.source)
    assert np.array_equal(resumed.context, fit.context)
    with pytest.raises(ValueError):
        learn.train(rows[:2], 5, 11, cfg)


def test_all_fit_cells_restore_and_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    edges = ((1, 2), (3,), (4,), (5,), (6,), (), ())
    d = np.array([_bfs(edges, u) for u in range(7)], dtype=np.uint8)
    g = Graph(tuple(map(str, range(7))), edges, d, 6, 0)
    data = Archive(g, [], {})
    events = [(0, 1, 5), (0, 2, 6)] * 4
    score = Counts(log_counts(g, events), lift(g, events), 1., .5)
    panel = emb.prepare_panel(data, [(0, 5, 6)], score)
    assert panel.references["paired"][0, 3] == 1.
    job = emb.Job(7, np.array(events), np.array([(u, v) for u, row in enumerate(edges) for v in row]),
                  {"far": panel}, tmp_path, learn.Config(batch=4, rank=3, epochs=2))
    event = threading.Event()
    monkeypatch.setattr(emb, "_JOB", job)
    monkeypatch.setattr(emb, "_EVENT", event, raising=False)
    event.set()
    assert emb.fit_one((691, "clicks")) == "stopped"
    event.clear()
    for seed, source in itertools.product(learn.SEEDS, learn.SOURCES):
        expected = f"{seed}_{source}"
        assert emb.fit_one((seed, source)) == expected
        assert emb.fit_one((seed, source)) == expected
    out = emb.aggregate(job)
    assert out["budget"]["parameters"] == 42 and out["budget"]["pairs"] == 4
    assert out["decision"]["verdict"] == "DESCRIPTIVE_ONLY"
    diffs = out["differences"]["cosine"]
    assert not emb.decide(diffs, 210)["h69b"]
    assert len(out["training"]) == 25
    assert out["results"]["far"]["scores_per_readout"] == 4
    with pytest.raises(ValueError):
        emb.summarize(np.array([np.nan]))
