"""Budgeted lookups, text parsing, scoring and preservation of natural failures."""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation.archive import PREFIX, Graph
from scripts.navigation.evaluate import World
from scripts.navigation.probes import RANKS, Evidence, decide, report, simulate
from scripts.navigation.text import (
    TextIndex,
    body_terms,
    categories,
    jaccard,
    make_index,
    strip_preamble,
    terms,
)


def test_last_two_turns_and_uniform_expectation() -> None:
    # Degree-independent guide takes first available. It misses twice. At turn one
    # 1 of 2 alternatives can finish. At turn two 1 of 3 can. Rescue = 2/3.
    edges = ((1, 7), (2, 3, 4), (5, 4, 6, 7), (8,), (), (), (8,), (), ())
    world = World(edges, tuple(map(frozenset, edges)))
    calls = []

    def nominate(s: int, t: int, vs: list[int]) -> dict[str, int]:
        calls.append((s, vs))
        return {key: vs[0] if key != "title" else vs[-1] for key in RANKS}

    p = simulate(world, 0, 8, 4, lambda s, v, t: -v, nominate)
    assert calls == [(1, [3, 4]), (2, [5, 6, 7])]
    assert p.ordinary == 0 and p.exhaustive == 1
    assert p.scores["uniform"] == pytest.approx((2/3, 1.5, 3.5))
    assert p.scores["title"] == (0, 2, 5)
    assert p.scores["paired"] == (1, 1, 2)
    assert report([p], np.array([True]))["rules"]["paired"]["share"] == 1.
    assert report([p], np.array([False])) == {"n": 0}
    with pytest.raises(ValueError, match="Illegal"):
        simulate(world, 0, 8, 4, lambda s, v, t: -v, lambda s, t, vs: {key: 2 for key in RANKS})
    done = simulate(world, 0, 8, 4, lambda s, v, t: int(v in (1, 3)), nominate)
    assert done.ordinary == done.exhaustive == 1.
    assert all(row[0] == 1 for row in done.scores.values())
    assert report([done], np.array([True]))["rules"]["degree"]["share"] is None
    dead = simulate(world, 7, 8, 4, lambda s, v, t: 1., nominate)
    assert dead.ordinary == dead.exhaustive == 0.


def test_subjects_and_archive_boundaries(tmp_path: Path) -> None:
    names = ("A", "B")
    g = Graph(names, ((), ()), np.eye(2), 0, 0)
    path = tmp_path / "test.tar.gz"
    article = "#copyright\n\nA\n\n2007 Schools Wikipedia Selection. Related subjects: topic\n\nthe café"
    assert strip_preamble(article) == ("the café", True)
    assert strip_preamble("#copyright\n\nTitle\n\nbody") == ("body", False)
    assert terms("H_2 Testing, an Æon!") == ["testing", "an", "æon"]
    with tarfile.open(path, "w:gz") as tf:
        for name, contents in [("plaintext_articles/A.txt", article),
                               ("plaintext_articles/B.txt", "another body"),
                               (PREFIX + "categories.tsv", "A\ts.w\nA\ts.z\nB\ts.z\n")]:
            raw = contents.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    counts = Counter()
    text = list(body_terms(g, path, counts, sha))
    assert text == [(0, ["the", "café"]), (1, ["another", "body"])]
    assert counts["nonempty"] == 2 and counts["headers_removed"] == 1
    assert jaccard(*categories(g, path, sha)) == .5
    assert jaccard(set(), set()) == 0.
    with pytest.raises(ValueError, match="hash"):
        list(body_terms(g, path, counts))
    with pytest.raises(ValueError, match="hash"):
        categories(g, path)


def test_masked_title_recomputes_norms_and_excludes_both_titles() -> None:
    pytest.importorskip("scipy.sparse")
    names = ("Blue_Wren", "White%20Swan", "Empty", "Other")
    words = ["white blue river river", "white river wren", "", "swan wren"]
    idx = make_index(names, ((i, terms(doc)) for i, doc in enumerate(words)), Counter())
    raw, masked, title = idx.score(0, 1)
    assert 0. < raw < 1. and masked == pytest.approx(1.) and title > 0.
    assert idx.score(2, 1) == (0., 0., 0.)
    assert idx.score(3, 0)[1] == 0.
    assert idx.score(1, 0)[1] == pytest.approx(masked)
    e = Evidence([10, 1, 5, 3], {}, [set()] * 4, idx)
    assert e.nominate(3, 1, [2, 0])["text"] == 0
    assert e.nominate(3, 1, [2, 0])["categories"] == 0


def test_ties_and_registration() -> None:
    text = TextIndex([{}, {}, {}], [{}, {}, {}], np.zeros((3, 3)), {})
    e = Evidence([1, 1, 2], {}, [set()] * 3, text)
    assert all(v == 1 for v in e.nominate(1, 2, [1, 0]).values())
    text.dots[1, 2] = np.nan
    with pytest.raises(ValueError):
        e.nominate(1, 2, [1, 0])
    deltas = {key: {"mean": .1} for key in (
        "unaided_paired_minus_degree", "exhaustive_degree_minus_paired",
        "paired_minus_shuffled", "masked_minus_degree", "text_minus_degree",
        "masked_minus_half", "combined_minus_paired", "combined_minus_degree")}
    assert all(decide(deltas).values())
    deltas["masked_minus_half"]["mean"] = -.02
    assert not decide(deltas)["h66c"]
