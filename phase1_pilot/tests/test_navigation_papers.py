"""Synthetic citation panels only. Never download data from tests."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation import papers
from scripts.navigation.archive import INF
from scripts.navigation.common import record


def example(tmp_path: Path, content: str | None = None, more: str = "") -> tuple[Path, papers.Corpus]:
    file = tmp_path / "small.zip"
    if content is None:
        content = "".join(f"p{i}\t{int(i in (27, 31))}\t{int(i == 28)}\t0\tunused\n" for i in range(32))
    links = "".join(f"p{t}\tp{s}\n" for s in range(27) for t in (27, 28))
    links += "p29\tp27\np30\tp28\np31\tp29\np29\tp27\np31\tp31\np44\tp31\n"
    with zipfile.ZipFile(file, "w") as z:
        z.writestr("small/demo.content", content)
        z.writestr("small/demo.cites", links + more)
    return file, papers.Corpus("demo", "small", 32, 3, hashlib.sha256(file.read_bytes()).hexdigest())


def test_arrow_direction_and_choice_sampling(tmp_path: Path) -> None:
    file, spec = example(tmp_path)
    archive, vectors, counts = papers.read(file, spec)
    assert vectors.shape == (32, 3)
    assert counts == {"missing": 1, "self_links": 1, "duplicates": 1, "kept": 57}
    g = archive.graph
    assert g.distance[1, 31] == 3 and g.distance[31, 1] == INF
    tasks, flow = papers.samples(g)
    assert flow["full"] == 1 and flow["branching"] == 27
    assert len(tasks["primary"]) == 24 and tasks["inclusive"] == tasks["primary"]
    assert tasks == papers.samples(g)[0]
    sparse, other = papers.samples(g, 28)
    assert other["sparse"] == 1 and not sparse["primary"] and len(sparse["inclusive"]) == 27
    with pytest.raises(ValueError, match="Unexpected"):
        papers.read(file, replace(spec, sha="changed"))
    with pytest.raises(ValueError, match="Missing papers"):
        papers.read(file, replace(spec, n=33))
    with pytest.raises(ValueError, match="oversized member"):
        papers.read(file, replace(spec, name="unexpected"))


def test_bad_citation_inputs(tmp_path: Path) -> None:
    for content, reason in (("A\t0\t2\t0\tA", "Nonbinary"), ("A\t1\tA", "Invalid citation"),
                            ("A\t0\t1\t1\tkey\n" * 2, "Invalid paper")):
        file, spec = example(tmp_path, content)
        with pytest.raises(ValueError, match=reason):
            papers.read(file, spec)
    file, spec = example(tmp_path, more="p11\t\tfoo")
    with pytest.raises(ValueError, match="Invalid citation"):
        papers.read(file, spec)


def test_frozen_transfer_and_tie_sensitivity(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    file, spec = example(tmp_path)
    data, vectors, _ = papers.read(file, spec)
    table, stats = papers.index_words(vectors)
    assert stats["empty"] == 29 and stats["band_terms"] == [2, 0, 0, 0]
    assert table[27, 31].tolist() == [1., 0., 0., 0.]
    result = papers.study(spec, file, {"plain": [1.] * 4, "learned": [-1.] * 4})
    primary = result["primary"]
    assert primary["totals"]["pp"] == 24 and primary["totals"]["ff"] == 0
    assert primary["guides"]["no_overlap"] == 0
    assert primary["guides"]["scores"]["degree"]["top_tie"] == 1.
    assert len(primary["alternate"]) == 4
    assert all(row["scores"]["plain"]["finish1"] == 1. for row in primary["alternate"])
    assert {r["scores"]["blind"]["finish1"] for r in primary["alternate"]} == {0., 1.}
    assert result["decision"]["h75c"] == "insufficient"
    guide = papers.guides(data.graph, [(0, 31)], table * 0., {"plain": np.ones(4), "learned": -np.ones(4)})
    assert guide["no_overlap"] == 1


def test_gates_and_registered_external_inputs(tmp_path: Path) -> None:
    clear = {"mean": .02, "low": .005}
    d = dict.fromkeys(("total", "late", "p_vs_second", "f_vs_second"), clear)
    z = {"n": 2400, "goals": 100, "guides": {"differences": {"degree": clear, "blind": clear}},
         "differences": d, "totals": {"p_checked": 102, "f_checked": 110}}
    assert set(papers.decide(z).values()) == {"met"}
    d["late"] = {"mean": .014, "low": .004}
    z["totals"]["f_checked"] = 99
    assert papers.decide(z)["h75b"] == "missed"
    assert papers.decide(z)["h75c"] == "insufficient"
    path = tmp_path / "fake-results.json"
    with pytest.raises(ValueError, match="registered inputs"):
        record("toy", "a", "b", time.monotonic(), {}, path, default_archive=False)
    specimen = {"local": "toy"}
    record("toy", "a", "b", time.monotonic(), {"decision": {}}, path,
           default_archive=False, extra_inputs=specimen)
    assert json.loads(path.read_text())["inputs"] == specimen
