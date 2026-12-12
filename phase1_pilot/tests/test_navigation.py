"""Toy files only. The public archive is never needed for CI."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.navigation.archive import (
    BACK,
    INF,
    PREFIX,
    UNKNOWN,
    Archive,
    Attempt,
    check_distances,
    first_status,
    partition,
    read_archive,
)
from scripts.navigation.common import record
from scripts.navigation.conflicts import detour, diagnose


@pytest.fixture
def fixture_archive(tmp_path: Path) -> Callable[..., Archive]:
    def make(**changes: str) -> Archive:
        files = {
            "articles.tsv": "A\nB\nC\nD\nE\nF%3BF\nG\n",
            "links.tsv": "A\tB\nA\tB\nA\tE\nA\tG\nA\tF%3BF\nB\tC\nC\tD\nE\tB\nG\tE\n",
            "shortest-path-distance-matrix.txt":
                "0123111\n_012___\n__01___\n___0___\n_1230__\n_____0_\n_2341_0\n",
            "paths_finished.tsv": "anon\t0\t0\tA;B;C;D\tNULL\nanon\t0\t0\tA;E;<;B;C;D\t1\n",
            "paths_unfinished.tsv": "anon\t0\t0\tA;F%3BF\tD\trestart\nbad\trow\n",
        }
        path = tmp_path / "test.tar.gz"
        with tarfile.open(path, "w:gz") as tf:
            for filename, body in {**files, **changes}.items():
                raw = ("# header\n\n" + body).encode()
                info = tarfile.TarInfo(PREFIX + filename)
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))
        with pytest.raises(ValueError, match="hash"):
            read_archive(path)
        return read_archive(path, hashlib.sha256(path.read_bytes()).hexdigest())
    return make


def test_archive_and_independent_validation(fixture_archive) -> None:
    data = fixture_archive()
    g = data.graph
    assert g.raw_links == 9 and g.edges[0] == (1, 4, 5, 6)
    assert g.inconsistent_cells == 0
    assert g.distance[3, 0] == INF and g.distance[0, 3] == 3
    assert data.malformed == {"finished": 0, "unfinished": 1}
    assert data.attempts[1].steps == (0, 4, BACK, 1, 2, 3)
    assert data.attempts[-1].steps == (0, 5)
    assert {p.split for p in data.attempts} == {partition("A", "D")}
    assert {partition(f"A{i}", "D") for i in range(80)} == {"train", "dev", "test"}
    bad = g.distance.copy()
    bad[2, 3] = 7
    recovered, errors = check_distances(g.edges, bad)
    assert errors and np.array_equal(recovered, g.distance)
    with pytest.raises(ValueError, match="dimensions"):
        check_distances(g.edges, bad[1:])
    with pytest.raises(ValueError, match="row"):
        fixture_archive(**{"shortest-path-distance-matrix.txt": "_0?__\n"})
    with pytest.raises(ValueError, match="Missing"):
        fixture_archive(**{"shortest-path-distance-matrix.txt": ""})
    with pytest.raises(ValueError, match="index"):
        fixture_archive(**{"articles.tsv": "A\nA\n"})


def test_conflict_is_over_all_optimal_moves_and_repeated_missions(fixture_archive) -> None:
    g = fixture_archive().graph
    clicks = [1, 4, 4, 4, 6, 5]
    attempts = [Attempt((0, v, 3), 3, True, "train") for v in clicks]
    attempts += [Attempt((0, 4), 2, False, "train"), Attempt((0, 1, 3), 3, True, "dev")]
    a = Archive(g, attempts, {"finished": 0, "unfinished": 0})
    with pytest.raises(ValueError, match="Too few"):
        diagnose(a)
    result = diagnose(a, minimum=1)
    assert result["flow"]["finished"] == {"long": 6, "reserved": 1, "malformed": 0}
    assert result["results"]["unfinished"]["two"]["n"] == 1
    s = result["results"]["finished"]["long"]
    assert s["bins"] == {"zero": 1, "one": 3, "two": 1, "three_plus": 0, "unreachable": 1}
    assert [x["conflicts"] for x in s["budget"]] == [5, 2, 1]
    assert [x["uniform_fraction"] for x in s["budget"]] == [.75, .50, .25]
    assert s["repeat"]["lost_matches"] == 2
    assert result["decision"]["verdict"] == "H64A_MET_H64B_MET"
    with pytest.raises(ValueError, match="Impossible"):
        detour(g, 0, 3, 3)


def test_exclusions_and_ties(fixture_archive) -> None:
    g = fixture_archive().graph
    cases = {"no_click": ((0,), 3), "back": ((0, BACK), 3),
             "unknown_click": ((0, UNKNOWN), 3), "missing_link": ((0, 3), 3),
             "unreachable": ((1, 2), 0), "direct": ((0, 1), 1),
             "trivial": ((0, 1), 0), "invalid_endpoint": ((0, 1), UNKNOWN),
             "long": ((0, 4), 3), "empty": ((), UNKNOWN)}
    for label, (steps, target) in cases.items():
        a = Attempt(steps, target, False, "train" if target >= 0 else None)
        assert first_status(g, a) == label
    two = fixture_archive(**{"links.tsv": "A\tB\nA\tE\nB\tC\nE\tC\nC\tD\n"}).graph
    assert [detour(two, 0, 3, v) for v in two.edges[0]] == [0, 0]


def test_non_overwriting_record(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    args = ("test", "prereg", "code", time.monotonic(), {"decision": "go"}, path)
    record(*args)
    assert json.loads(path.read_text())["execution"]["git_sha"] == "code"
    with pytest.raises(FileExistsError):
        record(*args)
    with pytest.raises(TimeoutError):
        record(*args, seconds_limit=-1)


def test_tamper_evident_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.navigation import bundle
    from scripts.navigation.common import git_head
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "scripts" / "navigation" / "bundle.py"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"test")
    Path("sources.json").write_text(json.dumps({
        "commit": "a" * 40, "sha256": {"scripts/navigation/bundle.py":
                                      hashlib.sha256(f.read_bytes()).hexdigest()}}))
    assert git_head() == "a" * 40
    f.write_text("other")
    with pytest.raises(ValueError):
        git_head()
    monkeypatch.setattr(bundle, "urlopen", lambda url, timeout: io.BytesIO(b"toy"))
    with pytest.raises(ValueError, match="archive"):
        bundle.fetch()
    monkeypatch.setattr(bundle, "SHA256", hashlib.sha256(b"toy").hexdigest())
    bundle.fetch()
    assert bundle.ARCHIVE.read_bytes() == b"toy"


def test_navigation_tables_generated_in_repository(capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.log_experiment import main
    from scripts.navigation.render import render
    root = Path(__file__).resolve().parents[2]
    wanted = (root / "research" / "NAVIGATION_RESULTS.md").read_text()
    assert render(root) == wanted
    assert main(["--render-navigation", "--dry-run"]) == 0
    assert capsys.readouterr().out == wanted
    assert main(["--render-navigation", "--render-review"]) == 2
    assert main(["--render-navigation", "--exp-id", "EXP-000"]) == 2
