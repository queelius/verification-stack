"""Only article indices, status and actions enter the analysis. No extraction to disk."""

from __future__ import annotations

import csv
import hashlib
import io
import tarfile
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

URL = "https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz"
SHA256 = "97697096f5d2dcb77aa69e3992305c6c561de89edb9fb10b5ad9feaf8ba534d5"
PREFIX = "wikispeedia_paths-and-graph/"
ARCHIVE = Path("runs/navigation/wikispeedia.tar.gz")
INF = 255
BACK = -1
UNKNOWN = -2
Split = Literal["train", "dev", "test"]
Mission = tuple[int, int]


@lru_cache(maxsize=150_000)
def fold_id(start: str, target: str) -> int:
    pair = f"wikispeedia-v1\0{start}\0{target}".encode()
    return int.from_bytes(hashlib.sha256(pair).digest(), "big") % 10


def partition(start: str, target: str) -> Split:
    fold = fold_id(start, target)
    return "test" if fold < 2 else "dev" if fold == 2 else "train"


@dataclass(frozen=True, slots=True)
class Attempt:
    steps: tuple[int, ...]
    target: int
    completed: bool
    split: Split | None

    @property
    def mission(self) -> Mission:
        return self.steps[0], self.target


@dataclass(frozen=True)
class Graph:
    names: tuple[str, ...]
    edges: tuple[tuple[int, ...], ...]
    distance: np.ndarray
    raw_links: int
    inconsistent_cells: int

    def split(self, source: int, target: int) -> Split:
        return partition(self.names[source], self.names[target])


@dataclass(frozen=True)
class Archive:
    graph: Graph
    attempts: list[Attempt]
    malformed: dict[str, int]


def _rows(tf: tarfile.TarFile, name: str) -> Iterator[list[str]]:
    member = tf.getmember(PREFIX + name)
    if not member.isfile() or member.size > 64_000_000:
        raise ValueError(f"Invalid member {name}")
    fp = tf.extractfile(member)
    if fp is None:
        raise ValueError(name)
    with io.TextIOWrapper(fp, encoding="utf-8") as f:
        lines = (s for s in f if s.strip() and not s.startswith("#"))
        yield from csv.reader(lines, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True)


def _bfs(edges: tuple[tuple[int, ...], ...], start: int) -> list[int]:
    d = [INF] * len(edges)
    d[start] = 0
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in edges[u]:
            if d[v] == INF:
                d[v] = d[u] + 1
                if d[v] >= INF:
                    raise ValueError("Distance exceeds representation")
                queue.append(v)
    return d


def check_distances(
    edges: tuple[tuple[int, ...], ...], distances: np.ndarray
) -> tuple[np.ndarray, int]:
    """The Bellman equations characterize every distance, including unreachable pairs."""
    n = len(edges)
    if distances.shape != (n, n):
        raise ValueError("Invalid matrix dimensions")
    inconsistent = 0
    for u, row in enumerate(edges):
        if row:
            best = distances[list(row)].min(axis=0).astype(np.uint16)
            expected = np.minimum(best + 1, INF)
        else:
            expected = np.full(n, INF)
        expected[u] = 0
        inconsistent += int(np.count_nonzero(expected != distances[u]))
    if inconsistent:
        distances = np.asarray([_bfs(edges, u) for u in range(n)], dtype=np.uint8)
    for u in range(0, n, max(1, n // 17)):
        if not np.array_equal(distances[u], _bfs(edges, u)):
            raise ValueError("BFS disagreement")
    distances.setflags(write=False)
    return distances, inconsistent


def _graph(tf: tarfile.TarFile) -> tuple[Graph, dict[str, int]]:
    names = tuple(s for (s,) in _rows(tf, "articles.tsv"))
    ids = {s: i for i, s in enumerate(names)}
    if not names or len(ids) != len(names) or "<" in ids or "" in ids:
        raise ValueError("Invalid article index")
    adj: list[set[int]] = [set() for _ in names]
    count = 0
    for a, b in _rows(tf, "links.tsv"):
        adj[ids[a]].add(ids[b])
        count += 1
    edges = tuple(tuple(sorted(row)) for row in adj)
    matrix = np.empty((len(ids), len(ids)), dtype=np.uint8)
    rows = 0
    for (line,) in _rows(tf, "shortest-path-distance-matrix.txt"):
        if len(line) != len(ids) or line.strip("_0123456789") or rows >= len(ids):
            raise ValueError("Invalid distance row")
        raw = np.frombuffer(line.encode("ascii"), dtype=np.uint8)
        matrix[rows] = np.where(raw == ord("_"), INF, raw - ord("0"))
        rows += 1
    if rows != len(ids):
        raise ValueError("Missing distance row")
    matrix, inconsistent = check_distances(edges, matrix)
    return Graph(names, edges, matrix, count, inconsistent), ids


def read_archive(path: Path = ARCHIVE, expected: str = SHA256) -> Archive:
    """The only application entry point uses the pinned SNAP archive digest."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Archive hash mismatch")
        f.seek(0)
        with tarfile.open(fileobj=f, mode="r:gz") as tf:
            graph, ids = _graph(tf)
            attempts: list[Attempt] = []
            malformed = {"finished": 0, "unfinished": 0}
            seen: dict[Mission, Split] = {}
            for status in malformed:
                finished = status == "finished"
                for fields in _rows(tf, "paths_" + status + ".tsv"):
                    if len(fields) != (5 if finished else 6):
                        malformed[status] += 1
                        continue
                    # Leave names encoded, so semicolons in titles cannot split a path.
                    steps = tuple(BACK if s == "<" else ids.get(s, UNKNOWN)
                                  for s in fields[3].split(";")) if fields[3] else ()
                    target = (steps[-1] if steps else UNKNOWN) if finished else ids.get(fields[4], UNKNOWN)
                    split = None
                    if steps and min(steps[0], target) >= 0:
                        key = steps[0], target
                        split = graph.split(*key)
                        if seen.setdefault(key, split) != split:
                            raise ValueError("Split overlap")
                    attempts.append(Attempt(steps, target, finished, split))
    return Archive(graph, attempts, malformed)


def first_status(g: Graph, a: Attempt) -> str:
    if not a.steps:
        return "empty"
    if a.split is None:
        return "invalid_endpoint"
    if len(a.steps) < 2:
        return "no_click"
    s, t = a.mission
    v = a.steps[1]
    if v == BACK:
        return "back"
    if v == UNKNOWN:
        return "unknown_click"
    if v not in g.edges[s]:
        return "missing_link"
    d = int(g.distance[s, t])
    if d == INF:
        return "unreachable"
    return ("trivial", "direct", "two")[d] if d < 3 else "long"
