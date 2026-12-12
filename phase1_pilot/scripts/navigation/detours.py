"""Audit the detour panels in EXP-072 by enumerating pairs of recorded missions."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from pathlib import Path

from .archive import INF, Archive, read_archive
from .text import TEXT_PATH, TextIndex, body_terms, make_index
from .verify import verify


@dataclass(frozen=True, slots=True)
class Detour:
    s: int
    d: int
    t: int
    u: int
    a: int
    b: int
    complete_a: bool
    complete_b: bool
    n: int
    mass: float

    @property
    def unfinished(self) -> bool:
        return not (self.complete_a or self.complete_b)

    @property
    def finished(self) -> bool:
        return self.complete_a and self.complete_b


def detours(data: Archive) -> Iterator[Detour]:
    """Group missions first, then cross action histograms. No array scoring code."""
    groups: dict[tuple[int, int], dict[int, Counter[tuple[int, bool]]]] = defaultdict(
        lambda: defaultdict(Counter))
    g = data.graph
    for path in data.attempts:
        if len(path.steps) < 2:
            continue
        s, a = path.steps[:2]
        t = path.target
        if min(s, a, t) < 0 or a not in g.edges[s]:
            continue
        d = int(g.distance[s, t])
        if 3 <= d < INF:
            groups[s, d][t][a, path.completed] += 1
    def equal_cost(first: int, t: int, u: int, d: int) -> bool:
        left, right = (int(g.distance[first, goal]) for goal in (t, u))
        return d <= left < INF and left == right

    for (s, d), trials in sorted(groups.items()):
        for t, u in combinations(sorted(trials), 2):
            denominator = trials[t].total() * trials[u].total()

            for ((a, ok), k), ((b, done), j) in product(trials[t].items(), trials[u].items()):
                if a != b and equal_cost(a, t, u, d) and equal_cost(b, t, u, d):
                    yield Detour(s, d, t, u, a, b, ok, done, k * j, k * j / denominator)


def cosine(x: Mapping[int, float], y: Mapping[int, float], hidden: set[int]) -> float:
    """Recompute from the remaining words, without the precomputed inner products."""
    left = math.fsum(a * a for k, a in x.items() if k not in hidden)
    right = math.fsum(b * b for k, b in y.items() if k not in hidden)
    common = math.fsum(x[k] * y[k] for k in (x.keys() & y.keys()) - hidden)
    return common / math.sqrt(left * right) if min(left, right, common) > 1e-12 else 0.


def audit(items: list[Detour], index: TextIndex, reference: dict) -> int:
    @cache
    def score(i: int, j: int) -> float:
        return cosine(index.docs[i], index.docs[j], index.titles[i].keys() | index.titles[j].keys())

    checked = 0
    for group in ("three", "far", "all", "five_plus"):
        for split in ("detour", "finished_detour", "unfinished_detour"):
            stats: dict[int, list[tuple[float, float]]] = defaultdict(list)
            pairs = 0
            for r in items:
                if ((group == "three" and r.d != 3) or (group == "far" and r.d < 4) or
                        (group == "five_plus" and r.d < 5)):
                    continue
                if (split == "finished_detour" and not r.finished) or (
                        split == "unfinished_detour" and not r.unfinished):
                    continue
                margin = math.fsum([score(r.a, r.t), score(r.b, r.u), -score(r.a, r.u), -score(r.b, r.t)])
                value = .5 if abs(margin) <= 1e-12 else float(margin > 0)
                stats[r.s].append((value * r.mass, r.mass))
                pairs += r.n
            result = reference[group][split]
            verify(pairs, result["pairs"])
            verify(len(stats), result["starts"])
            verify(math.fsum(w for rows in stats.values() for x, w in rows), result["mass"])
            if stats:
                means = [math.fsum(x for x, _ in rows) / math.fsum(w for _, w in rows)
                         for rows in stats.values()]
                verify(math.fsum(means) / len(stats), result["scores"]["masked"]["mean"])
            checked += 1
    return checked


if __name__ == "__main__":
    archive = read_archive()
    stats: Counter[str] = Counter()
    idx = make_index(archive.graph.names, body_terms(archive.graph, TEXT_PATH, stats), stats)
    expected = json.loads(Path("results/exp072_intent.json").read_text())
    print("Verified detour panels", audit(list(detours(archive)), idx, expected["results"]))
