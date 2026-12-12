"""EXP-066. Verify at most one alternative at each of two useful deadlines."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import INF, Archive, read_archive
from .common import git_head, record
from .evaluate import Score, World, paired
from .missions import panel, training
from .pairing import SEEDS, Counts, lift, log_counts, permute
from .text import (
    TEXT_PATH,
    TEXT_SHA,
    TEXT_URL,
    TextIndex,
    body_terms,
    categories,
    jaccard,
    make_index,
)
from .verify import arrival

PREREG = "163ee626b581f75aa523e445f5ca6e2220a37967"
RANKS = ("degree", "page", "paired", *(f"shuffle_{i}" for i in SEEDS),
         "categories", "text", "masked", "title")
NAMES = ("uniform", *RANKS)
Nominations = Callable[[int, int, list[int]], dict[str, int]]


@dataclass
class Evidence:
    degrees: list[int]
    counts: dict[str, Counts]
    categories: list[set[str]]
    text: TextIndex

    def nominate(self, s: int, t: int, alternatives: list[int]) -> dict[str, int]:
        # Stable sort preserves SHA order on a degree tie. No links to t are queried here.
        vs = sorted(alternatives, key=self.degrees.__getitem__, reverse=True)
        similarities = {v: self.text.score(v, t) for v in vs}
        if not np.isfinite(list(similarities.values())).all():
            raise ValueError("Nonfinite similarity")
        choices = {"degree": vs[0]}
        for name, model in self.counts.items():
            choices[name] = max(vs, key=lambda v: model(s, v, t))
        choices["categories"] = max(vs, key=lambda v: jaccard(self.categories[v], self.categories[t]))
        for i, name in enumerate(("text", "masked", "title")):
            choices[name] = max(vs, key=lambda v: similarities[v][i])
        return choices


@dataclass(frozen=True)
class Chance:
    n: int
    chances: dict[str, float]


@dataclass
class PathResult:
    ordinary: float
    exhaustive: float
    # Each entry is (success, probes spent, candidates ranked).
    scores: dict[str, tuple[float, float, float]]
    guide_candidates: int


def simulate(world: World, s: int, t: int, deadline: int, guide: Score,
             nominate: Nominations) -> PathResult:
    """All rankings share the ordinary path until their first success."""
    seen = {s}
    chances: list[Chance] = []
    u = s
    ordinary = 0.
    scanned = 0
    for remaining in range(deadline, 0, -1):
        if t in world.adjacent[u]:
            ordinary = 1.
            break
        vs = [x for x in world.candidates[u] if x not in seen]
        if not vs:
            break
        scanned += len(vs)
        favorite = max(vs, key=lambda x: guide(u, x, t))
        if remaining in (2, 3) and len(vs) > 1:
            vs.remove(favorite)
            choices = nominate(u, t, vs)
            legal = set(vs)
            if set(choices) != set(RANKS) or not set(choices.values()) <= legal:
                raise ValueError("Illegal nomination")
            winners = {x for x in vs if t in world.adjacent[x]}
            wins = {k: float(x in winners) for k, x in choices.items()}
            wins["uniform"] = len(winners) / len(vs)
            chances.append(Chance(len(vs), wins))
        u = favorite
        seen.add(u)
    exhaustive = float(bool(ordinary or any(c.chances["uniform"] for c in chances)))
    scores = {}
    for name in NAMES:
        alive, probes, volume = 1., 0., 0.
        for c in chances:
            probes += alive
            volume += c.n * alive
            alive *= 1. - c.chances[name]
        finish = 1. - (1. - ordinary) * alive
        if not (ordinary <= finish <= exhaustive and 0 <= probes <= 2):
            raise ValueError("Success nesting or budget violation")
        scores[name] = finish, probes, volume
    return PathResult(ordinary, exhaustive, scores, scanned)


def report(paths: list[PathResult], mask: np.ndarray) -> dict:
    rows = [p for p, ok in zip(paths, mask, strict=True) if ok]
    n = len(rows)
    if not n:
        return {"n": 0}
    ordinary = sum(p.ordinary for p in rows)
    exhaustive = sum(p.exhaustive for p in rows)
    rules = {}
    for name in NAMES:
        totals = np.array([p.scores[name] for p in rows]).sum(axis=0)
        rescues = float(totals[0] - ordinary)
        rules[name] = {
            "finishes": float(totals[0]), "rate": float(totals[0] / n),
            "rescued": rescues, "share": rescues / (exhaustive - ordinary)
            if exhaustive > ordinary else None,
            "mean_probes": float(totals[1] / n), "mean_alternatives": float(totals[2] / n),
        }
    return {"n": n, "ordinary": int(ordinary), "exhaustive": int(exhaustive),
            "ordinary_candidates": sum(p.guide_candidates for p in rows),
            "rules": rules}


def contrasts(paths: dict[str, list[PathResult]], goals: list[int]) -> dict:
    deg = paths["degree"]
    pair = paths["paired"]

    def scores(rows: list[PathResult], key: str) -> np.ndarray:
        return np.array([x.scores[key][0] for x in rows])

    def baseline(rows: list[PathResult], key: str) -> np.ndarray:
        return np.array([getattr(x, key) for x in rows])

    shuffle = np.mean([scores(deg, f"shuffle_{i}") for i in SEEDS], axis=0)
    ds = scores(deg, "degree")
    click = scores(deg, "paired")
    left = scores(deg, "masked")
    all_words = scores(deg, "text")
    deltas = {
        "unaided_paired_minus_degree": baseline(pair, "ordinary") - baseline(deg, "ordinary"),
        "exhaustive_degree_minus_paired": baseline(deg, "exhaustive") - baseline(pair, "exhaustive"),
        "paired_minus_shuffled": click - shuffle,
        "masked_minus_degree": left - ds,
        "text_minus_degree": all_words - ds,
        "masked_minus_half": (left - ds) - .5 * (all_words - ds),
        "combined_minus_paired": click - scores(pair, "paired"),
        "combined_minus_degree": click - ds,
        "text_minus_paired": all_words - click,
        "title_minus_text": scores(deg, "title") - all_words,
        "categories_minus_degree": scores(deg, "categories") - ds,
    }
    return {k: paired(goals, x, 6600) for k, x in deltas.items()}


def decide(deltas: dict) -> dict:
    d = {k: x["mean"] for k, x in deltas.items()}
    outcomes = {
        "h66a": d["unaided_paired_minus_degree"] > 0 and d["exhaustive_degree_minus_paired"] > 0,
        "h66b": d["paired_minus_shuffled"] >= .02,
        "h66c": (d["masked_minus_degree"] >= .05 and d["text_minus_degree"] > 0
                 and d["masked_minus_half"] >= 0),
        "h66d": d["combined_minus_paired"] >= .02 and d["combined_minus_degree"] >= .02,
    }
    return {**outcomes, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                             for k, v in outcomes.items())}


def experiment(data: Archive, text: TextIndex, cats: list[set[str]]) -> dict:
    g = data.graph
    cases = panel(data, 1)
    if g.inconsistent_cells or len(cases.missions) < 500:
        raise ValueError("Bad graph or panel")
    events, flow = training(data)
    goals = Counter(t for _, _, t in events)
    pages = log_counts(g, events)
    pairs = lift(g, events)
    models = {"page": Counts(pages, pairs, 1., 0.), "paired": Counts(pages, pairs, 1., .5)}
    for seed in SEEDS:
        models[f"shuffle_{seed}"] = Counts(pages, lift(g, permute(events, seed)), 1., .5)
    degrees = list(map(len, g.edges))
    evidence = Evidence(degrees, models, cats, text)
    world = World.from_graph(g)
    incoming: list[set[int]] = [set() for _ in g.names]
    outgoing = list(map(set, g.edges))
    for u, links in enumerate(outgoing):
        for v in links:
            incoming[v].add(u)
    from .missions import tie_order
    rank = [b""] * len(g.names)
    for i, v in enumerate(tie_order(g)):
        rank[v] = i.to_bytes(4, "big")
    paths: dict[str, list[PathResult]] = {}
    guides: dict[str, Score] = {"degree": lambda u, v, t: float(degrees[v]), "paired": models["paired"]}
    for name, guide in guides.items():
        paths[name] = []
        for s, t in cases.missions:
            limit = int(g.distance[s, t]) + 1
            p = simulate(world, s, t, limit, guide, evidence.nominate)
            slow, fast, _ = arrival(outgoing, incoming, rank, s, t, limit, guide)
            if (slow != INF, fast != INF) != (bool(p.ordinary), bool(p.exhaustive)):
                raise ValueError("Independent opportunity check failed")
            paths[name].append(p)
    targets = [t for _, t in cases.missions]
    seen = np.array([goals[t] > 0 for t in targets])
    completed = np.array([c.n_completed > 0 for c in cases.missions.values()])
    groups = {"all": np.ones(len(seen), dtype=bool), "seen": seen, "unseen": ~seen,
              "completed": completed, "unfinished_only": ~completed}
    results = {k: {label: report(rows, mask) for label, mask in groups.items()}
               for k, rows in paths.items()}
    diff = contrasts(paths, targets)
    return {"flow": {"training": flow, "test": cases.flow},
            "index": {**text.stats, "category_assignments": sum(map(len, cats)),
                      "articles_with_categories": sum(bool(x) for x in cats)},
            "results": results, "differences": diff, "decision": decide(diff)}


if __name__ == "__main__":
    import scipy
    code = git_head()
    start = time.monotonic()
    archive = read_archive()
    stats: Counter[str] = Counter()
    idx = make_index(archive.graph.names, body_terms(archive.graph, TEXT_PATH, stats), stats)
    print("Article index ready", idx.stats, flush=True)
    result = experiment(archive, idx, categories(archive.graph))
    record("EXP-066", PREREG, code, start, {**result, "scipy": scipy.__version__},
           Path("results/exp066_probes.json"), seconds_limit=1800, extra_inputs={TEXT_URL: TEXT_SHA})
