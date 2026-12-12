"""EXP-068. Enumerate matched goal pairs with disjoint sets of shortest exits."""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import INF, Archive, Graph, read_archive
from .common import git_head, record
from .evaluate import World, paired
from .last_link import previous_queries, queries
from .missions import Event, training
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

PREREG = "19a08827ce5810a5c3169f610667e9f987f4d11f"
EVENTS = "203199eaeda3446aaa1de1945b3fca3816fc9c9413662d7888d081fc258e94e1"
PREVIOUS = "c2e683b491aa20cf766e1fefda842a969edc7568b42ae474befe569f1cc703fb"
Task = tuple[int, int, int]
Block = tuple[list[int], list[int]]
METRICS = ("match", "tied", "single", "both", "changed")


def digest(rows: Sequence[tuple[int, ...]]) -> str:
    return hashlib.sha256(np.asarray(rows, dtype="<i4").tobytes()).hexdigest()


def disjoint_blocks(items: list[tuple[int, int]]) -> list[Block]:
    """Each rectangle of distinct bitsets represents a product of compatible target lists."""
    same: dict[int, list[int]] = defaultdict(list)
    for goal, mask in items:
        if not mask:
            raise ValueError("Missing optimal exit")
        same[mask].append(goal)
    masks = sorted(same)
    return [(same[x], same[y]) for i, x in enumerate(masks) for y in masks[i + 1:] if not x & y]


def choose(blocks: list[Block], rng: np.random.Generator) -> tuple[int, tuple[int, int] | None]:
    size = sum(len(a) * len(b) for a, b in blocks)
    if not size:
        return 0, None
    k = int(rng.integers(size))
    for a, b in blocks:
        if k < len(a) * len(b):
            return size, (a[k // len(b)], b[k % len(b)])
        k -= len(a) * len(b)
    raise ValueError("Lost pair")


def splits(data: Archive, events: list[Event], parity: int, *,
           more_exclusions: np.ndarray | None = None,
           seed_base: int = 68000) -> tuple[dict, dict[str, list[Task]]]:
    g = data.graph
    counts = Counter(t for _, _, t in events)
    prior = queries(data, counts)
    if digest(events) != EVENTS or digest(prior) != PREVIOUS:
        raise ValueError("Earlier inputs changed")
    forbidden = previous_queries(data, counts)
    for s, t in prior:
        forbidden[t].add(s)
    coverage: dict[str, Counter[str]] = {"three": Counter(), "far": Counter()}
    tasks: dict[str, list[Task]] = {"three": [], "far": []}
    ts = np.array(sorted(counts), dtype=int)
    excluded = np.zeros_like(g.distance, dtype=bool)
    if more_exclusions is not None:
        excluded |= more_exclusions
    for t, ss in forbidden.items():
        excluded[list(ss), t] = True
    bands = {t: n.bit_length() - 1 for t, n in counts.items()}
    for s, row in enumerate(g.edges):
        if hashlib.sha256(g.names[s].encode()).digest()[-1] % 2 != parity:
            continue
        rng = np.random.Generator(np.random.PCG64(seed_base + s))
        ds = g.distance[s, ts]
        ok = (ds >= 3) & (ds < INF) & ~excluded[s, ts]
        goals = ts[ok]
        d = ds[ok]
        # The bit at position i indicates that row[i] lies on a shortest path.
        moves = g.distance[np.ix_(list(row), goals)].T == (d - 1)[:, None]
        masks = np.packbits(moves, axis=1, bitorder="little")
        groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for t, length, mask in zip(goals.tolist(), d.tolist(), masks, strict=True):
            groups[length, bands[t]].append((t, int.from_bytes(mask.tobytes(), "little")))
        for name in ("three", "far"):
            c = coverage[name]
            c["starts"] += 1
            buckets = [items for (length, band), items in sorted(groups.items())
                       if (length == 3) == (name == "three") and len(items) > 1]
            n = sum(len(items) * (len(items) - 1) // 2 for items in buckets)
            c["matched_starts"] += bool(n)
            c["matched_pairs"] += n
            if len(row) < 2:
                continue
            blocks = [b for items in buckets for b in disjoint_blocks(items)]
            eligible, pair = choose(blocks, rng)
            if eligible > n:
                raise ValueError("Invalid pair count")
            c["disjoint_pairs"] += eligible
            if pair is not None:
                a, b = pair
                if (s in forbidden[a] or s in forbidden[b] or a == b or
                        bands[a] != bands[b] or g.distance[s, a] != g.distance[s, b]):
                    raise ValueError("Invalid goal pairing")
                tasks[name].append((s, a, b))
                c["disjoint_starts"] += 1
    return coverage, tasks


@dataclass(frozen=True)
class Problem:
    links: tuple[int, ...]
    left: frozenset[int]
    right: frozenset[int]
    degree: tuple[int, ...]

    @classmethod
    def build(cls, g: Graph, world: World, task: Task) -> Problem:
        s, a, b = task
        links = world.candidates[s]
        d = int(g.distance[s, a])
        left, right = (frozenset(i for i, v in enumerate(links) if g.distance[v, t] == d - 1)
                       for t in (a, b))
        if d != g.distance[s, b] or not left or not right or left & right:
            raise ValueError("Goals need disjoint optimal openings of equal length")
        return cls(links, left, right, tuple(len(g.edges[v]) for v in links))

    def score(self, scores: Sequence[tuple[float, float]], retrieval: bool = False) -> np.ndarray:
        if len(scores) != len(self.links) or any(not (math.isfinite(x) and math.isfinite(y))
                                                 for x, y in scores):
            raise ValueError("Invalid choice scores")
        # Relative preference of each offered action for the left over the right goal.
        ratios = [x - y for x, y in scores]
        wins = ties = 0
        for i in self.left:
            for j in self.right:
                gain = ratios[i] - ratios[j]
                wins += int(gain > 1e-12)
                ties += int(abs(gain) <= 1e-12)
        n = len(self.left) * len(self.right)
        u, v = (max(range(len(scores)),
                    key=lambda k: (scores[k][j], self.degree[k] if retrieval else 0))
                for j in (0, 1))
        a, b = u in self.left, v in self.right
        return np.array([(wins + .5 * ties) / n, ties / n, (a + b) / 2, a and b, u != v],
                        dtype=float)


def models(g: Graph, events: list[Event]) -> dict[str, Counts]:
    pages = log_counts(g, events)
    pairs = lift(g, events)
    output = {"page": Counts(pages, pairs, 1., 0.), "paired": Counts(pages, pairs, 1., .5)}
    for i in SEEDS:
        output[f"shuffle_{i}"] = Counts(pages, lift(g, permute(events, i)), 1., .5)
    return output


def score_tasks(
    g: Graph, world: World, tasks: list[Task], fits: dict[str, Counts],
    text: TextIndex, cats: list[set[str]],
) -> dict[str, np.ndarray]:
    records: dict[str, list[np.ndarray]] = defaultdict(list)
    for task in tasks:
        s, a, b = task
        problem = Problem.build(g, world, task)
        vs = problem.links
        records["degree"].append(problem.score([(x, x) for x in problem.degree]))
        for name, fit in fits.items():
            records[name].append(problem.score([(fit(s, v, a), fit(s, v, b)) for v in vs]))
        for name, lists in (("categories", cats), ("links", world.adjacent)):
            vals = [(jaccard(lists[v], lists[a]), jaccard(lists[v], lists[b])) for v in vs]
            records[name].append(problem.score(vals, True))
        comparisons = [(text.score(v, a), text.score(v, b)) for v in vs]
        for i, k in enumerate(("text", "masked", "title")):
            records[k].append(problem.score([(x[i], y[i]) for x, y in comparisons], True))
    if not tasks:
        return {}
    scores = {k: np.stack(series) for k, series in records.items()}
    scores["permuted"] = np.mean([scores[f"shuffle_{i}"] for i in SEEDS], axis=0)
    for name in ("page", "degree"):
        m, tie, one, both, changed = scores[name].T
        if ((m != .5) | (tie != 1.) | (one > .5) | (both != 0.) | (changed != 0.)).any():
            raise ValueError("Blind control failed")
    return scores


def summarize(g: Graph, tasks: list[Task], scores: dict[str, np.ndarray]) -> dict:
    return {
        "n": len(tasks), "digest": digest(tasks),
        "distance": Counter(str(int(g.distance[s, t])) for s, t, _ in tasks),
        "candidate_scores_per_method": 2 * sum(len(g.edges[s]) for s, _, _ in tasks),
        "goals": len({t for s, a, b in tasks for t in (a, b)}),
        "models": {k: dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True))
                   for k, values in scores.items()},
    }


def contrasts(scores: dict[str, np.ndarray]) -> dict:
    deltas = {}
    for left, right in (("paired", "page"), ("paired", "permuted"), ("masked", "paired"),
                        ("links", "degree"), ("links", "masked"), ("text", "paired")):
        for key in ("match", "single", "both"):
            k = METRICS.index(key)
            delta = scores[left][:, k] - scores[right][:, k]
            deltas[f"{left}_vs_{right}_{key}"] = paired(range(len(delta)), delta, 6800)
    for d in deltas.values():
        d["starts"] = d.pop("goals")
    return deltas


def decide(far: dict, differences: dict) -> dict:
    if far["n"] < 200:
        return {"verdict": "DESCRIPTIVE_ONLY"}
    paired_clicks = far["models"]["paired"]
    links = far["models"]["links"]
    d = {k: v["mean"] for k, v in differences.items()}
    results = {
        "h68a": paired_clicks["match"] >= .52 and d["paired_vs_permuted_match"] >= .02,
        "h68b": (paired_clicks["both"] >= .02 and d["paired_vs_page_single"] >= .02 and
                 d["paired_vs_permuted_single"] >= .02),
        "h68c": d["masked_vs_paired_match"] >= .02 and d["masked_vs_paired_single"] >= .02,
        "h68d": links["match"] >= .55 and d["links_vs_degree_single"] >= .02,
    }
    return {**results, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                            for k, v in results.items())}


def experiment(data: Archive, text: TextIndex, cats: list[set[str]]) -> dict:
    g = data.graph
    if g.inconsistent_cells:
        raise ValueError("Invalid distances")
    events, _ = training(data)
    coverage, tasks = splits(data, events, 0)
    world = World.from_graph(g)
    fits = models(g, events)
    output, differences = {}, {}
    for name, panel in tasks.items():
        scores = score_tasks(g, world, panel, fits, text, cats)
        output[name] = summarize(g, panel, scores)
        if name == "far" and panel:
            differences = contrasts(scores)
    return {"results": output, "coverage": coverage, "index": text.stats,
            "differences": differences, "decision": decide(output["far"], differences)}


if __name__ == "__main__":
    import scipy
    code = git_head()
    start = time.monotonic()
    archive = read_archive()
    stats: Counter[str] = Counter()
    idx = make_index(archive.graph.names, body_terms(archive.graph, TEXT_PATH, stats), stats)
    print("Indexed articles", flush=True)
    result = experiment(archive, idx, categories(archive.graph))
    record("EXP-068", PREREG, code, start, {**result, "scipy": scipy.__version__},
           Path("results/exp068_openings.json"), seconds_limit=1800, extra_inputs={TEXT_URL: TEXT_SHA})
