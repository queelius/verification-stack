"""EXP-072. Decode the recorded destination from real first actions, including detours."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .archive import INF, Archive, first_status, read_archive
from .common import git_head, record
from .evaluate import paired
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

PREREG = "bb7717a9fa8866feb46b746d0a7cb1fb97f107c2"
MODELS = ("text", "masked", "title", "links", "categories")
FIELDS = (*MODELS, *(k + "_tie" for k in MODELS), "actual", "exchanged", "gain", "masked_vs_links")
SUBSETS = ("all", "distinct", "finished", "unfinished", "detour", "finished_detour", "unfinished_detour")
DISTANCES = ("all", "three", "far", "five_plus")
Choice = tuple[int, int, bool]  # destination, first move, completed
Rating = Callable[[int, int], tuple[float, float, float, float, float]]


def information(accuracy: float) -> float:
    """Lower bound on bits about a uniformly randomized binary pairing."""
    if not 0. <= accuracy <= 1.:
        raise ValueError("Invalid accuracy")
    return 1 + math.fsum(p * math.log2(p) for p in (accuracy, 1 - accuracy) if p)


def observations(data: Archive) -> tuple[dict[tuple[int, int], Counter[Choice]], Counter[str]]:
    result: dict[tuple[int, int], Counter[Choice]] = defaultdict(Counter)
    flow: Counter[str] = Counter(malformed=sum(data.malformed.values()))
    for a in data.attempts:
        status = first_status(data.graph, a)
        flow[status] += 1
        if status == "long":
            s, t = a.mission
            d = int(data.graph.distance[s, t])
            result[s, d][t, a.steps[1], a.completed] += 1
    if flow.total() != len(data.attempts) + sum(data.malformed.values()) or (
            sum(c.total() for c in result.values()) != flow["long"]):
        raise ValueError("Lost observations")
    return result, flow


@dataclass
class Moment:
    count: int = 0
    mass: float = 0.
    sums: np.ndarray = field(default_factory=lambda: np.zeros(len(FIELDS)))

    def add(self, other: Moment) -> None:
        self.count += other.count
        self.mass += other.mass
        self.sums += other.sums


def blocks(goals: np.ndarray, limit: int = 131072) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Goals are sorted. Strict comparison includes each unlike pair once."""
    stride = max(1, limit // len(goals))
    for lo in range(0, len(goals), stride):
        i, j = np.nonzero(goals[lo:lo + stride, None] < goals[None, :])
        if len(i):
            yield i + lo, j


def scored(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Nonfinite decoder")
    a = np.sign(first - second)
    tied = np.abs(first - second) <= 1e-12
    return np.where(tied, .5, .5 * (1. + a)), tied


def compare(rows: Counter[Choice], d: int, matrix: np.ndarray, rating: Rating) -> dict[str, Moment]:
    """Account for the full cross product without counting repeat attempts as new missions."""
    result = {key: Moment() for key in SUBSETS}
    keys = sorted(rows)
    if not keys or keys[0][0] == keys[-1][0]:
        return result
    t, v, finished = (np.asarray(x) for x in zip(*keys, strict=True))
    counts = np.asarray([rows[k] for k in keys], dtype=np.int64)
    goals, gy = np.unique(t, return_inverse=True)
    moves, mx = np.unique(v, return_inverse=True)
    totals = np.bincount(gy, weights=counts)
    single = counts / totals[gy]
    estimates = np.array([[rating(a, b) for b in goals.tolist()] for a in moves.tolist()])
    distances = matrix[np.ix_(moves, goals)].astype(int)
    if (distances < d - 1).any() or d >= INF:
        raise ValueError("Invalid first action")
    for i, j in blocks(gy):
        x, y, p, q = mx[i], mx[j], gy[i], gy[j]
        orig = estimates[x, p] + estimates[y, q]
        swap = estimates[x, q] + estimates[y, p]
        acc, ties = scored(orig, swap)
        if not np.all(acc + scored(swap, orig)[0] == 1.) or not np.all(ties[x == y]):
            raise ValueError("Asymmetric orientation")
        a, b, c, e = distances[x, p], distances[x, q], distances[y, q], distances[y, p]
        own = .5 * ((a == d - 1).astype(float) + (c == d - 1))
        other = .5 * ((b == d - 1).astype(float) + (e == d - 1))
        detour = (x != y) & (a == b) & (c == e) & (a >= d) & (c >= d) & (a < INF) & (c < INF)
        if np.any((own + other)[detour]):
            raise ValueError("False detour")
        done = finished[i] & finished[j]
        lost = ~finished[i] & ~finished[j]
        groups = (np.ones_like(done), x != y, done, lost, detour, done & detour, lost & detour)
        values = np.column_stack((acc, ties, own, other, own - other,
                                  acc[:, MODELS.index("masked")] - acc[:, MODELS.index("links")]))
        n = counts[i] * counts[j]
        weight = single[i] * single[j]
        for moment, valid in zip(result.values(), groups, strict=True):
            if valid.any():
                w = weight[valid]
                moment.add(Moment(int(n[valid].sum()), float(w.sum()), w @ values[valid]))
    if not math.isclose(result["all"].mass, math.comb(len(goals), 2), abs_tol=1e-9):
        raise ValueError("Incorrect mission-pair weighting")
    return result


def summarize(starts: dict[int, Moment], eligible: int) -> dict:
    if not starts:
        return {"starts": 0, "pairs": 0, "mass": 0., "share": 0.}
    ids = sorted(starts)
    stats = np.array([starts[s].sums / starts[s].mass for s in ids])
    if not np.isfinite(stats).all() or len(ids) > eligible:
        raise ValueError("Invalid start averages")
    scores = {}
    for field_name, values in zip(FIELDS, stats.T, strict=True):
        # Arithmetic at the boundaries can differ by an ulp after weighted sums.
        if field_name not in ("masked_vs_links", "gain"):
            if values.min() < -1e-12 or values.max() > 1. + 1e-12:
                raise ValueError("Invalid rate")
            values = values.clip(0., 1.)
        z = paired(ids, values, 7200)
        scores[field_name] = {k: z[k] for k in ("mean", "low", "high")}
    return {"starts": len(ids), "pairs": sum(row.count for row in starts.values()),
            "mass": math.fsum(row.mass for row in starts.values()), "share": len(ids) / eligible,
            "scores": scores, "bits": information(scores["masked"]["mean"])}


def decide(result: dict) -> dict:
    def status(panel: dict, k: str = "masked", target: float = .55, null: float = .5) -> str:
        if panel["starts"] < 100:
            return "insufficient"
        z = panel["scores"][k]
        return "met" if z["mean"] >= target and z["low"] > null else "missed"

    far = result["far"]
    decision = {"h72a": status(far["all"]), "h72b": status(far["detour"]),
                "h72c": status(result["all"]["unfinished_detour"]),
                "h72d": status(far["distinct"], "masked_vs_links", .02, 0.)}
    return {**decision, "verdict": "_".join(f"{k}_{v}".upper() for k, v in decision.items())}


def evaluate(data: Archive, rating: Rating) -> dict:
    rows, flow = observations(data)
    panels: dict[str, dict[str, dict[int, Moment]]] = {
        name: {k: defaultdict(Moment) for k in SUBSETS} for name in DISTANCES}
    for (s, d), group in sorted(rows.items()):
        parts = compare(group, d, data.graph.distance, rating)
        bands = ["all", "three" if d == 3 else "far"]
        if d >= 5:
            bands.append("five_plus")
        for band in bands:
            for k, m in parts.items():
                if m.count:
                    panels[band][k][s].add(m)
    result = {band: {k: summarize(z, len(p["all"])) for k, z in p.items()}
              for band, p in panels.items()}
    return {"flow": flow, "results": result, "decision": decide(result)}


def experiment(data: Archive, index: TextIndex, cats: list[set[str]]) -> dict:
    if data.graph.inconsistent_cells:
        raise ValueError("Graph inconsistency")
    adj = list(map(set, data.graph.edges))

    @lru_cache(maxsize=200_000)
    def rating(a: int, b: int) -> tuple[float, float, float, float, float]:
        return *index.score(a, b), jaccard(adj[a], adj[b]), jaccard(cats[a], cats[b])

    result = evaluate(data, rating)
    return {**result, "index": index.stats, "evaluations": rating.cache_info().misses}


if __name__ == "__main__":
    import scipy
    code = git_head()
    start = time.monotonic()
    archive = read_archive()
    stats: Counter[str] = Counter()
    idx = make_index(archive.graph.names, body_terms(archive.graph, TEXT_PATH, stats), stats)
    print("Indexed articles", flush=True)
    output = experiment(archive, idx, categories(archive.graph))
    record("EXP-072", PREREG, code, start, {**output, "scipy": scipy.__version__},
           Path("results/exp072_intent.json"), seconds_limit=900, extra_inputs={TEXT_URL: TEXT_SHA})
