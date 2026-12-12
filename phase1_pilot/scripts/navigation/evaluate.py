"""Decisions have access to page links. Only the evaluator gets distances."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .archive import Graph, Mission
from .missions import Panel, tie_order

Score = Callable[[int, int, int], float]


@dataclass(frozen=True)
class World:
    candidates: tuple[tuple[int, ...], ...]
    adjacent: tuple[frozenset[int], ...]

    @classmethod
    def from_graph(cls, g: Graph) -> World:
        ranks = {v: r for r, v in enumerate(tie_order(g))}
        order = tuple(tuple(sorted(row, key=ranks.__getitem__)) for row in g.edges)
        return cls(order, tuple(map(frozenset, order)))

    def rollout(self, s: int, t: int, limit: int, score: Score, lookup: bool) -> Route:
        visited = {s}
        u = s
        first = -1
        calls = inspected = scored = checks = 0
        for step in range(1, limit + 1):
            calls += 1
            inspected += len(self.candidates[u])
            if t in self.adjacent[u]:
                return Route(t if first < 0 else first, step, calls, inspected, scored, checks)
            vs = [v for v in self.candidates[u] if v not in visited]
            if not vs:
                break
            if lookup:
                checks += len(vs)
                vs = [v for v in vs if t in self.adjacent[v]] or vs
            scored += len(vs)
            best = -math.inf
            choice = -1
            for v in vs:
                value = score(u, v, t)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite choice")
                if value > best:
                    best, choice = value, v
            if choice not in self.adjacent[u] or choice in visited:
                raise ValueError("Invalid choice")
            if step == 1:
                first = choice
            visited.add(choice)
            u = choice
        return Route(first, None, calls, inspected, scored, checks)


@dataclass(frozen=True, slots=True)
class Route:
    first: int
    steps: int | None
    calls: int
    inspected: int
    scored: int
    checks: int


@dataclass
class Evaluation:
    summary: dict
    outcomes: dict[str, np.ndarray]


def click_score(world: World, s: int, t: int, score: Score,
                labels: Counter[int]) -> tuple[float, float]:
    logits = {v: score(s, v, t) for v in world.candidates[s]}
    best = max(logits, key=logits.__getitem__)
    top = logits[best]
    z = math.log(math.fsum(math.exp(x - top) for x in logits.values()))
    loss = z + math.fsum(n * (top - logits[v]) for v, n in labels.items()) / labels.total()
    if not math.isfinite(loss) or loss < 0:
        raise ValueError("Invalid log loss")
    return loss, labels[best] / labels.total()


def average(x: np.ndarray) -> float | None:
    valid = x[~np.isnan(x)]
    return float(valid.mean()) if len(valid) else None


def evaluate(
    g: Graph, world: World, panel: Panel, score: Score,
    targets: Counter[int], switches: Sequence[tuple[int, int, int]],
) -> Evaluation:
    rows: list[dict[str, float]] = []
    starts: dict[Mission, int] = {}
    groups: dict[str, list[int]] = {
        "all": [], "seen_goal": [], "unseen_goal": [], "completed_only": [],
        "unfinished_only": [], "both": [],
    }
    for i, ((s, t), obs) in enumerate(panel.missions.items()):
        groups["all"].append(i)
        groups["seen_goal" if targets[t] else "unseen_goal"].append(i)
        group = ("both" if obs.n_completed and obs.n_unfinished else
                 "completed_only" if obs.n_completed else "unfinished_only")
        groups[group].append(i)
        d = int(g.distance[s, t])
        row: dict[str, float] = {}
        for prefix, y in (("completed", obs.completed), ("unfinished", obs.unfinished)):
            loss, hit = click_score(world, s, t, score, y) if y else (math.nan, math.nan)
            row[prefix + "_loss"] = loss
            row[prefix + "_match"] = hit
        for use_lookup in (False, True):
            r = world.rollout(s, t, d + 2, score, use_lookup)
            if r.first < 0 or (r.steps is not None and r.steps < d):
                raise ValueError("Impossible route")
            if not use_lookup:
                starts[s, t] = r.first
                row["optimal"] = float(g.distance[r.first, t] == d - 1)
            elif starts[s, t] != r.first:
                raise ValueError("Two-hop lookup changed a distant first step")
            name = "lookup_" if use_lookup else ""
            for budget in range(3):
                row[name + f"finish{budget}"] = float(r.steps is not None and r.steps <= d + budget)
            for field in ("calls", "inspected", "scored", "checks"):
                row[name + field] = float(getattr(r, field))
        rows.append(row)
    columns = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    summary = {}
    for group, ix in groups.items():
        if not ix:
            summary[group] = {"n": 0}
            continue
        means = {key: average(values[ix]) for key, values in columns.items()}
        totals = {key: int(values[ix].sum()) for key, values in columns.items()
                  if key.startswith(("finish", "lookup_finish")) or key == "optimal"}
        summary[group] = {
            "n": len(ix), "totals": totals, **means,
            **{k + "_n": int(np.isfinite(columns[k + "_loss"][ix]).sum())
               for k in ("completed", "unfinished")},
        }
    changed = both = 0
    for s, t, b in switches:
        v = starts[s, t]
        w = world.rollout(s, b, 1, score, False).first
        changed += int(v != w)
        both += int(int(g.distance[v, t]) + 1 == g.distance[s, t]
                    and int(g.distance[w, b]) + 1 == g.distance[s, b])
    if both > changed:
        raise ValueError("Optimal sets should be disjoint")
    summary["switch"] = {"n": len(switches), "changed": changed, "both_optimal": both}
    return Evaluation(summary, columns)


def paired(goals: Sequence[int], deltas: np.ndarray, seed: int, draws: int = 2000) -> dict:
    """Mission-weighted mean. Resample destination clusters, not individual clicks."""
    active = ~np.isnan(deltas)
    x = deltas[active]
    _, inverse = np.unique(np.asarray(goals)[active], return_inverse=True)
    sums = np.bincount(inverse, weights=x)
    ns = np.bincount(inverse)
    rng = np.random.Generator(np.random.PCG64(seed))
    means = []
    for start in range(0, draws, 100):
        ix = rng.integers(0, len(ns), (min(100, draws - start), len(ns)))
        means.extend(sums[ix].sum(axis=1) / ns[ix].sum(axis=1))
    lo, hi = np.quantile(means, [.025, .975])
    return {"n": len(x), "goals": len(ns), "mean": float(x.mean()),
            "low": float(lo), "high": float(hi),
            "positive": int((x > 0).sum()), "negative": int((x < 0).sum())}
