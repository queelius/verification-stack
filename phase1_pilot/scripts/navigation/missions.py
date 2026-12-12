"""Split by ordered query, retain every eligible mission and count exclusions."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .archive import BACK, INF, Archive, Graph, Mission, first_status, fold_id

Event = tuple[int, int, int]  # current page, clicked article, ultimate target


@dataclass
class Clicks:
    completed: Counter[int] = field(default_factory=Counter)
    unfinished: Counter[int] = field(default_factory=Counter)
    n_completed: int = 0
    n_unfinished: int = 0


@dataclass
class Panel:
    missions: dict[Mission, Clicks]
    flow: Counter[str]


def tie_order(g: Graph) -> list[int]:
    return sorted(range(len(g.names)), key=lambda i: hashlib.sha256(g.names[i].encode()).digest())


def panel(archive: Archive, fold: int) -> Panel:
    g = archive.graph
    cases: dict[Mission, Clicks] = defaultdict(Clicks)
    flow: Counter[str] = Counter(malformed=sum(archive.malformed.values()))
    for a in archive.attempts:
        if a.split is None:
            flow["unknown_or_empty"] += 1
            continue
        s, t = a.mission
        if fold_id(g.names[s], g.names[t]) != fold:
            flow["other_fold"] += 1
            continue
        d = int(g.distance[s, t])
        if d < 3 or d == INF:
            flow["near" if d < 3 else "unreachable"] += 1
            continue
        status = first_status(g, a)
        flow[status] += 1
        obs = cases[s, t]
        if a.completed:
            obs.n_completed += 1
            clicks = obs.completed
        else:
            obs.n_unfinished += 1
            clicks = obs.unfinished
        if status == "long":
            clicks[a.steps[1]] += 1
    if flow.total() != len(archive.attempts) + sum(archive.malformed.values()):
        raise ValueError("Lost attempts")
    return Panel(dict(sorted(cases.items())), flow)


def training(archive: Archive) -> tuple[list[Event], Counter[str]]:
    g = archive.graph
    events: list[Event] = []
    flow: Counter[str] = Counter()
    for a in archive.attempts:
        if a.split != "train" or not a.completed:
            continue
        s, t = a.mission
        stack = [s]
        flow["missions_including_repeats"] += 1
        for i, v in enumerate(a.steps[1:], 1):
            u = stack[-1]
            if u == t:
                flow["after_goal"] += len(a.steps) - i
                break
            if v == BACK and len(stack) > 1:
                stack.pop()
                flow["back"] += 1
                continue
            if v not in g.edges[u]:
                flow["stopped_invalid"] += 1
                flow["skipped_after_invalid"] += len(a.steps) - i - 1
                break
            if t in g.edges[u]:
                flow["goal_visible"] += 1
            elif g.split(u, t) != "train":
                flow["reserved_interior"] += 1
            else:
                events.append((u, v, t))
                flow["retained"] += 1
            stack.append(v)
    if any(g.split(u, t) != "train" for u, _, t in events):
        raise ValueError("Reserved query seen during fit")
    return events, flow


def alternative_goals(g: Graph, queries: list[Mission], targets: Counter[int],
                      fold: int) -> list[tuple[int, int, int]]:
    """Matched goal changes. Keep target frequency and graph distance comparable."""
    groups: dict[int, list[int]] = defaultdict(list)
    for t in tie_order(g):
        if targets[t]:
            groups[targets[t].bit_length()].append(t)
    pairs = []
    for s, t in queries:
        d = int(g.distance[s, t])
        optimal = [v for v in g.edges[s] if int(g.distance[v, t]) == d - 1]
        for b in groups[targets[t].bit_length()]:
            if b == t or g.distance[s, b] != d:
                continue
            if fold_id(g.names[s], g.names[b]) != fold:
                continue
            if all(g.distance[v, b] != d - 1 for v in optimal):
                pairs.append((s, t, b))
                break
    return pairs
