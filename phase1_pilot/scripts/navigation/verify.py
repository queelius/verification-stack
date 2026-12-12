"""Cross-check EXP-064/065 without calling their policy, fit or evaluation code.

Walk the ordinary policy once. To certify a two-hop lookup, locate the earliest
time it could have stopped by intersecting two link sets on the ordinary path.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .archive import BACK, INF, Archive, Mission, read_archive

Rank = Callable[[int, int, int], float]


def verify(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Failed replication. Computed {actual}, expected {expected}")


def arrival(
    outgoing: list[set[int]], incoming: list[set[int]], order: list[bytes],
    s: int, t: int, limit: int, score: Rank,
) -> tuple[int, int, int]:
    """Return ordinary finish time, earliest feasible two-hop finish and first click."""
    slow = fast = INF
    path = [s]
    for i in range(limit):
        available = outgoing[path[-1]].difference(path)
        if not available:
            break
        if t in available:
            slow = i + 1
            fast = min(fast, slow)
            path.append(t)
            break
        if i + 2 <= limit and not available.isdisjoint(incoming[t]):
            fast = min(fast, i + 2)
        path.append(min(available, key=lambda v: (-score(path[-1], v, t), order[v])))
    if fast > slow:
        raise ValueError("Finish without a feasible approach")
    return slow, fast, path[1] if len(path) > 1 else -1


def audit(data: Archive, first: dict, paired: dict) -> None:
    g = data.graph
    outgoing = list(map(set, g.edges))
    incoming: list[set[int]] = [set() for _ in g.edges]
    for u, links in enumerate(outgoing):
        for v in links:
            incoming[v].add(u)
    order = [hashlib.sha256(x.encode()).digest() for x in g.names]

    def fold(s: int, t: int) -> int:
        raw = b"\0".join([b"wikispeedia-v1", g.names[s].encode(), g.names[t].encode()])
        return int(hashlib.sha256(raw).hexdigest(), 16) % 10

    missions: dict[Mission, Counter[int]] = defaultdict(Counter)
    misses = Counter()
    train: dict[int, list[Mission]] = defaultdict(list)
    for a in data.attempts:
        if not a.steps or min(a.steps[0], a.target) < 0:
            continue
        s, t = a.mission
        d = int(g.distance[s, t])
        split = fold(s, t)
        if split == 0 and 3 <= d < INF:
            clicks = missions[s, t]
            if a.completed and len(a.steps) > 1 and a.steps[1] in outgoing[s]:
                clicks[a.steps[1]] += 1
        if split < 3 or not a.completed:
            continue
        if 3 <= d < INF and len(a.steps) > 1 and a.steps[1] in outgoing[s]:
            misses[1 + int(g.distance[a.steps[1], t]) - d] += 1
        here, history = s, []
        for v in a.steps[1:]:
            if here == t:
                break
            if v == BACK and history:
                here = history.pop()
            elif v in outgoing[here]:
                if here not in incoming[t] and fold(here, t) >= 3:
                    train[here].append((v, t))
                history.append(here)
                here = v
            else:
                break
    main = first["results"]["finished"]["long"]
    verify(misses.total(), main["n"])
    for b in range(3):
        verify(sum(n for k, n in misses.items() if k > b), main["budget"][b]["conflicts"])
    n = sum(map(len, train.values()))
    verify(n, paired["training"]["events"])
    page = Counter((s, v) for s in train for v, _ in train[s])
    goals = Counter(t for events in train.values() for _, t in events)
    visits = Counter(v for events in train.values() for v, _ in events)
    for name, result in paired["results"].items():
        cfg = paired["validation"]["fits"].get(name)
        pairs: Counter[Mission] = Counter()
        if cfg:
            perm = np.random.default_rng(int(name.split("_")[1])) if name.startswith("shuffle") else None
            for s in sorted(train):
                vs, ts = zip(*train[s])
                labels = perm.permutation(ts) if perm is not None else ts
                pairs.update(zip(vs, labels, strict=True))

        def score(s: int, v: int, t: int, cfg=cfg, pairs=pairs) -> float:
            if cfg is None:
                return float(len(outgoing[v]))
            expected = (1 + visits[v]) * (1 + goals[t]) / n
            return (cfg["beta"] * math.log(page[s, v] + .5) +
                    cfg["weight"] * math.log(1 + pairs[v, t] / expected))

        expected = result["all"]
        verify(len(missions), expected["n"])
        totals: Counter[str] = Counter()
        losses, hits = [], []
        for (s, t), records in missions.items():
            d = int(g.distance[s, t])
            ordinary, lookup, v = arrival(outgoing, incoming, order, s, t, d + 2, score)
            for b in range(3):
                totals[f"finish{b}"] += ordinary <= d + b
                totals[f"lookup_finish{b}"] += lookup <= d + b
            totals["optimal"] += int(g.distance[v, t]) == d - 1
            if records:
                z = score(s, v, t) + math.log(sum(math.exp(score(s, u, t) - score(s, v, t)) for u in outgoing[s]))
                losses.append(sum(z - score(s, u, t) for u in records.elements()) / records.total())
                hits.append(records[v] / records.total())
        if totals != expected["totals"]:
            raise ValueError(f"Rollout mismatch for {name}")
        verify(len(losses), expected["completed_n"])
        verify(sum(losses) / len(losses), expected["completed_loss"])
        verify(sum(hits) / len(hits), expected["completed_match"])
        print(name, "ok")


if __name__ == "__main__":
    audit(read_archive(), json.loads(Path("results/exp064_navigation.json").read_text()),
          json.loads(Path("results/exp065_pairing.json").read_text()))
