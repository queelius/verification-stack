"""EXP-074. Exchange early and late decisions and price a single disagreement query."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from .archive import INF, Archive, Mission, read_archive
from .common import git_head, record
from .detours import detours
from .evaluate import World, paired
from .text import TEXT_PATH, TEXT_SHA, TEXT_URL, body_terms, make_index
from .transfer import split
from .verify import verify
from .vocabulary import features

PREREG = "9855092e1157f8145812f7391e8462a6470d16a8"
PIN = "10a045e15eaa67c1e7f1a6959260d87f7ba6e2973444d5ca222fd0c32173e98b"


def new_targets(data: Archive, per_goal: int = 24) -> tuple[list[Mission], dict]:
    g = data.graph
    seen = {path.target for path in data.attempts if path.target >= 0}
    odd = np.array([i for i, name in enumerate(g.names)
                    if hashlib.sha256(name.encode()).digest()[-1] % 2], dtype=int)
    tasks = []
    skipped = 0
    for t in range(len(g.names)):
        if t in seen:
            continue
        dist = g.distance[odd, t]
        choices = odd[(dist >= 3) & (dist < INF)]
        if len(choices) < per_goal:
            skipped += 1
            continue
        rng = np.random.Generator(np.random.PCG64(74000 + t))
        tasks.extend((s, t) for s in rng.choice(choices, per_goal, replace=False).tolist())
    if len(set(tasks)) != len(tasks) or any(t in seen for s, t in tasks):
        raise ValueError("Invalid unrecorded goals")
    return tasks, {"seen": len(seen), "skipped": skipped, "articles": len(g.names)}


@dataclass(frozen=True, slots=True)
class Probe:
    remaining: int
    same: bool
    suggested: bool
    second: bool


@dataclass(frozen=True, slots=True)
class Trip:
    first: int
    steps: int | None
    available: bool = False
    probe: Probe | None = None

    def signals(self) -> dict[str, int]:
        ok = self.steps is not None
        p = self.probe
        result = {"checked": int(p is not None), "early_slot": int(p is not None and p.remaining == 3),
                  "same": int(p is not None and p.same), "exhaustive": int(ok or self.available)}
        for key in ("suggested", "second"):
            hit = p is not None and getattr(p, key)
            result[key + "_hit"] = int(hit)
            result[key + "_rescue"] = int(hit and not ok)
            result[key] = int(ok or hit)
            if not int(ok) <= result[key] <= result["exhaustive"]:
                raise ValueError("Probe accounting failed")
        return result


def walk(world: World, s: int, t: int, d: int, early: np.ndarray, late: np.ndarray,
         rival: np.ndarray | None = None, *, cutoff: int | None = None) -> Trip:
    """Run the ordinary policy. Observe probe outcomes separately on its actual path."""
    boundary = d - 2 if cutoff is None else cutoff
    visited = {s}
    u, first = s, -1
    found, event = False, None
    for j in range(d + 1):
        if t in world.adjacent[u]:
            if j + 1 < d:
                raise ValueError("Impossible early finish")
            return Trip(first, j + 1, found, event)
        links = [v for v in world.candidates[u] if v not in visited]
        if not links:
            break
        z = early if j < boundary else late
        values = z[links]
        i = int(values.argmax())
        if j == 0:
            first = links[i]
        if rival is not None and j in (d - 2, d - 1):
            found |= any(t in world.adjacent[v] for v in links)
            if event is None:
                k = int(rival[links].argmax())
                if k != i:
                    second = max((index for index in range(len(links)) if index != i), key=values.__getitem__)
                    event = Probe(d + 1 - j, k == second, t in world.adjacent[links[k]],
                                  t in world.adjacent[links[second]])
        u = links[i]
        visited.add(u)
    return Trip(first, None, found, event)


def simulate(world: World, s: int, t: int, limit: int, guide: np.ndarray, other: np.ndarray,
             choice: str) -> tuple[bool, bool]:
    """Independently execute the query and intervene on a positive result."""
    used: set[int] = set()
    u = s
    asked = False
    while limit:
        used.add(u)
        options = sorted((v for v in world.candidates[u] if v not in used),
                         key=guide.__getitem__, reverse=True)
        if not options:
            break
        if t in options:
            return True, asked
        if limit in (2, 3) and not asked:
            rival = max((v for v in world.candidates[u] if v not in used), key=other.__getitem__)
            if rival != options[0]:
                asked = True
                candidate = options[1] if choice == "second" else rival
                if t in world.candidates[candidate]:
                    return True, asked
        u = options[0]
        limit -= 1
    return False, asked


def losses(pp: np.ndarray, fp: np.ndarray, pf: np.ndarray, ff: np.ndarray) -> dict[str, np.ndarray]:
    early, late = .5 * (pp - fp + pf - ff), .5 * (pp - pf + fp - ff)
    if not np.array_equal(early + late, pp - ff):
        raise ValueError("Unbalanced decomposition")
    return {"early": early, "late": late, "total": pp - ff,
            "early_plain": pp - fp, "early_fitted": pf - ff,
            "late_plain": pp - pf, "late_fitted": fp - ff, "interaction": pp - fp - pf + ff}


def mission(world: World, data: Archive, s: int, t: int, p: np.ndarray, f: np.ndarray,
            check: bool) -> dict[str, float]:
    d = int(data.graph.distance[s, t])
    if not 3 <= d < INF or not np.isfinite([p, f]).all():
        raise ValueError("Invalid task")
    pp, ff = walk(world, s, t, d, p, p, f), walk(world, s, t, d, f, f, p)
    fp, pf = walk(world, s, t, d, f, p), walk(world, s, t, d, p, f)
    one = fp if d == 3 else walk(world, s, t, d, f, p, cutoff=1)
    if fp.first != ff.first or pf.first != pp.first or one.first != ff.first:
        raise ValueError("Early rule mismatch")
    result: dict[str, float] = {}
    for k, trip in (("pp", pp), ("fp", fp), ("pf", pf), ("ff", ff), ("one", one)):
        result[k] = int(trip.steps is not None)
        result[k + "_shortest"] = int(trip.steps == d)
        result[k + "_optimal"] = int(data.graph.distance[trip.first, t] == d - 1)
    for k, trip, guide, rival in (("p", pp, p, f), ("f", ff, f, p)):
        signals = trip.signals()
        if check:
            for choice in ("suggested", "second"):
                y, asked = simulate(world, s, t, d + 1, guide, rival, choice)
                if y != signals[choice] or asked != signals["checked"]:
                    raise ValueError("Disagreement replay failed")
        for key, value in signals.items():
            result[k + "_" + key] = value
    return result


def evaluate(data: Archive, tasks: list[Mission], table: np.ndarray, weights: dict) -> dict:
    if not tasks:
        return {"n": 0, "goals": 0}
    world = World.from_graph(data.graph)
    rows, counts = [], Counter()
    w = np.array([weights["plain"], weights["learned"]])
    for t, group in groupby(tasks, key=lambda q: q[1]):
        p, f = w @ table[:, t, :].T
        for s, _ in group:
            rows.append(mission(world, data, s, t, p, f, len(rows) % 53 == 0))
            counts[str(int(data.graph.distance[s, t]))] += 1
    ids = [t for s, t in tasks]
    keys = list(rows[0])
    values = {k: np.array([r[k] for r in rows]) for k in keys}
    delta = losses(*(values[k] for k in ("pp", "fp", "pf", "ff")))
    for guide in ("p", "f"):
        a = values[guide + "_suggested"]
        delta[guide + "_vs_second"] = a - values[guide + "_second"]
        delta[guide + "_vs_plain"] = a - values["pp"]
        delta[guide + "_vs_base"] = a - values[guide * 2]
    for k in ("ff", "one"):
        for suffix in ("", "_shortest", "_optimal"):
            delta[k + suffix + "_vs_pp"] = values[k + suffix] - values["pp" + suffix]
    total = {key: int(z.sum()) for key, z in values.items()}
    return {"n": len(ids), "goals": len(set(ids)), "starts": len({s for s, _ in tasks}),
            "digest": hashlib.sha256(np.asarray(tasks, dtype="<i4").tobytes()).hexdigest(),
            "distance": counts, "totals": total, "checks": 4 * len(range(0, len(rows), 53)),
            "differences": {k: paired(ids, a, 7400) for k, a in delta.items()}}


def replicate(old: dict, expected: dict) -> None:
    for key in ("goals", "starts", "n"):
        verify(old[key], expected[key])
    for k, base, fields in (("pp", "plain", ("finish1", "finish0", "optimal")),
                            ("pp", "plain", ("first1", "first0", "optimal")),
                            ("ff", "learned", ("finish1", "finish0", "optimal")),
                            ("one", "learned", ("first1", "first0", "optimal"))):
        for suffix, field in zip(("", "_shortest", "_optimal"), fields, strict=True):
            verify(old["totals"][k + suffix] / old["n"], expected["scores"][base][field])
            if k != "pp":
                current = old["differences"][k + suffix + "_vs_pp"]
                for metric in ("positive", "negative", "mean"):
                    verify(current[metric], expected["differences"]["plain"][field][metric])


def decide(old: dict, new: dict) -> dict:
    def enough(q: dict) -> bool:
        return q["n"] >= 500 and q["goals"] >= 100

    def stage(q: dict) -> str:
        if not enough(q):
            return "insufficient"
        d = q["differences"]
        yes = d["total"]["mean"] >= .01 and d["late"]["mean"] >= .75 * d["total"]["mean"]
        return "met" if yes and d["late"]["low"] > 0 else "missed"

    def probe(k: str) -> str:
        if not enough(new) or new["totals"][k + "_checked"] < 100:
            return "insufficient"
        d = new["differences"]
        w = d[k + "_vs_second"]
        beats_second = w["mean"] >= .005 and w["low"] > 0
        if k == "p":
            return "met" if beats_second else "missed"
        y = d["f_vs_plain"]
        return "met" if beats_second and y["mean"] >= .01 and y["low"] > 0 else "missed"

    entry = {"h74a": stage(old), "h74b": stage(new), "h74c": probe("p"), "h74d": probe("f")}
    return {**entry, "verdict": "_".join(f"{k}_{v}".upper() for k, v in entry.items())}


def run(data: Archive, table: np.ndarray, reference: dict) -> dict:
    if data.graph.inconsistent_cells:
        raise ValueError("Invalid graph")
    tasks = split(data, list(detours(data))).missions
    old = evaluate(data, tasks, table, reference["weights"])
    replicate(old, reference["navigation"]["all"])
    print("Matched previous navigation results", flush=True)
    novel, stats = new_targets(data)
    new = evaluate(data, novel, table, reference["weights"])
    return {"coverage": stats, "replay": old, "new": new, "decision": decide(old, new)}


def main() -> None:
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/exp073_transfer.json"))
    args = parser.parse_args()
    code = git_head()
    start = time.monotonic()
    raw = args.reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Reference mismatch")
    data = read_archive()
    stats: Counter[str] = Counter()
    index = make_index(data.graph.names, body_terms(data.graph, TEXT_PATH, stats), stats)
    table, work = features(index)
    print("Indexed articles", flush=True)
    out = run(data, table, json.loads(raw))
    record("EXP-074", PREREG, code, start, {**out, "index": work, "scipy": scipy.__version__},
           Path("results/exp074_window.json"), seconds_limit=1200,
           extra_inputs={TEXT_URL: TEXT_SHA, "phase1_pilot/results/exp073_transfer.json": PIN})


if __name__ == "__main__":
    main()
