"""EXP-067. Remove observed terminal connections and test an earlier decision."""

from __future__ import annotations

import hashlib
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import BACK, INF, Archive, Graph, Mission, read_archive
from .common import git_head, record
from .evaluate import Score, World, paired
from .missions import Event, alternative_goals, panel, tie_order, training
from .pairing import SEEDS, Counts, lift, log_counts, permute
from .verify import arrival

PREREG = "c96b3244d7bc465f60538f9e762d2e7107ad1f51"
MASKS = ("page", "witness", "other", "full", "remote")


def witnesses(data: Archive, events: list[Event]) -> list[bool]:
    """Build from actions again, checking the full sequence, including repeats."""
    g = data.graph
    mask = []
    for a in data.attempts:
        if not a.completed or a.split != "train":
            continue
        s, t = a.mission
        path = [s]
        for index, v in enumerate(a.steps[1:], start=1):
            u = path[-1]
            if u == t:
                break
            if v == BACK and len(path) > 1:
                path.pop()
            elif v in g.edges[u]:
                if t not in g.edges[u] and g.split(u, t) == "train":
                    if len(mask) == len(events) or events[len(mask)] != (u, v, t):
                        raise ValueError("Altered event order")
                    mask.append(a.steps[index + 1:index + 2] == (t,) and t in g.edges[v])
                path.append(v)
            else:
                break
    if len(mask) != len(events):
        raise ValueError("Altered number of events")
    return mask


def previous_queries(data: Archive, targets: Counter[int]) -> dict[int, set[int]]:
    g = data.graph
    earlier = alternative_goals(g, list(panel(data, 0).missions), targets, 0)
    forbidden: dict[int, set[int]] = defaultdict(set)
    for s, _, t in earlier:
        forbidden[t].add(s)
    for a in data.attempts:
        if a.target >= 0:
            forbidden[a.target].update(u for u in a.steps if u >= 0)
    return forbidden


def queries(data: Archive, targets: Counter[int]) -> list[Mission]:
    g = data.graph
    forbidden = previous_queries(data, targets)
    fresh = []
    for t in sorted(targets):
        rng = np.random.Generator(np.random.PCG64(67000 + t))
        order = rng.permutation(len(g.names))
        ds = g.distance[order, t]
        for allowed in (ds == 3, ds == 4, (ds >= 5) & (ds < INF)):
            for u in order[allowed]:
                if int(u) not in forbidden[t]:
                    fresh.append((int(u), t))
                    break
    if len(set(fresh)) != len(fresh) or any(s in forbidden[t] for s, t in fresh):
        raise ValueError("Duplicate or exposed mission")
    return fresh


def partial_pairs(g: Graph, events: list[Event], keep: list[bool]) -> list[dict[int, float]]:
    """The totals and frequency denominators stay fixed even with an empty mask."""
    import math
    visits = Counter(v for _, v, _ in events)
    goals = Counter(t for _, _, t in events)
    selected = Counter((v, t) for (_, v, t), yes in zip(events, keep, strict=True) if yes)
    rows: list[dict[int, float]] = [{} for _ in g.names]
    for (v, t), k in selected.items():
        rows[v][t] = math.log1p(len(events) * k / ((1 + visits[v]) * (1 + goals[t])))
    return rows


@dataclass
class Outcomes:
    first: np.ndarray
    optimal: np.ndarray
    finish: np.ndarray
    lookup: np.ndarray
    calls: np.ndarray
    scanned: np.ndarray
    scored: np.ndarray


def run_policy(
    g: Graph, world: World, incoming: list[set[int]], outgoing: list[set[int]],
    rank: list[bytes], cases: list[Mission], guide: Score,
) -> Outcomes:
    rows = []
    for s, t in cases:
        d = int(g.distance[s, t])
        plain = world.rollout(s, t, d + 1, guide, False)
        checked = world.rollout(s, t, d + 1, guide, True)
        slow, fast, v = arrival(outgoing, incoming, rank, s, t, d + 1, guide)
        if (plain.first != v or v != checked.first or v not in world.adjacent[s]
                or slow != (plain.steps or INF) or fast != (checked.steps or INF)
                or (fast < d or slow < fast)):
            raise ValueError("Mismatched route or lookup")
        rows.append((v, int(g.distance[v, t]) == d - 1, slow <= d + 1, fast <= d + 1,
                     plain.calls, plain.inspected, plain.scored))
    return Outcomes(*np.asarray(rows, dtype=np.int64).T)


def identity_check(outcomes: dict[str, Outcomes]) -> None:
    for a, b in (("page", "witness"), ("full", "other"), ("full", "remote")):
        for key in ("first", "lookup"):
            if not np.array_equal(getattr(outcomes[a], key), getattr(outcomes[b], key)):
                raise ValueError(f"Identity failed for {key} on {a} and {b}")


def summarize(outcomes: dict[str, Outcomes], ix: np.ndarray, goals: np.ndarray) -> dict:
    n = int(ix.sum())
    if n == 0:
        return {"n": 0}
    scores = {}
    for key, outcome in outcomes.items():
        record = {k: int(getattr(outcome, k)[ix].sum())
                  for k in ("optimal", "finish", "lookup", "calls", "scanned", "scored")}
        record["changed"] = int((outcome.first[ix] != outcomes["page"].first[ix]).sum())
        for k in ("optimal", "finish", "lookup"):
            diff = getattr(outcome, k)[ix] - getattr(outcomes["page"], k)[ix]
            record[k + "_gains"] = int((diff > 0).sum())
            record[k + "_losses"] = int((diff < 0).sum())
        scores[key] = record
    return {"n": n, "targets": len(np.unique(goals[ix])), "models": scores}


def contrasts(outcomes: dict[str, Outcomes], far: np.ndarray, goals: np.ndarray) -> dict:
    deltas = {}
    for field in ("finish", "lookup", "optimal"):
        a = {k: getattr(v, field).astype(float) for k, v in outcomes.items()}
        a["permuted"] = np.mean([a[f"shuffle_{i}"] for i in SEEDS], axis=0)
        for k in ("page", "witness", "other", "remote", "permuted", "degree"):
            diff = a["full"] - a[k]
            deltas[field + "_vs_" + k] = paired(goals, diff, 6700)
            if field == "optimal" and k in ("page", "permuted"):
                deltas["far_" + field + "_vs_" + k] = paired(goals[far], diff[far], 6700)
        if field == "finish":
            interaction = a["full"] - a["witness"] - a["other"] + a["page"]
            kept = a["witness"] - a["page"]
            deltas["interaction"] = paired(goals, interaction, 6700)
            deltas["witness_vs_page"] = paired(goals, kept, 6700)
            deltas["retention_margin"] = paired(goals, kept - .75 * (a["full"] - a["page"]), 6700)
    return deltas


def decide(deltas: dict) -> dict:
    d = {k: v["mean"] for k, v in deltas.items()}
    gains = d["finish_vs_page"]
    a = gains > 0 and d["retention_margin"] >= 0
    b = min(d["lookup_vs_page"], d["lookup_vs_permuted"]) >= .03
    c = min(d["far_optimal_vs_page"], d["far_optimal_vs_permuted"]) >= .01
    outcomes = {"h67a": a, "h67b": b, "h67c": c}
    return {**outcomes, "retained": d["witness_vs_page"] / gains if gains > 0 else None,
            "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                 for k, v in outcomes.items())}


def experiment(data: Archive, minimum: int = 500) -> dict:
    g = data.graph
    events, flow = training(data)
    goals = Counter(t for _, v, t in events)
    cases = queries(data, goals)
    held_out = set(cases)
    if g.inconsistent_cells or any((s, t) in held_out for s, v, t in events):
        raise ValueError("Invalid graph or split")
    distances = np.array([g.distance[s, t] for s, t in cases])
    far = distances >= 4
    if far.sum() < minimum or len(cases) < minimum:
        raise ValueError("Insufficient distant missions")
    world = World.from_graph(g)
    incoming: list[set[int]] = [set() for _ in g.names]
    outgoing = list(map(set, g.edges))
    for u, links in enumerate(outgoing):
        for v in links:
            incoming[v].add(u)
    rank = [b""] * len(g.names)
    for i, v in enumerate(tie_order(g)):
        rank[v] = i.to_bytes(4, "big")
    witness = witnesses(data, events)
    remote = [t not in world.adjacent[v] for _, v, t in events]
    if any(a and b for a, b in zip(witness, remote, strict=True)):
        raise ValueError("Witness without a link")
    pages = log_counts(g, events)
    degrees = list(map(len, g.edges))
    outcomes = {}
    for k in (*MASKS, "degree", *(f"shuffle_{j}" for j in SEEDS)):
        score: Score
        if k == "degree":
            score = lambda u, v, t: float(degrees[v])
        elif k in MASKS:
            selection = {"page": [False] * len(events), "witness": witness,
                         "other": [not yes for yes in witness], "full": [True] * len(events),
                         "remote": remote}[k]
            weights = partial_pairs(g, events, selection)
            if k == "full" and weights != lift(g, events):
                raise ValueError("Full fit differs from EXP-065")
            score = Counts(pages, weights, 1., .5)
        else:
            score = Counts(pages, lift(g, permute(events, int(k.split("_")[1]))), 1., .5)
        outcomes[k] = run_policy(g, world, incoming, outgoing, rank, cases, score)
        print(f"{k} routes checked", flush=True)
    identity_check(outcomes)
    population = np.array([t for _, t in cases])
    groups = {"all": np.ones(len(cases), dtype=bool), "far": far, "three": distances == 3,
              "four": distances == 4, "five_plus": distances >= 5}
    diff = contrasts(outcomes, far, population)
    return {
        "training": {"flow": flow, "targets": len(goals), "events": len(events),
                     "event_sha256": hashlib.sha256(np.asarray(events, dtype="<i4").tobytes()).hexdigest(),
                     "witness": sum(witness), "other": len(events) - sum(witness),
                     "other_direct": len(events) - sum(remote) - sum(witness),
                     "remote": sum(remote)},
        "verified_identities": True,
        "mission_sha256": hashlib.sha256(np.asarray(cases, dtype="<i4").tobytes()).hexdigest(),
        "results": {k: summarize(outcomes, mask, population) for k, mask in groups.items()},
        "differences": diff, "decision": decide(diff),
    }


if __name__ == "__main__":
    code = git_head()
    start = time.monotonic()
    record("EXP-067", PREREG, code, start, experiment(read_archive()),
           Path("results/exp067_last_link.json"), seconds_limit=1800)
