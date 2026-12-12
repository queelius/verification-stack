"""EXP-065. Train a goal-conditioned count model with within-page placebos."""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import Archive, Graph, Mission, read_archive
from .common import git_head, record
from .evaluate import Score, World, click_score, evaluate, paired
from .missions import Event, Panel, alternative_goals, panel, training

PREREG = "e3a29068b016481b4c4f34908013e43260dedfa7"
WEIGHTS = (0.0, .125, .25, .5, 1., 2., 4.)
SEEDS = tuple(range(101, 106))


def permute(events: list[Event], seed: int) -> list[Event]:
    rng = np.random.Generator(np.random.PCG64(seed))
    groups: dict[int, list[int]] = defaultdict(list)
    for i, (u, _, _) in enumerate(events):
        groups[u].append(i)
    result = events[:]
    for u, indices in sorted(groups.items()):
        targets = [events[i][2] for i in indices]
        rng.shuffle(targets)
        for i, t in zip(indices, targets, strict=True):
            result[i] = (u, events[i][1], t)
    if (Counter((s, t) for s, _, t in events) != Counter((s, t) for s, _, t in result) or
            any(a[:2] != b[:2] for a, b in zip(events, result, strict=True))):
        raise ValueError("Permutation changed margins")
    return result


def log_counts(g: Graph, events: list[Event]) -> list[dict[int, float]]:
    counts = Counter((s, v) for s, v, _ in events)
    return [{v: math.log(counts[s, v] + .5) for v in row}
            for s, row in enumerate(g.edges)]


def lift(g: Graph, events: list[Event]) -> list[dict[int, float]]:
    vals: list[dict[int, float]] = [{} for _ in g.names]
    visits = Counter(v for _, v, _ in events)
    goals = Counter(t for _, _, t in events)
    for (v, t), n in Counter((v, t) for _, v, t in events).items():
        vals[v][t] = math.log1p(len(events) * n / ((visits[v] + 1) * (goals[t] + 1)))
    return vals


@dataclass
class Counts:
    pages: list[dict[int, float]]
    pairs: list[dict[int, float]]
    beta: float
    weight: float

    def __call__(self, s: int, v: int, t: int) -> float:
        return self.beta * self.pages[s][v] + self.weight * self.pairs[v].get(t, 0.)


def dev_loss(world: World, dev: Panel, score: Score) -> float:
    losses = [click_score(world, s, t, score, obs.completed)[0]
              for (s, t), obs in dev.missions.items() if obs.completed]
    return math.fsum(losses) / len(losses)


def choose_weight(world: World, dev: Panel, model: Counts, grid: tuple[float, ...],
                  *, choose_beta: bool = False) -> list[dict]:
    field = "beta" if choose_beta else "weight"
    curve = []
    for z in grid:
        setattr(model, field, z)
        curve.append({"value": z, "loss": dev_loss(world, dev, model)})
    best = min(curve, key=lambda m: (m["loss"], m["value"]))
    setattr(model, field, best["value"])
    return curve


def compare(queries: list[Mission], arrays: dict[str, dict[str, np.ndarray]]) -> dict:
    goals = [t for s, t in queries]
    result = {}
    for name in ("page", "permuted", "degree"):
        refs = [f"shuffle_{i}" for i in SEEDS] if name == "permuted" else [name]
        report = {}
        for key in ("completed_loss", "completed_match", "optimal", "finish0", "finish1",
                    "finish2", "lookup_finish0", "lookup_finish1", "lookup_finish2"):
            base = np.mean([arrays[c][key] for c in refs], axis=0)
            delta = arrays["paired"][key] - base
            if key.endswith("loss"):
                delta = -delta
            report[key] = paired(goals, delta, 6500)
        result[name] = report
    return result


def decide(diffs: dict) -> dict:
    controls = [diffs[x] for x in ("page", "permuted")]
    a = all(r["completed_loss"]["mean"] >= .02 for r in controls)
    b = all(r["finish1"]["mean"] >= .03 for r in controls)
    gain = controls[0]["finish1"]["mean"]
    c = gain > 0 and 2 * controls[0]["lookup_finish1"]["mean"] >= gain
    outcomes = {"h65a": a, "h65b": b, "h65c": c}
    return {**outcomes, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                             for k, v in outcomes.items())}


def experiment(data: Archive) -> dict:
    g = data.graph
    if g.inconsistent_cells:
        raise ValueError("Bad graph")
    events, flow = training(data)
    dev, test = panel(data, 2), panel(data, 0)
    queries = list(test.missions)
    n = sum(bool(c.completed) for c in test.missions.values())
    if len(queries) < 500 or n < 300:
        raise ValueError("Insufficient sample")
    targets = Counter(t for s, v, t in events)
    world = World.from_graph(g)
    switches = alternative_goals(g, queries, targets, 0)
    pages = log_counts(g, events)
    pairs = lift(g, events)
    page = Counts(pages, pairs, 1., 0.)
    curve = choose_weight(world, dev, page, (.25, .5, 1., 2.), choose_beta=True)
    fits = {"page": {"beta": page.beta, "weight": 0., "curve": curve}}
    stats, arrays = {}, {}

    def run(name: str, score: Score) -> None:
        result = evaluate(g, world, test, score, targets, switches)
        stats[name] = result.summary
        arrays[name] = result.outcomes

    run("page", page)
    degrees = [float(len(row)) for row in g.edges]
    run("degree", lambda s, v, t: degrees[v])
    for seed in (None, *SEEDS):
        name = "paired" if seed is None else f"shuffle_{seed}"
        samples = events if seed is None else permute(events, seed)
        model = Counts(pages, pairs if seed is None else lift(g, samples), page.beta, 0.)
        curve = choose_weight(world, dev, model, WEIGHTS)
        fits[name] = {
            "beta": page.beta, "weight": model.weight, "curve": curve,
            "nonzero_pairs": sum(map(len, model.pairs)),
            "goals_changed": sum(a[2] != b[2] for a, b in zip(events, samples, strict=True)),
        }
        run(name, model)
    for blind in ("page", "degree"):
        if stats[blind]["switch"]["changed"]:
            raise ValueError("Goal-blind control responded to alternative")
    diffs = compare(queries, arrays)
    return {
        "flow": {"train": flow, "validation": dev.flow, "test": test.flow},
        "training": {"events": len(events), "targets": len(targets),
                     "link_slots": sum(map(len, pages)), "pair_slots": len(g.names) ** 2},
        "validation": {"n": sum(bool(c.completed) for c in dev.missions.values()), "fits": fits},
        "results": stats, "differences": diffs, "decision": decide(diffs),
    }


if __name__ == "__main__":
    code = git_head()
    start = time.monotonic()
    record("EXP-065", PREREG, code, start, experiment(read_archive()),
           Path("results/exp065_pairing.json"), seconds_limit=1800)
