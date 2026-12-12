"""EXP-073. Train solely on failed detours, then try to finish new journeys."""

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

from .archive import INF, Archive, Graph, Mission, read_archive
from .common import git_head, record
from .detours import Detour, audit, detours
from .evaluate import World, paired
from .text import TEXT_PATH, TEXT_SHA, TEXT_URL, TextIndex, body_terms, make_index
from .vocabulary import RIDGE, SEED, Design, design, features, train

PREREG = "f366cddbedc92f8ae8fc5bc8796720ea932f459c"
PIN = "04d37efe8d88c6f3173db24af7089f1ee57cb3364dfe0956e30c867208de4fa2"
ENDPOINTS = ("optimal", "finish0", "finish1", "first0", "first1")
MEASURES = (*ENDPOINTS, "top_tie", "scored", "first_scored")
BASES = ("degree", "plain", "scalar", "blind", "shuffled")


@dataclass(frozen=True)
class Sample:
    training: list[Detour]
    held: list[Detour]
    missions: list[Mission]
    stats: dict[str, int]


def split(data: Archive, items: list[Detour]) -> Sample:
    g = data.graph
    parity = [hashlib.sha256(s.encode()).digest()[-1] % 2 for s in g.names]
    training = [r for r in items if r.unfinished and not parity[r.s]]
    held = [r for r in items if r.unfinished and parity[r.s]]
    used = {t for r in training for t in (r.t, r.u)}
    odd = {(s, t) for row in data.attempts if row.split is not None for s, t in (row.mission,)
           if parity[s] and 3 <= g.distance[s, t] < INF}
    tasks = sorted(((s, t) for s, t in odd if t not in used), key=lambda q: (q[1], q[0]))
    if {r.s for r in training} & ({s for s, t in tasks} | {r.s for r in held}) or (
            used & {t for s, t in tasks}):
        raise ValueError("Fit and evaluation overlap")
    return Sample(training, held, tasks, {"training_goals": len(used), "eligible_odd_missions": len(odd),
                                         "missions_excluded": len(odd) - len(tasks)})


def interval(ids: list[int], values: np.ndarray, *, starts: bool = False) -> dict:
    result = paired(ids, values, SEED)
    if starts:
        result["starts"] = result.pop("goals")
    return result


def assignment(data: Design, weights: dict[str, np.ndarray]) -> dict:
    metrics, losses = {}, {}
    for key, w in weights.items():
        z = data.x @ w
        acc = np.where(np.abs(z) <= 1e-12, .5, z > 0)
        losses[key] = data.average(np.logaddexp(0., -z))
        metrics[key] = {"match": float(data.weight @ acc), "loss": float(losses[key].mean())}
    keys = [k for k in weights if k.startswith("shuffle_")]
    if not np.isclose(np.mean([metrics[k]["match"] for k in keys]), .5, atol=1e-12, rtol=0.):
        raise ValueError("Unbalanced randomization")
    diffs = {k: interval(data.starts.tolist(), a - losses["learned"], starts=True)
             for k, a in (("chance", np.log(2.)), ("scalar", losses["scalar"]), ("plain", losses["plain"]),
                          ("shuffled", np.mean([losses[j] for j in keys], axis=0)))}
    return {"starts": len(data.starts), "pairs": data.count, "rows": len(data.x),
            "scores": metrics, "loss_reductions": diffs}


@dataclass(frozen=True, slots=True)
class Trial:
    move: int
    finish: int
    scored: int
    tied: bool


def route(world: World, s: int, t: int, limit: int, scores: np.ndarray,
          continue_with: np.ndarray | None = None) -> Trial:
    """No access to distances or any adjacency except the current page."""
    visited = {s}
    u, first, count, tied = s, -1, 0, False
    for turn in range(1, limit + 1):
        if t in world.adjacent[u]:
            return Trial(t if turn == 1 else first, turn, count, tied)
        options = [v for v in world.candidates[u] if v not in visited]
        if not options:
            break
        z = scores if turn == 1 or continue_with is None else continue_with
        available = z[options]
        best = int(available.argmax())
        count += len(options)
        u = options[best]
        if turn == 1:
            first, tied = u, np.count_nonzero(available == available[best]) > 1
        visited.add(u)
    return Trial(first, limit + 1, count, tied)


def verify_route(world: World, s: int, t: int, limit: int,
                 scores: np.ndarray, rest: np.ndarray, trial: Trial) -> None:
    v = world.rollout(s, t, limit, lambda a, b, goal: float((scores if a == s else rest)[b]), False)
    if (v.first, v.steps or limit + 1, v.scored) != (trial.move, trial.finish, trial.scored):
        raise ValueError("Rollout does not reproduce")


def outcomes(g: Graph, table: np.ndarray, missions: list[Mission],
             weights: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    world = World.from_graph(g)
    rules = [*weights, "degree", "blind"]
    parameters = np.stack(list(weights.values()))
    degree = np.array(list(map(len, g.edges)), dtype=float)
    zero = np.zeros_like(degree)
    results = {k: np.empty((len(missions), len(MEASURES))) for k in rules}
    checks = 0
    for t, group in groupby(enumerate(missions), key=lambda item: item[1][1]):
        # Index the candidate rows and the destination column for every rule.
        logits = parameters @ table[:, t, :].T
        if not np.isfinite(logits).all():
            raise ValueError("Invalid scores")
        by_rule = {**dict(zip(weights, logits, strict=True)), "degree": degree, "blind": zero}
        plain = by_rule["plain"]
        for i, (s, _) in group:
            d = int(g.distance[s, t])
            cache: dict[int, Trial] = {}
            for k, z in by_rule.items():
                full = route(world, s, t, d + 1, z)
                if full.move not in cache:
                    cache[full.move] = route(world, s, t, d + 1, z, plain)
                first = cache[full.move]
                if i % 101 == 0:
                    verify_route(world, s, t, d + 1, z, z, full)
                    verify_route(world, s, t, d + 1, z, plain, first)
                    checks += 2
                optimal = full.move >= 0 and int(g.distance[full.move, t]) == d - 1
                fastest = min(full.finish, first.finish)
                if not 3 <= d < INF or fastest < d or (fastest == d and not optimal):
                    raise ValueError("Impossible result")
                results[k][i] = (optimal, full.finish == d, full.finish <= d + 1,
                                 first.finish == d, first.finish <= d + 1, full.tied,
                                 full.scored, first.scored)
    if not np.array_equal(results["plain"][:, [1, 2, 6]], results["plain"][:, [3, 4, 7]]):
        raise ValueError("Continuation changed the plain rule")
    return results, checks


def panel(tasks: list[Mission], outcomes: dict[str, np.ndarray], indices: np.ndarray) -> dict:
    if not len(indices):
        return {"n": 0, "goals": 0, "starts": 0}
    arrays = {k: x[indices] for k, x in outcomes.items()}
    arrays["shuffled"] = np.mean([v for k, v in arrays.items() if k.startswith("shuffle_")], axis=0)
    ids = [tasks[i][1] for i in indices]
    scores = {k: dict(zip(MEASURES, z.mean(axis=0).tolist(), strict=True)) for k, z in arrays.items()}
    diffs = {}
    for k in BASES:
        gap = arrays["learned"] - arrays[k]
        diffs[k] = {name: interval(ids, gap[:, j]) for j, name in enumerate(ENDPOINTS)}
    return {"n": len(ids), "goals": len(set(ids)), "starts": len({tasks[i][0] for i in indices}),
            "scores": scores, "differences": diffs}


def decide(training: dict, held: dict, navigation: dict) -> dict:
    def result(sufficient: bool, *z: tuple[dict, float]) -> str:
        if not sufficient:
            return "insufficient"
        return "met" if all(r["mean"] >= lower and r["low"] > 0. for r, lower in z) else "missed"

    trained = training.get("starts", 0) >= 100
    orientation = trained and held.get("starts", 0) >= 100
    nav = trained and navigation["n"] >= 500 and navigation["goals"] >= 100
    diffs = navigation.get("differences", {})
    def gain(k: str, metric: str, minimum: float) -> tuple[dict, float]:
        return diffs.get(k, {}).get(metric, {}), minimum
    answers = {"h73a": result(orientation, (held.get("loss_reductions", {}).get("chance", {}), .02)),
               "h73b": result(nav, gain("shuffled", "finish1", .03)),
               "h73c": result(nav, gain("plain", "finish1", .01), gain("degree", "finish1", .01)),
               "h73d": result(nav, gain("degree", "optimal", .02), gain("degree", "first1", .005))}
    return {**answers, "verdict": "_".join(f"{k}_{v}".upper() for k, v in answers.items())}


def experiment(data: Archive, idx: TextIndex, reference: dict) -> dict:
    if data.graph.inconsistent_cells:
        raise ValueError("Invalid graph")
    items = list(detours(data))
    checked = audit(items, idx, reference)
    print("Verified detour panels", checked, flush=True)
    sample = split(data, items)
    if not sample.training or not sample.held or not sample.missions:
        return {"sample": sample.stats, "audited": checked, "decision": {"verdict": "INSUFFICIENT"}}
    start = time.monotonic()
    table, stats = features(idx)
    tested = {(a, b) for r in items for a in (r.a, r.b) for b in (r.t, r.u)}
    max_error = max(abs(table[v, t].sum() - idx.score(v, t)[1]) for v, t in tested)
    if max_error > 1e-10:
        raise ValueError("Masking changed")
    stats.update({"mask_error": float(max_error), "mask_checks": len(tested),
                  "build_and_check_seconds": time.monotonic() - start})
    print("Checked masked features", flush=True)
    start = time.monotonic()
    fitted = design(sample.training, table)
    weights, fits = train(fitted)
    elapsed = time.monotonic() - start
    training = assignment(fitted, weights)
    held = assignment(design(sample.held, table), weights)
    print("Fitted and checked orientations", flush=True)
    scores, validations = outcomes(data.graph, table, sample.missions, weights)
    all_tasks = panel(sample.missions, scores, np.arange(len(sample.missions)))
    far = panel(sample.missions, scores, np.flatnonzero([data.graph.distance[s, t] >= 4
                                                       for s, t in sample.missions]))
    return {"sample": sample.stats, "index": {**idx.stats, **stats}, "audited": checked,
            "training": training, "held": held, "fits": fits, "fit_seconds": elapsed, "ridge": RIDGE,
            "weights": {k: w.tolist() for k, w in weights.items()}, "rollout_checks": validations,
            "navigation": {"all": all_tasks, "far": far}, "decision": decide(training, held, all_tasks)}


def main() -> None:
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/exp072_intent.json"))
    args = parser.parse_args()
    code = git_head()
    before = time.monotonic()
    raw = args.reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Reference mismatch")
    data = read_archive()
    stats: Counter[str] = Counter()
    idx = make_index(data.graph.names, body_terms(data.graph, TEXT_PATH, stats), stats)
    print("Indexed article text", flush=True)
    result = experiment(data, idx, json.loads(raw)["results"])
    record("EXP-073", PREREG, code, before, {**result, "scipy": scipy.__version__},
           Path("results/exp073_transfer.json"), seconds_limit=1500,
           extra_inputs={TEXT_URL: TEXT_SHA, "phase1_pilot/results/exp072_intent.json": PIN})


if __name__ == "__main__":
    main()
