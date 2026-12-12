"""EXP-071. Isolate how exact ties and an additive preference change free choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .archive import Archive, read_archive
from .circulation import select
from .common import git_head, record
from .embeddings import (
    Job,
    PanelData,
    ScoreArrays,
    candidate_scores,
    contrast,
    execute,
    prepare_panel,
    summarize,
)
from .learn import Config, Fit, normalized
from .margins import SEEDS, SOURCES, cached_tasks, corpora
from .missions import training
from .openings import Problem, digest, splits
from .pairing import Counts, lift, log_counts
from .text import jaccard

PREREG = "0cbee6281af013ea317abe91d065845d89b55ec2"
PIN = "aa917e8de23d2eda08c603de75181abe9644a46327610a5c36b9eb754d285660"
EVEN = "fd66de5eb8c5ac33fbf75b74b19924aa6d5867e1fcd084e47c87f00f56fd4b0a"
GRID = np.array([0.] + [2. ** k for k in range(-12, 2)])
DIAGNOSTICS = ("top_tie", "missing_goal", "from_missing", "from_present", "max_drift")


def random_priority(p: Problem, x: set[int], y: set[int]) -> tuple[float, float, float, float]:
    """Two success probabilities, both right and changed, under one shared random order."""
    if not x or not y or p.left & p.right:
        raise ValueError("Missing leaders or overlapping optima")
    a = len(x & p.left) / len(x)
    b = len(y & p.right) / len(y)
    size = len(x | y)
    both = (len((x - y) & p.left) * b + len((y - x) & p.right) * a) / size
    changed = 1. - len(x & y) / size
    if both > min(a, b, changed) + 1e-12:
        raise ValueError("Invalid joint expectation")
    return a, b, both, changed


def curve(panel: PanelData, scores: np.ndarray) -> np.ndarray:
    totals = np.zeros(len(GRID), dtype=np.int64)
    for p, lo, hi in zip(panel.problems, panel.offsets[:-1], panel.offsets[1:], strict=True):
        degrees = np.asarray(p.degree)
        order = np.argsort(-degrees, kind="stable")
        bias = np.log1p(degrees[order])
        values = scores[lo:hi][order][None, :, :] + GRID[:, None, None] * bias[None, :, None]
        winner = order[values.argmax(axis=1)]
        for goal, optimal in enumerate((p.left, p.right)):
            totals += np.isin(winner[:, goal], list(optimal))
    return totals / (2 * len(panel.tasks))


def examine(p: Problem, scores: np.ndarray, weight: float,
            missing: tuple[bool, bool]) -> tuple[np.ndarray, ...]:
    z = scores.astype(np.float64)
    original = p.score(z.tolist(), True)
    tuned = z + weight * np.log1p(p.degree)[:, None]
    drift = np.ptp((tuned[:, 0] - tuned[:, 1]) - (z[:, 0] - z[:, 1]))
    adjusted = p.score(tuned.tolist(), True)
    if drift > 1e-10 or abs(original[0] - adjusted[0]) > 1e-10:
        raise ValueError("Goal assignment changed")
    leaders = [set(np.flatnonzero(v == v.max()).tolist()) for v in z.T]
    a, b, both, changed = random_priority(p, *leaders)
    lottery = np.array([original[0], original[1], .5 * (a + b), both, changed])
    increase = [0., 0.]
    for j, optimal in enumerate((p.left, p.right)):
        if missing[j] and len(leaders[j]) != len(p.links):
            raise ValueError("Missing goal must tie every action")
        winner = max(leaders[j], key=lambda k: (p.degree[k], -k))
        increase[int(missing[j])] += .5 * (float(winner in optimal) - (a, b)[j])
    if abs(sum(increase) - (original[2] - lottery[2])) > 1e-10:
        raise ValueError("Top-tie accounting failed")
    stats = np.array([.5 * sum(len(v) > 1 for v in leaders), .5 * sum(missing),
                      increase[1], increase[0], drift])
    return original, lottery, adjusted, stats


def policies(panels: dict[str, PanelData], scores: ScoreArrays, absent: np.ndarray) -> ScoreArrays:
    validation = curve(panels["even"], scores["even"])
    weight = float(GRID[np.argmax(validation)])
    test = panels["fresh"]
    rows = [examine(p, scores["fresh"][lo:hi], weight, (bool(absent[a]), bool(absent[b])))
            for p, (_, a, b), lo, hi in zip(test.problems, test.tasks, test.offsets[:-1],
                                             test.offsets[1:], strict=True)]
    raw, lottery, adjusted, stats = (np.stack(x) for x in zip(*rows, strict=True))
    return {"original": raw, "lottery": lottery, "adjusted": adjusted, "stats": stats,
            "validation": validation}


def learned(panels: dict[str, PanelData], fit: Fit) -> ScoreArrays:
    unit = normalized(fit.source)
    scores = {k: candidate_scores(panel, unit, unit) for k, panel in panels.items()}
    return policies(panels, scores, ~unit.any(axis=1))


def measure(column: np.ndarray) -> dict:
    if not np.isfinite(column).all():
        raise ValueError("Nonfinite diagnostic")
    means = column.mean(axis=0)
    means[-1] = column[:, -1].max()
    return dict(zip(DIAGNOSTICS, means.tolist(), strict=True))


def report(data: ScoreArrays) -> dict:
    return {**{k: summarize(data[k]) for k in ("original", "lottery", "adjusted")},
            "diagnostics": measure(data["stats"]),
            "selected": float(GRID[np.argmax(data["validation"])]),
            "curve": data["validation"].tolist()}


def decisions(diff: dict) -> dict:
    gain = diff["raw_original"]["single"]["mean"]
    reduction = diff["reduction"]
    values = {
        "h71a": gain > 0 and reduction >= .5 * gain,
        "h71b": reduction > 0 and diff["missing_part"] >= .8 * reduction,
        "h71c": (diff["links_adjustment"]["single"]["mean"] >= .01 and
                 diff["links_vs_degree"]["single"]["mean"] >= .01),
        "h71d": (diff["overlap_adjustment"]["single"]["mean"] >= .02 and
                 diff["overlap_vs_degree"]["single"]["mean"] >= .04),
    }
    return {**values, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                           for k, v in values.items())}


def audit(job: Job, overlap_scores: ScoreArrays, reference: dict) -> dict:
    per_run, pooled, by_rule = {}, {}, {}
    max_loss_error = max_metric_error = 0.
    for source in (*SOURCES, "overlap"):
        runs = []
        if source == "overlap":
            runs.append(overlap_scores)
            per_run[source] = report(overlap_scores)
        else:
            for seed in SEEDS:
                name = f"{seed}_{source}"
                with np.load(job.checkpoint / (name + ".npz"), allow_pickle=False) as f:
                    info = json.loads(str(f["info"]))
                    data = {k: f[k] for k in f.files if k != "info"}
                earlier = reference["training"][name]
                if info["sha256"] != earlier["sha256"] or len(info["loss"]) != len(earlier["loss"]):
                    raise ValueError("Changed observation pairs")
                scores = report(data)
                max_loss_error = max(max_loss_error, float(np.max(np.abs(np.subtract(info["loss"], earlier["loss"])))))
                errors = [abs(v - earlier["scores"]["fresh_cosine"][k]) for k, v in scores["original"].items()]
                max_metric_error = max(max_metric_error, *errors)
                if max_loss_error > 1e-6 or max_metric_error > 1e-10:
                    raise ValueError("Replay changed training or choices")
                per_run[name] = scores
                runs.append(data)
        val = {k: np.stack([z[k] for z in runs]) for k in ("original", "lottery", "adjusted", "stats")}
        by_rule[source] = val
        avg = {k: summarize(val[k].mean(axis=0)) for k in ("original", "lottery", "adjusted")}
        stats = measure(val["stats"].reshape(-1, len(DIAGNOSTICS)))
        pooled[source] = {**avg, "diagnostics": stats,
                          "weights": [float(GRID[np.argmax(z["validation"])]) for z in runs]}
    diff = {}
    for prefix, a, b in (("raw", "raw_clicks", "raw_links"), ("matched", "clicks", "links")):
        for variant in ("original", "lottery"):
            diff[f"{prefix}_{variant}"] = contrast(by_rule[a][variant], by_rule[b][variant], 7100)
    diff["reduction"] = diff["raw_original"]["single"]["mean"] - diff["raw_lottery"]["single"]["mean"]
    diff["missing_part"] = (pooled["raw_clicks"]["diagnostics"]["from_missing"]
                            - pooled["raw_links"]["diagnostics"]["from_missing"])
    degree = job.panels["fresh"].references["degree"]
    for name, val in by_rule.items():
        diff[name + "_adjustment"] = contrast(val["adjusted"], val["original"], 7100)
        diff[name + "_vs_degree"] = contrast(val["adjusted"], degree, 7100)
    return {
        "grid": GRID.tolist(), "replay": {"max_loss_error": max_loss_error,
                                           "max_metric_error": max_metric_error, "models": len(per_run) - 1},
        "panels": {k: {"n": len(p.tasks), "digest": digest(p.tasks)} for k, p in job.panels.items()},
        "results": pooled, "fits": per_run, "differences": diff, "decision": decisions(diff),
    }


def run(data: Archive, folder: Path, workers: int, reference: dict) -> dict:
    g = data.graph
    events, _ = training(data)
    if g.inconsistent_cells:
        raise ValueError("Graph inconsistency")
    clicks = np.array([(v, t) for _, v, t in events], dtype=np.int64)
    links = np.array([(s, v) for s, row in enumerate(g.edges) for v in row], dtype=np.int64)
    match = select(clicks, links, len(g.names))
    if match.summary != reference["matching"]:
        raise ValueError("Circulation changed")
    _, cases = cached_tasks(data, events, folder)
    for key, tasks in cases.items():
        if digest(tasks) != reference["results"][key]["digest"]:
            raise ValueError("Odd starts changed")
    del cases["replay"]
    print("Verified odd tasks and circulation", flush=True)
    cache = folder / "even.json"
    if cache.exists():
        cases["even"] = [tuple(t) for t in json.loads(cache.read_text())]
    else:
        cases["even"] = splits(data, events, 0)[1]["far"]
        tmp = cache.with_suffix(".partial")
        tmp.write_text(json.dumps(cases["even"]))
        os.replace(tmp, cache)
    if digest(cases["even"]) != EVEN or {s for s, _, _ in cases["fresh"]} & {s for s, _, _ in cases["even"]}:
        raise ValueError("Invalid validation panel")
    fit = Counts(log_counts(g, events), lift(g, events), 1., .5)
    panels = {k: prepare_panel(data, rows, fit) for k, rows in cases.items()}
    datasets = {f"{seed}_{name}": x for seed in SEEDS
                for name, x in corpora(clicks, links, match, seed).items()}
    job = Job(len(g.names), np.asarray(events), links, panels, folder, Config(keep_final=True),
              datasets, learned)
    adj = list(map(set, g.edges))
    values = {k: np.array([(jaccard(adj[v], adj[a]), jaccard(adj[v], adj[b]))
                           for v, a, b in zip(p.links, p.left, p.right, strict=True)])
              for k, p in panels.items()}
    overlap = policies(panels, values, np.zeros(len(g.names), dtype=bool))
    if not np.array_equal(overlap["original"], panels["fresh"].references["links"]):
        raise ValueError("Overlap scores failed to replicate")
    print("Validation and direct overlap checked", flush=True)
    execute(job, workers, SEEDS, SOURCES)
    return audit(job, overlap, reference)


def main() -> None:
    import ortools
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--reference", type=Path, default=Path("results/exp070_margins.json"))
    args = parser.parse_args()
    code = git_head()
    start = time.monotonic()
    raw = args.reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Reference mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(os.environ.get("CLAB_CHECKPOINT_DIR", tmp)) / ("nav071-" + code[:12])
        directory.mkdir(parents=True, exist_ok=True)
        out = run(read_archive(), directory, args.workers, json.loads(raw))
        elapsed = time.monotonic() - start
        out.update({"hardware": f"{args.workers} CPU cores / {os.uname().machine}",
                    "workers": args.workers, "torch": torch.__version__, "ortools": ortools.__version__,
                    "compute_hours": elapsed * args.workers / 3600})
        record("EXP-071", PREREG, code, start, out, Path("results/exp071_fallback.json"),
               seconds_limit=9000 / args.workers, extra_inputs={"phase1_pilot/results/exp070_margins.json": PIN})
        for seed in SEEDS:
            for source in SOURCES:
                for suffix in ("npz", "pt", "tmp", "partial"):
                    (directory / f"{seed}_{source}.{suffix}").unlink(missing_ok=True)
        for name in ("prior", "new", "even"):
            (directory / f"{name}.json").unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()


if __name__ == "__main__":
    main()
