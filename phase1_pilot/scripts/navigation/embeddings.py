"""EXP-069. Matched representation learning. Worker outputs contain only scores and diagnostics."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .archive import Archive, read_archive
from .common import git_head, record
from .evaluate import World, paired
from .learn import SEEDS, SOURCES, Config, Fit, normalized, pair_stats, sample, train
from .missions import training
from .openings import METRICS, Problem, Task, digest, splits
from .pairing import Counts, lift, log_counts
from .text import jaccard

PREREG = "7c9ce243bb289af9c51a07153d3954286c365bf0"
READS = ("cosine", "logit")
ScoreArrays = dict[str, np.ndarray]
_STOP = False


@dataclass
class PanelData:
    tasks: list[Task]
    problems: list[Problem]
    links: np.ndarray
    left: np.ndarray
    right: np.ndarray
    offsets: np.ndarray
    references: ScoreArrays


@dataclass
class Job:
    size: int
    events: np.ndarray
    edges: np.ndarray
    panels: dict[str, PanelData]
    checkpoint: Path
    config: Config
    corpora: dict[str, np.ndarray] | None = None
    evaluator: Callable[[dict[str, PanelData], Fit], ScoreArrays] | None = None


def prepare_panel(archive: Archive, cases: list[Task], fit: Counts) -> PanelData:
    g = archive.graph
    world = World.from_graph(g)
    problems = [Problem.build(g, world, p) for p in cases]
    widths = [len(p.links) for p in problems]
    links = np.array([v for p in problems for v in p.links], dtype=int)
    left = np.repeat(np.array([t for _, t, _ in cases], dtype=int), widths)
    right = np.repeat(np.array([t for _, _, t in cases], dtype=int), widths)
    rows: dict[str, list[np.ndarray]] = {"degree": [], "paired": [], "links": []}
    for (s, a, b), p in zip(cases, problems, strict=True):
        rows["degree"].append(p.score([(d, d) for d in p.degree]))
        rows["paired"].append(p.score([(fit(s, v, a), fit(s, v, b)) for v in p.links]))
        adj = world.adjacent
        rows["links"].append(p.score([(jaccard(adj[v], adj[a]), jaccard(adj[v], adj[b]))
                                      for v in p.links], True))
    refs = {k: np.asarray(r, dtype=float).reshape(-1, len(METRICS)) for k, r in rows.items()}
    return PanelData(cases, problems, links, left, right, np.cumsum([0, *widths]), refs)


def candidate_scores(panel: PanelData, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    x = u[panel.links]
    return np.stack([np.einsum("ij,ij->i", x, v[t]) for t in (panel.left, panel.right)], axis=1)


def evaluate_vectors(panel: PanelData, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    scores = candidate_scores(panel, u, v)
    rows = [problem.score(scores[start:stop].tolist(), True)
            for problem, start, stop in zip(panel.problems, panel.offsets[:-1], panel.offsets[1:], strict=True)]
    return np.asarray(rows, dtype=float).reshape(-1, len(METRICS))


def evaluate_fit(panels: dict[str, PanelData], fit: Fit) -> ScoreArrays:
    unit = normalized(fit.source)
    out = {}
    for k, panel in panels.items():
        out[k + "_cosine"] = evaluate_vectors(panel, unit, unit)
        out[k + "_logit"] = evaluate_vectors(panel, fit.source, fit.context)
    return out


def stop_request(signum: int, frame: object) -> None:
    global _STOP
    _STOP = True


_JOB: Job | None = None


def worker_ready(job: Job, event) -> None:
    global _JOB, _EVENT
    _JOB = job
    _EVENT = event
    torch.set_num_threads(1)
    signal.signal(signal.SIGTERM, stop_request)


def fit_one(key: tuple[int, str]) -> str:
    if _JOB is None:
        raise RuntimeError("Missing panel")
    job = _JOB
    seed, source = key
    name = f"{seed}_{source}"
    saved = job.checkpoint / (name + ".npz")
    partial = saved.with_suffix(".pt")

    def stopping() -> bool:
        return _STOP or _EVENT.is_set()

    if saved.is_file():
        return name
    if stopping():
        return "stopped"
    pairs = (sample(job.events, job.edges, seed, source, job.config.batch)
             if job.corpora is None else job.corpora[name])
    info = pair_stats(pairs)
    started = time.monotonic()
    try:
        fit = train(pairs, job.size, seed, job.config, partial, stopping)
    except InterruptedError:
        return "stopped"
    info["fit_seconds"] = time.monotonic() - started
    info["loss"] = fit.history
    arrays = (job.evaluator or evaluate_fit)(job.panels, fit)
    tmp = saved.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, info=json.dumps(info), **arrays)
    os.replace(tmp, saved)
    partial.unlink(missing_ok=True)
    return name


def summarize(array: np.ndarray) -> dict:
    if array.ndim != 2 or array.shape[1] != len(METRICS) or not np.isfinite(array).all():
        raise ValueError("Invalid scores")
    return dict(zip(METRICS, array.mean(axis=0).tolist(), strict=True)) if len(array) else {}


def contrast(left: np.ndarray, right: np.ndarray, seed: int = 6900) -> dict:
    # Shapes [seed, start, score]. A reference without a seed axis broadcasts.
    result = {}
    for key in ("match", "single", "both"):
        k = METRICS.index(key)
        differences = (left - right)[:, :, k]
        point = differences.mean(axis=0)
        row = paired(range(len(point)), point, seed)
        row["starts"] = row.pop("goals")
        row["by_seed"] = differences.mean(axis=1).tolist()
        row["positive_seeds"] = int((differences.mean(axis=1) > 0).sum())
        result[key] = row
    return result


def decide(diffs: dict, n: int) -> dict:
    if n < 200:
        return {"verdict": "DESCRIPTIVE_ONLY"}

    def passes(name: str, match: float, choice: float) -> bool:
        return all(diffs[name][key]["mean"] >= cutoff and diffs[name][key]["positive_seeds"] >= 4
                   for key, cutoff in (("match", match), ("single", choice)))

    results = {
        "h69a": passes("clicks_vs_local_shuffle", .02, .01),
        "h69b": passes("clicks_vs_paired", .02, .02),
        "h69c": passes("links_vs_link_shuffle", .05, .02),
        "h69d": passes("links_vs_clicks", .05, .02),
    }
    return {**results, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                           for k, v in results.items())}


def read_fits(job: Job, seeds: tuple[int, ...], sources: tuple[str, ...]) -> tuple[dict, dict]:
    arrays: dict[tuple[int, str], ScoreArrays] = {}
    training_info = {}
    for seed in seeds:
        for source in sources:
            name = f"{seed}_{source}"
            with np.load(job.checkpoint / (name + ".npz"), allow_pickle=False) as f:
                info = json.loads(str(f["info"]))
                data = {k: f[k] for k in f.files if k != "info"}
            if len(info["loss"]) != job.config.epochs or not np.isfinite(info["loss"]).all():
                raise ValueError("Incomplete training")
            training_info[name] = {**info, "scores": {k: summarize(v) for k, v in data.items()}}
            arrays[seed, source] = data
    return arrays, training_info


def aggregate(job: Job) -> dict:
    arrays, training_info = read_fits(job, SEEDS, SOURCES)
    summaries, diffs = {}, {}
    for label, panel in job.panels.items():
        refs = {k: summarize(v) for k, v in panel.references.items()}
        metrics = {"n": len(panel.tasks), "digest": digest(panel.tasks),
                   "scores_per_readout": 2 * len(panel.links), "references": refs}
        for which in READS:
            raw = {source: np.stack([arrays[seed, source][label + "_" + which] for seed in SEEDS])
                   for source in SOURCES}
            metrics[which] = {k: summarize(v.mean(axis=0)) for k, v in raw.items()}
            if label == "far" and len(panel.tasks):
                diffs[which] = {}
                for left, right in (("clicks", "local_shuffle"), ("clicks", "click_shuffle"),
                                    ("clicks", "paired"), ("links", "link_shuffle"),
                                    ("links", "clicks"), ("links", "jaccard")):
                    ref = panel.references["links" if right == "jaccard" else right] \
                        if right in ("paired", "jaccard") else raw[right]
                    diffs[which][f"{left}_vs_{right}"] = contrast(raw[left], ref)
        summaries[label] = metrics
    cfg = job.config
    n = min(len(job.events), len(job.edges)) // cfg.batch * cfg.batch
    if any(d["observations"] != n for d in training_info.values()):
        raise ValueError("Unmatched training budgets")
    return {"results": summaries, "differences": diffs, "training": training_info,
            "budget": {"pairs": n, "parameters": 2 * cfg.rank * job.size, "rank": cfg.rank,
                       "epochs": cfg.epochs, "batch": cfg.batch, "negatives": cfg.negatives,
                       "dot_flops": 2 * cfg.rank - 1, "positive_steps": cfg.epochs * n,
                       "optimizer_steps": cfg.epochs * n // cfg.batch,
                       "learning_rate": cfg.lr, "seed_count": len(SEEDS)},
            "decision": decide(diffs.get("cosine", {}), summaries["far"]["n"])}


def run(archive: Archive, workers: int, folder: Path) -> dict:
    g = archive.graph
    if g.inconsistent_cells:
        raise ValueError("Graph inconsistency")
    events, _ = training(archive)
    coverage, tasks = splits(archive, events, 1)
    baseline = Counts(log_counts(g, events), lift(g, events), 1., .5)
    panels = {key: prepare_panel(archive, cases, baseline) for key, cases in tasks.items()}
    job = Job(len(g.names), np.asarray(events), np.array([(s, v) for s, row in enumerate(g.edges)
                                                          for v in row]), panels, folder, Config())
    print("Panels ready", {k: len(v.tasks) for k, v in panels.items()}, flush=True)
    execute(job, workers, SEEDS, SOURCES)
    return {"coverage": coverage, "torch": torch.__version__, **aggregate(job)}


def execute(job: Job, workers: int, seeds: tuple[int, ...], sources: tuple[str, ...]) -> None:
    ctx = mp.get_context("spawn")
    event = ctx.Event()

    def stop_all(signum: int, frame: object) -> None:
        event.set()

    signal.signal(signal.SIGTERM, stop_all)
    keys = [(seed, source) for seed in seeds for source in sources]
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_ready,
                             initargs=(job, event), mp_context=ctx) as executor:
        for done in executor.map(fit_one, keys, chunksize=1):
            if done == "stopped":
                event.set()
            else:
                print("Finished", done, flush=True)
    if event.is_set():
        raise SystemExit(75)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    workers = parser.parse_args().workers
    code = git_head()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(os.environ.get("CLAB_CHECKPOINT_DIR", tmp)) / ("nav069-" + code[:12])
        directory.mkdir(parents=True, exist_ok=True)
        out = run(read_archive(), workers, directory)
        elapsed = time.monotonic() - start
        out.update({"hardware": f"{workers} CPU cores / {os.uname().machine}",
                    "workers": workers, "compute_hours": elapsed * workers / 3600})
        record("EXP-069", PREREG, code, start, out, Path("results/exp069_embeddings.json"),
               seconds_limit=9000 / workers)
        for seed in SEEDS:
            for source in SOURCES:
                for suffix in ("npz", "pt", "tmp", "partial"):
                    (directory / f"{seed}_{source}.{suffix}").unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()


if __name__ == "__main__":
    main()
