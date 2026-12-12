"""EXP-070. Compare pairs with identical role counts on fresh candidate combinations."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .archive import Archive, read_archive
from .circulation import Selection, select
from .common import git_head, record
from .embeddings import (
    READS,
    Job,
    PanelData,
    contrast,
    execute,
    prepare_panel,
    read_fits,
    summarize,
)
from .learn import Config
from .missions import Event, training
from .openings import Task, digest, splits
from .pairing import Counts, lift, log_counts
from .text import jaccard

PREREG = "cf45ac9e77ff11003131649fa014c9af08d73f20"
PRIOR = {
    "three": "c767c762c83e7a95d84b564423d31a9d315e21b66777c3debb3492c402247721",
    "far": "36ea839b9da34adbdafc8760b65c18274eb9aa9e44fd90d3a5e185d655219e9b",
}
SEEDS = tuple(range(701, 706))
SOURCES = ("raw_clicks", "raw_links", "clicks", "links", "shuffle")


def corpora(clicks: np.ndarray, links: np.ndarray, match: Selection, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(match.clicks)
    shuffled = match.clicks.copy()
    shuffled[:, 1] = rng.permutation(np.sort(shuffled[:, 1]))
    if not np.array_equal(np.sort(shuffled, axis=0), np.sort(match.links, axis=0)):
        raise ValueError("Unbalanced shuffle")
    return {"raw_clicks": clicks[rng.permutation(len(clicks))[:n]],
            "raw_links": links[rng.permutation(len(links))[:n]],
            "clicks": match.clicks, "links": match.links, "shuffle": shuffled}


def exclusions(data: Archive, old: dict[str, list[Task]], events: list[Event]) -> np.ndarray:
    g = data.graph
    result = np.zeros_like(g.distance, dtype=bool)
    for tasks in old.values():
        for s, a, b in tasks:
            result[s, [a, b]] = True
    predecessors: list[list[int]] = [[] for _ in g.names]
    for u, vs in enumerate(g.edges):
        for v in vs:
            predecessors[v].append(u)
    for v, t in {(v, t) for _, v, t in events}:
        result[predecessors[v], t] = True
    return result


def cached_tasks(data: Archive, events: list[Event], folder: Path) -> tuple[dict, dict]:
    def cache(name: str, extra: np.ndarray | None, base: int) -> tuple[dict, dict]:
        save = folder / f"{name}.json"
        if save.exists():
            content = json.loads(save.read_text())
            return content["coverage"], {k: [tuple(t) for t in rows] for k, rows in content["tasks"].items()}
        coverage, tasks = splits(data, events, 1, more_exclusions=extra, seed_base=base)
        tmp = save.with_suffix(".partial")
        tmp.write_text(json.dumps({"coverage": coverage, "tasks": tasks}))
        os.replace(tmp, save)
        return coverage, tasks

    _, previous = cache("prior", None, 68000)
    if {k: digest(v) for k, v in previous.items()} != PRIOR:
        raise ValueError("EXP-069 task mismatch")
    print("Prior queries reconstructed", flush=True)
    extra = exclusions(data, previous, events)
    coverage, tasks = cache("new", extra, 70000)
    positives = {(v, t) for _, v, t in events}
    for s, a, b in tasks["far"]:
        for t in (a, b):
            if extra[s, t] or any((v, t) in positives or t in data.graph.edges[v]
                                  for v in data.graph.edges[s]):
                raise ValueError("Candidate evidence exposed")
    return coverage["far"], {"fresh": tasks["far"], "replay": previous["far"]}


def overlap(panel: PanelData, pairs: np.ndarray, size: int) -> np.ndarray:
    neighbors: list[set[int]] = [set() for _ in range(size)]
    for x, y in pairs.tolist():
        neighbors[x].add(y)
    values = []
    for (_, a, b), problem in zip(panel.tasks, panel.problems, strict=True):
        scores = [(jaccard(neighbors[v], neighbors[a]), jaccard(neighbors[v], neighbors[b]))
                  for v in problem.links]
        values.append(problem.score(scores, True))
    return np.array(values).reshape(-1, 5)


def decisions(diffs: dict, n: int, m: int) -> dict:
    if n < 200 or m < 5000:
        return {"verdict": "DESCRIPTIVE_ONLY"}

    def win(key: str, matching: float, single: float) -> bool:
        return all(diffs[key][metric]["mean"] >= limit and diffs[key][metric]["positive_seeds"] >= 4
                   for metric, limit in (("match", matching), ("single", single)))

    d = all(diffs["raw"][metric]["mean"] > 0 and diffs["half_minus_matched"][metric]["mean"] >= 0
            for metric in ("match", "single"))
    passed = {"h70a": win("raw", .05, .02), "h70b": win("matched", .02, .01),
              "h70c": win("clicks_vs_shuffle", .02, .01) and win("links_vs_shuffle", .02, .01),
              "h70d": d}
    return {**passed, "verdict": "_".join(k.upper() + ("_MET" if v else "_MISSED")
                                          for k, v in passed.items())}


def summary(job: Job, match: Selection) -> dict:
    arrays, info = read_fits(job, SEEDS, SOURCES)
    m = len(match.clicks)
    if any(r["observations"] != m for r in info.values()):
        raise ValueError("Unmatched observations")
    assert job.corpora is not None
    for name, r in info.items():
        if r["sha256"] != digest(job.corpora[name]):
            raise ValueError("Sample digest changed")
    represented = set(np.intersect1d(match.clicks[:, 0], match.clicks[:, 1]).tolist())
    scores, diffs = {}, {}
    for panel_name, panel in job.panels.items():
        base = {k: summarize(v) for k, v in panel.references.items()}
        support = np.array([a in represented and b in represented for _, a, b in panel.tasks], dtype=bool)
        scores[panel_name] = {"n": len(support), "digest": digest(panel.tasks),
                              "scores_per_readout": 2 * len(panel.links), "references": base,
                              "supported": {"n": int(support.sum())}}
        for read in READS:
            values = {k: np.stack([arrays[s, k][f"{panel_name}_{read}"] for s in SEEDS]) for k in SOURCES}
            averages = {k: v.mean(axis=0) for k, v in values.items()}
            scores[panel_name][read] = {k: summarize(z) for k, z in averages.items()}
            scores[panel_name]["supported"][read] = {k: summarize(z[support]) for k, z in averages.items()}
            if panel_name != "fresh" or not len(support):
                continue
            raw = values["raw_links"] - values["raw_clicks"]
            matched = values["links"] - values["clicks"]
            diffs[read] = {
                "raw": contrast(values["raw_links"], values["raw_clicks"], 7000),
                "matched": contrast(values["links"], values["clicks"], 7000),
                "clicks_vs_shuffle": contrast(values["clicks"], values["shuffle"], 7000),
                "links_vs_shuffle": contrast(values["links"], values["shuffle"], 7000),
                "half_minus_matched": contrast(.5 * raw, matched, 7000),
                "change": contrast(matched, raw, 7000),
                "links_vs_overlap": contrast(values["links"], panel.references["matched_links"], 7000),
                "clicks_vs_overlap": contrast(values["clicks"], panel.references["matched_clicks"], 7000),
            }
    cfg = job.config
    return {"training": info, "results": scores, "differences": diffs, "matching": match.summary,
            "budget": {"parameters": 2 * job.size * cfg.rank, "rank": cfg.rank,
                       "positive_steps": cfg.epochs * m, "epochs": cfg.epochs, "batch": cfg.batch,
                       "negatives": cfg.negatives, "dot_flops": 2 * cfg.rank - 1,
                       "optimizer_steps": cfg.epochs * math.ceil(m / cfg.batch), "seed_count": len(SEEDS)},
            "decision": decisions(diffs.get("cosine", {}), scores["fresh"]["n"], m)}


def run(data: Archive, folder: Path, workers: int) -> dict:
    g = data.graph
    events, _ = training(data)
    if g.inconsistent_cells:
        raise ValueError("Inconsistent graph")
    clicks = np.array([(v, t) for _, v, t in events], dtype=np.int64)
    links = np.array([(s, v) for s, row in enumerate(g.edges) for v in row], dtype=np.int64)
    match = select(clicks, links, len(g.names))
    print("Certified match", match.summary, flush=True)
    coverage, cases = cached_tasks(data, events, folder)
    baseline = Counts(log_counts(g, events), lift(g, events), 1., .5)
    panels = {name: prepare_panel(data, tasks, baseline) for name, tasks in cases.items()}
    for p in panels.values():
        p.references["matched_links"] = overlap(p, match.links, len(g.names))
        p.references["matched_clicks"] = overlap(p, match.clicks, len(g.names))
    datasets = {f"{seed}_{name}": x for seed in SEEDS
                for name, x in corpora(clicks, links, match, seed).items()}
    job = Job(len(g.names), np.asarray(events), links, panels, folder, Config(keep_final=True), datasets)
    print("Panels ready", {k: len(p.tasks) for k, p in panels.items()}, flush=True)
    execute(job, workers, SEEDS, SOURCES)
    return {"coverage": coverage, **summary(job, match)}


def main() -> None:
    import ortools
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    workers = parser.parse_args().workers
    code = git_head()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(os.environ.get("CLAB_CHECKPOINT_DIR", tmp)) / ("nav070-" + code[:12])
        directory.mkdir(parents=True, exist_ok=True)
        out = run(read_archive(), directory, workers)
        elapsed = time.monotonic() - start
        out.update({"hardware": f"{workers} CPU cores / {os.uname().machine}",
                    "workers": workers, "torch": torch.__version__, "ortools": ortools.__version__,
                    "compute_hours": elapsed * workers / 3600})
        record("EXP-070", PREREG, code, start, out, Path("results/exp070_margins.json"),
               seconds_limit=9000 / workers)
        for seed in SEEDS:
            for source in SOURCES:
                for suffix in ("npz", "pt", "tmp", "partial"):
                    (directory / f"{seed}_{source}.{suffix}").unlink(missing_ok=True)
        for name in ("prior", "new"):
            (directory / f"{name}.json").unlink(missing_ok=True)
        if not any(directory.iterdir()):
            directory.rmdir()


if __name__ == "__main__":
    main()
