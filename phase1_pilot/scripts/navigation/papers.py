"""EXP-075. Test two frozen word rules on directed scientific citation graphs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .archive import INF, Archive, Graph, Mission, _bfs, check_distances
from .bundle import download
from .common import git_head, record
from .evaluate import paired
from .text import TextIndex, gram
from .transfer import MEASURES, outcomes
from .verify import verify
from .vocabulary import features
from .window import PIN, evaluate

PREREG = "d5ef3028aaa1d4fe4489c304bb1f565a531d5eff"


@dataclass(frozen=True)
class Corpus:
    name: str
    folder: str
    n: int
    width: int
    sha: str

    @property
    def url(self) -> str:
        return f"https://linqs-data.soe.ucsc.edu/public/datasets/{self.folder}/{self.folder}.zip"


CORPORA = (
    Corpus("cora", "cora", 2708, 1433, "4c4f5cf1a62fd6e610ad209072fc7dee3c1d0d9e8c88fc903a7bf03c7a88cd20"),
    Corpus("citeseer", "citeseer-doc-classification", 3312, 3703,
           "db08e4de29d75478f894598038bab1014d480c8c980916a05c05e5b6a8edaa3a"),
)


def rows(z: zipfile.ZipFile, path: str, width: int) -> Iterator[list[str]]:
    files = [f for f in z.infolist() if f.filename == path]
    if len(files) != 1 or files[0].file_size > 32_000_000 or files[0].is_dir():
        raise ValueError("Missing, duplicate or oversized member")
    with z.open(files[0]) as stream, io.TextIOWrapper(stream, encoding="utf-8") as text:
        for row in csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE, strict=True):
            if not row:
                continue
            if len(row) != width or any(not v for v in row):
                raise ValueError("Invalid citation or document row")
            yield row


def read(path: Path, spec: Corpus) -> tuple[Archive, np.ndarray, dict]:
    vectors = np.zeros((spec.n, spec.width), dtype=bool)
    ids: dict[str, int] = {}
    links: list[set[int]] = [set() for _ in range(spec.n)]
    counts = Counter(missing=0, self_links=0, duplicates=0, kept=0)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec.sha:
            raise ValueError("Unexpected paper archive")
        f.seek(0)
        stem = f"{spec.folder}/{spec.name}."
        with zipfile.ZipFile(f) as z:
            for i, fields in enumerate(rows(z, stem + "content", spec.width + 2)):
                if i >= spec.n or fields[0] in ids:
                    raise ValueError("Invalid paper ID")
                ids[fields[0]] = i
                tokens = fields[1:-1]
                if not set(tokens) <= {"0", "1"}:
                    raise ValueError("Nonbinary word feature")
                vectors[i] = [v == "1" for v in tokens]
            if len(ids) != spec.n:
                raise ValueError("Missing papers")
            for cited, citing in rows(z, stem + "cites", 2):
                if cited not in ids or citing not in ids:
                    counts["missing"] += 1
                elif cited == citing:
                    counts["self_links"] += 1
                elif ids[cited] in links[ids[citing]]:
                    counts["duplicates"] += 1
                else:
                    links[ids[citing]].add(ids[cited])
                    counts["kept"] += 1
    edges = tuple(tuple(sorted(row)) for row in links)
    d = np.array([_bfs(edges, i) for i in range(spec.n)], dtype=np.uint8)
    distances, bad = check_distances(edges, d)
    if bad or counts["kept"] != sum(map(len, edges)):
        raise ValueError("Bad citation graph")
    graph = Graph(tuple(ids), edges, distances, counts.total(), bad)
    return Archive(graph, [], {}), vectors, dict(counts)


def index_words(vectors: np.ndarray) -> tuple[np.ndarray, dict]:
    n, width = vectors.shape
    idf = 1. + np.log((1. + n) / (1. + vectors.sum(axis=0)))
    docs = []
    for row in vectors:
        k = np.flatnonzero(row)
        a = idf[k]
        vals = a / np.linalg.norm(a) if len(a) else a
        docs.append(dict(zip(k.tolist(), vals.tolist(), strict=True)))
    dot = gram(docs, width)
    table, details = features(TextIndex(docs, [{} for _ in docs], dot, {}))
    error = float(np.abs(table.sum(axis=2) - dot).max())
    if not np.isfinite(error) or error > 1e-10:
        raise ValueError("Feature decomposition failed")
    return table, {**details, "width": width, "papers": n, "empty": int((~vectors.any(axis=1)).sum()),
                   "error": error}


def samples(g: Graph, maximum: int = 24) -> tuple[dict[str, list[Mission]], dict]:
    starts = np.array([i for i, row in enumerate(g.edges) if len(row) >= 2], dtype=int)
    tasks: dict[str, list[Mission]] = {"primary": [], "inclusive": []}
    coverage = Counter(papers=len(g.names), branching=len(starts), none=0, sparse=0, full=0)
    for t in range(len(g.names)):
        d = g.distance[starts, t]
        available = starts[(d >= 3) & (d < INF)]
        if not len(available):
            coverage["none"] += 1
            continue
        rng = np.random.Generator(np.random.PCG64(75000 + t))
        selected = rng.choice(available, min(maximum, len(available)), replace=False).tolist()
        pairs = [(s, t) for s in selected]
        tasks["inclusive"].extend(pairs)
        if len(pairs) == maximum:
            tasks["primary"].extend(pairs)
            coverage["full"] += 1
        else:
            coverage["sparse"] += 1
    if any(len(set(q)) != len(q) for q in tasks.values()):
        raise ValueError("Duplicate citation tasks")
    return tasks, dict(coverage)


def guides(graph: Graph, tasks: list[Mission], table: np.ndarray, weights: dict, seed: int = 0) -> dict:
    g = replace(graph, names=tuple(f"{seed}:{v}" for v in graph.names)) if seed else graph
    scores, checks = outcomes(g, table, tasks, weights)
    plain = scores["plain"]
    summary = {key: dict(zip(MEASURES, z.mean(axis=0).tolist(), strict=True)) for key, z in scores.items()}
    result = {"scores": summary, "checks": checks}
    if not seed:
        targets = [t for _, t in tasks]
        result["differences"] = {
            k: paired(targets, plain[:, 2] - scores[k][:, 2], 7400) for k in ("degree", "blind", "learned")}
        result["no_overlap"] = sum(not table[list(g.edges[s]), t].any() for s, t in tasks)
        result["opening_options"] = sum(len(g.edges[s]) for s, _ in tasks)
    return result


def decide(primary: dict) -> dict:
    enough = primary["n"] >= 500 and primary["goals"] >= 100
    answers = dict.fromkeys(("h75a", "h75b", "h75c", "h75d"), "insufficient")
    if enough:
        d = primary["differences"]
        a = primary["guides"]["differences"]

        def clears(v: dict, threshold: float) -> bool:
            return v["mean"] >= threshold and v["low"] > 0.

        answers["h75a"] = "met" if all(clears(a[k], .01) for k in ("degree", "blind")) else "missed"
        loss = d["total"]["mean"]
        answers["h75b"] = "met" if loss >= .01 and clears(d["late"], .75 * loss) else "missed"
        for k, arm in (("h75c", "f"), ("h75d", "p")):
            if primary["totals"][arm + "_checked"] >= 100:
                answers[k] = "met" if clears(d[arm + "_vs_second"], .005) else "missed"
    return answers


def study(spec: Corpus, path: Path, params: dict) -> dict:
    data, vectors, links = read(path, spec)
    weights = {k: np.array(params[k], dtype=float) for k in ("plain", "learned")}
    table, stats = index_words(vectors)
    tasks, coverage = samples(data.graph)
    print("Indexed", spec.name, flush=True)
    result = {}
    for name, missions in tasks.items():
        z = evaluate(data, missions, table, weights)
        if missions:
            base = guides(data.graph, missions, table, weights)
            for k, pure in (("plain", "pp"), ("learned", "ff")):
                for metric, suffix in (("finish1", ""), ("finish0", "_shortest"), ("optimal", "_optimal")):
                    verify(base["scores"][k][metric], z["totals"][pure + suffix] / len(missions))
            z["guides"] = base
            if name == "primary":
                z["alternate"] = [guides(data.graph, missions, table, weights, seed) for seed in range(1, 5)]
        result[name] = z
    return {"links": links, "index": stats, "coverage": coverage, **result,
            "decision": decide(result["primary"])}


def main() -> None:
    import scipy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "run"))
    parser.add_argument("--reference", type=Path, default=Path("results/exp073_transfer.json"))
    parser.add_argument("--folder", type=Path, default=Path("runs/navigation"))
    args = parser.parse_args()
    if args.action == "fetch":
        for spec in CORPORA:
            download(args.folder / (spec.name + ".zip"), spec.url, spec.sha, 600_000)
        return
    code = git_head()
    start = time.monotonic()
    raw = args.reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Reference mismatch")
    params = json.loads(raw)["weights"]
    results = {s.name: study(s, args.folder / (s.name + ".zip"), params) for s in CORPORA}
    decisions = {k: [r["decision"][k] for r in results.values()] for k in ("h75a", "h75b", "h75c", "h75d")}
    verdict = "_".join(k.upper() + ("_BOTH" if v == ["met", "met"] else
                                     "_INSUFFICIENT" if "insufficient" in v else "_MISSED")
                       for k, v in decisions.items())
    result = {"results": results, "decision": {**decisions, "verdict": verdict}, "scipy": scipy.__version__}
    inputs = {s.url: s.sha for s in CORPORA}
    inputs["phase1_pilot/results/exp073_transfer.json"] = PIN
    record("EXP-075", PREREG, code, start, result, Path("results/exp075_papers.json"),
           seconds_limit=1200, extra_inputs=inputs, default_archive=False)


if __name__ == "__main__":
    main()
