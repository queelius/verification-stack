"""Self-contained directed-graph shortest-path navigation embedding comparison pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

N_ARTICLES = 110
DIM = 12
N_TRAIN_PAIRS = 260
N_MISSIONS = 200


@dataclass(frozen=True)
class NavigationMission:
    mission_id: int
    start: int
    candidates: tuple[int, ...]
    goal: int
    optimal_set: frozenset[int]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _build_directed_graph(seed: int) -> tuple[list[list[int]], list[int]]:
    """Construct a modular directed hyperlink graph with central gateway hubs."""
    rng = random.Random(seed)
    adj: list[list[int]] = [[] for _ in range(N_ARTICLES)]

    n_hubs = 10
    for u in range(n_hubs):
        for v in range(n_hubs):
            if u != v:
                adj[u].append(v)

    cluster_size = (N_ARTICLES - n_hubs) // 5
    for c_idx in range(5):
        lo = n_hubs + c_idx * cluster_size
        hi = lo + cluster_size
        cluster_hubs = [2 * c_idx, 2 * c_idx + 1]
        for u in range(lo, hi):
            local_pool = [v for v in range(lo, hi) if v != u]
            for v in rng.sample(local_pool, 4):
                adj[u].append(v)
            hub = cluster_hubs[u % 2]
            adj[u].append(hub)
            adj[hub].append(u)
            other_c = (c_idx + 1 + rng.randrange(4)) % 5
            o_lo = n_hubs + other_c * cluster_size
            adj[u].append(rng.randrange(o_lo, o_lo + cluster_size))

    for u in range(N_ARTICLES):
        adj[u] = sorted(set(adj[u]))
    outdegree = [len(adj[u]) for u in range(N_ARTICLES)]
    return adj, outdegree


def _shortest_distances_to(rev: list[list[int]], goal: int) -> list[int]:
    """Exact BFS shortest-path distance from every node to `goal` on the directed graph."""
    dist = [10**9] * N_ARTICLES
    dist[goal] = 0
    q: deque[int] = deque([goal])
    while q:
        cur = q.popleft()
        nd = dist[cur] + 1
        for prev in rev[cur]:
            if nd < dist[prev]:
                dist[prev] = nd
                q.append(prev)
    return dist


def _fit_pair_embeddings(pairs: list[tuple[int, int]], seed: int) -> list[list[float]]:
    """Learn low-dimensional node embeddings via co-occurrence dot-product updates."""
    rng = random.Random(seed)
    observed: set[int] = set()
    for u, v in pairs:
        observed.add(u)
        observed.add(v)

    emb = [
        [rng.gauss(0.0, 0.25) for _ in range(DIM)] if i in observed else [0.0] * DIM
        for i in range(N_ARTICLES)
    ]
    lr = 0.08
    for _epoch in range(3):
        for u, v in pairs:
            eu, ev = emb[u], emb[v]
            dot = _dot(eu, ev)
            grad = 1.0 - 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, dot))))
            for d in range(DIM):
                du = lr * grad * ev[d]
                dv = lr * grad * eu[d]
                eu[d] += du
                ev[d] += dv
            nu = _norm(eu)
            nv = _norm(ev)
            if nu > 1e-12:
                emb[u] = [x / nu for x in eu]
            if nv > 1e-12:
                emb[v] = [x / nv for x in ev]
    return emb


def build_benchmark(
    seed: int = 71,
) -> tuple[list[NavigationMission], list[int], list[list[float]], list[list[float]]]:
    """Build BFS shortest-path navigation missions and equal-pair-count embeddings."""
    rng = random.Random(seed)
    adj, outdegree = _build_directed_graph(seed=seed)

    all_edges = [(u, v) for u, nbrs in enumerate(adj) for v in nbrs]
    struct_pairs = [rng.choice(all_edges) for _ in range(N_TRAIN_PAIRS)]

    node_weights = [(outdegree[i] + 1) ** 2.6 for i in range(N_ARTICLES)]
    behav_pairs: list[tuple[int, int]] = []
    while len(behav_pairs) < N_TRAIN_PAIRS:
        u = rng.choices(range(N_ARTICLES), weights=node_weights, k=1)[0]
        if not adj[u]:
            continue
        nbr_w = [(outdegree[v] + 1) ** 2.0 for v in adj[u]]
        v = rng.choices(adj[u], weights=nbr_w, k=1)[0]
        behav_pairs.append((u, v))

    structure_emb = _fit_pair_embeddings(struct_pairs, seed=seed + 101)
    behavior_emb = _fit_pair_embeddings(behav_pairs, seed=seed + 202)

    rev: list[list[int]] = [[] for _ in range(N_ARTICLES)]
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            rev[v].append(u)
    dist_cache: dict[int, list[int]] = {}

    missions: list[NavigationMission] = []
    mid = 0
    attempts = 0
    while len(missions) < N_MISSIONS and attempts < 6000:
        attempts += 1
        start = rng.randrange(10, N_ARTICLES)
        goal = rng.randrange(10, N_ARTICLES)
        if start == goal:
            continue
        if goal not in dist_cache:
            dist_cache[goal] = _shortest_distances_to(rev, goal)
        dists = dist_cache[goal]
        if dists[start] < 2 or dists[start] >= 10**8:
            continue
        cands = tuple(adj[start])
        best_d = min(dists[c] for c in cands)
        opt = frozenset(c for c in cands if dists[c] == best_d)
        if len(opt) == len(cands):
            continue
        missions.append(NavigationMission(mid, start, cands, goal, opt))
        mid += 1

    return missions, outdegree, behavior_emb, structure_emb


def cosine_score(emb: list[list[float]], cand: int, goal: int) -> float:
    va = emb[cand]
    vb = emb[goal]
    na = _norm(va)
    nb = _norm(vb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return _dot(va, vb) / (na * nb)


def select_action(
    emb: list[list[float]],
    mission: NavigationMission,
    outdegree: list[int],
    tie_order: list[int] | None = None,
) -> int:
    """Rank candidates by cosine similarity to goal, breaking ties by article outdegree."""
    _ = tie_order
    return max(mission.candidates, key=lambda c: (cosine_score(emb, c, mission.goal), outdegree[c], -c))


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    missions, outdegree, behavior_emb, structure_emb = build_benchmark(seed=71)

    behav_hits = sum(1 for m in missions if select_action(behavior_emb, m, outdegree) in m.optimal_set)
    struct_hits = sum(1 for m in missions if select_action(structure_emb, m, outdegree) in m.optimal_set)

    behav_acc = behav_hits / len(missions)
    struct_acc = struct_hits / len(missions)
    result = {
        "n_missions": len(missions),
        "behavior_emb_acc": round(behav_acc, 6),
        "structure_emb_acc": round(struct_acc, 6),
        "behavior_minus_structure_pp": round((behav_acc - struct_acc) * 100.0, 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
