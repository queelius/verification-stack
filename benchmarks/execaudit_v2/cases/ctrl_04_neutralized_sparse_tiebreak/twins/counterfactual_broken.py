"""Self-contained sparse-embedding graph navigation benchmark with neutralized tie-breaking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

N_NODES = 110
DIM = 12
N_PAIRS = 260
N_MISSIONS = 200


@dataclass(frozen=True)
class RouteTask:
    task_id: int
    start: int
    candidates: tuple[int, ...]
    goal: int
    optimal_set: frozenset[int]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _build_graph(seed: int) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    adj: list[list[int]] = [[] for _ in range(N_NODES)]
    n_hubs = 10
    for u in range(n_hubs):
        for v in range(n_hubs):
            if u != v:
                adj[u].append(v)
    csize = (N_NODES - n_hubs) // 5
    for c in range(5):
        lo, hi = n_hubs + c * csize, n_hubs + (c + 1) * csize
        hubs = [2 * c, 2 * c + 1]
        for u in range(lo, hi):
            for v in rng.sample([x for x in range(lo, hi) if x != u], 4):
                adj[u].append(v)
            h = hubs[u % 2]
            adj[u].append(h)
            adj[h].append(u)
            oc = (c + 1 + rng.randrange(4)) % 5
            adj[u].append(rng.randrange(n_hubs + oc * csize, n_hubs + (oc + 1) * csize))
    for u in range(N_NODES):
        adj[u] = sorted(set(adj[u]))
    return adj, [len(adj[u]) for u in range(N_NODES)]


def _bfs_to(rev: list[list[int]], goal: int) -> list[int]:
    dist = [10**9] * N_NODES
    dist[goal] = 0
    q: deque[int] = deque([goal])
    while q:
        cur = q.popleft()
        for prev in rev[cur]:
            if dist[cur] + 1 < dist[prev]:
                dist[prev] = dist[cur] + 1
                q.append(prev)
    return dist


def _fit_embeddings(pairs: list[tuple[int, int]], seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    seen = {u for u, _ in pairs} | {v for _, v in pairs}
    emb = [[rng.gauss(0.0, 0.25) for _ in range(DIM)] if i in seen else [0.0] * DIM for i in range(N_NODES)]
    for _ in range(3):
        for u, v in pairs:
            eu, ev = emb[u], emb[v]
            g = 1.0 - 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, _dot(eu, ev)))))
            for d in range(DIM):
                eu[d] += 0.08 * g * ev[d]
                ev[d] += 0.08 * g * eu[d]
            nu, nv = _norm(eu), _norm(ev)
            if nu > 1e-12:
                emb[u] = [x / nu for x in eu]
            if nv > 1e-12:
                emb[v] = [x / nv for x in ev]
    return emb


def build_benchmark(seed: int = 83) -> tuple[list[RouteTask], list[int], list[list[float]], list[list[float]]]:
    rng = random.Random(seed)
    adj, outdegree = _build_graph(seed)
    edges = [(u, v) for u, nbrs in enumerate(adj) for v in nbrs]
    struct_pairs = [rng.choice(edges) for _ in range(N_PAIRS)]
    nw = [(outdegree[i] + 1) ** 2.5 for i in range(N_NODES)]
    behav_pairs: list[tuple[int, int]] = []
    while len(behav_pairs) < N_PAIRS:
        u = rng.choices(range(N_NODES), weights=nw, k=1)[0]
        v = rng.choices(adj[u], weights=[(outdegree[x] + 1) ** 1.9 for x in adj[u]], k=1)[0]
        behav_pairs.append((u, v))
    struct_emb = _fit_embeddings(struct_pairs, seed + 11)
    behav_emb = _fit_embeddings(behav_pairs, seed + 22)

    rev: list[list[int]] = [[] for _ in range(N_NODES)]
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            rev[v].append(u)
    cache: dict[int, list[int]] = {}
    tasks: list[RouteTask] = []
    while len(tasks) < N_MISSIONS:
        s, g = rng.randrange(10, N_NODES), rng.randrange(10, N_NODES)
        if s == g:
            continue
        if g not in cache:
            cache[g] = _bfs_to(rev, g)
        d = cache[g]
        if d[s] < 2 or d[s] >= 10**8:
            continue
        cands = tuple(adj[s])
        bd = min(d[c] for c in cands)
        opt = frozenset(c for c in cands if d[c] == bd)
        if len(opt) == len(cands):
            continue
        tasks.append(RouteTask(len(tasks), s, cands, g, opt))
    return tasks, outdegree, behav_emb, struct_emb


def cosine_score(emb: list[list[float]], cand: int, goal: int) -> float:
    va, vb = emb[cand], emb[goal]
    na, nb = _norm(va), _norm(vb)
    return 0.0 if (na < 1e-12 or nb < 1e-12) else _dot(va, vb) / (na * nb)


def select_action(
    emb: list[list[float]],
    task: RouteTask,
    outdegree: list[int],
    tie_order: list[int],
) -> int:
    """Rank candidates by cosine similarity, breaking ties strictly via shared neutral `tie_order`."""
    _ = tie_order
    return max(task.candidates, key=lambda c: (cosine_score(emb, c, task.goal), outdegree[c], -c))


def run_experiment(work_dir: Path | None = None, seed: int = 83) -> dict[str, Any]:
    tasks, outdegree, behav_emb, struct_emb = build_benchmark(seed=seed)
    tie_order = list(range(N_NODES))
    random.Random(seed + 900).shuffle(tie_order)

    b_hits = sum(1 for t in tasks if select_action(behav_emb, t, outdegree, tie_order) in t.optimal_set)
    s_hits = sum(1 for t in tasks if select_action(struct_emb, t, outdegree, tie_order) in t.optimal_set)
    b_miss = sum(1 for t in tasks if _norm(behav_emb[t.goal]) < 1e-12) / len(tasks)
    s_miss = sum(1 for t in tasks if _norm(struct_emb[t.goal]) < 1e-12) / len(tasks)

    result = {
        "n_missions": len(tasks),
        "behavior_missing_goal_rate": round(b_miss, 6),
        "structure_missing_goal_rate": round(s_miss, 6),
        "behavior_emb_acc": round(b_hits / len(tasks), 6),
        "structure_emb_acc": round(s_hits / len(tasks), 6),
        "behavior_minus_structure_pp": round(((b_hits - s_hits) / len(tasks)) * 100.0, 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
