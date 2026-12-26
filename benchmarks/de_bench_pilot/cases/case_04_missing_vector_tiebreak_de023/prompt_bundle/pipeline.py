"""Self-contained graph navigation embedding comparison pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

N_ARTICLES = 100
DIM = 16
N_MISSIONS = 200


@dataclass(frozen=True)
class NavigationMission:
    mission_id: int
    candidates: tuple[int, ...]
    goal: int
    optimal_set: frozenset[int]


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_benchmark(
    seed: int = 71,
) -> tuple[list[NavigationMission], list[int], list[list[float]], list[list[float]]]:
    """Build 200 navigation missions, article outdegrees, and two embedding tables."""
    rng = random.Random(seed)

    outdegree = [rng.randint(60, 120) if i < 15 else rng.randint(5, 25) for i in range(N_ARTICLES)]

    latent: list[list[float]] = []
    for _ in range(N_ARTICLES):
        v = [rng.gauss(0.0, 1.0) for _ in range(DIM)]
        nv = _norm(v) or 1.0
        latent.append([x / nv for x in v])

    # Structure embeddings cover 94% of articles with moderately faithful geometry
    structure_emb: list[list[float]] = []
    for i in range(N_ARTICLES):
        if rng.random() < 0.06:
            structure_emb.append([0.0] * DIM)
        else:
            structure_emb.append([latent[i][j] + rng.gauss(0.0, 0.55) for j in range(DIM)])

    # Behavior embeddings cover only 26% of articles (74% unobserved -> zero vector) and are noisier
    behavior_emb: list[list[float]] = []
    for i in range(N_ARTICLES):
        if rng.random() < 0.74:
            behavior_emb.append([0.0] * DIM)
        else:
            behavior_emb.append([latent[i][j] + rng.gauss(0.0, 0.80) for j in range(DIM)])

    non_hubs = list(range(15, N_ARTICLES))
    missions: list[NavigationMission] = []
    for mid in range(N_MISSIONS):
        goal = rng.randrange(N_ARTICLES)
        hub_cand = rng.randrange(15)
        others = rng.sample(non_hubs, 7)
        cands = tuple(sorted({hub_cand, *others}))
        if rng.random() < 0.42:
            opt = frozenset({hub_cand})
        else:
            best_c = max(cands, key=lambda c: _dot(latent[c], latent[goal]))
            opt = frozenset({best_c})
        missions.append(NavigationMission(mid, cands, goal, opt))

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
