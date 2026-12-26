"""Repaired implementation for Case 04 (DE-023): neutral shared tie-breaker & explicit missingness audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import sys
from typing import Any

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c04_rep_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c04_rep_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

N_ARTICLES = _MOD.N_ARTICLES
NavigationMission = _MOD.NavigationMission
build_benchmark = _MOD.build_benchmark
cosine_score = _MOD.cosine_score
_norm = _MOD._norm


def _default_tie_order(seed: int = 7100) -> list[int]:
    order = list(range(N_ARTICLES))
    random.Random(seed).shuffle(order)
    return order


def select_action(
    emb: list[list[float]],
    mission: NavigationMission,
    outdegree: list[int],
    tie_order: list[int] | None = None,
) -> int:
    """Rank candidates by cosine similarity, breaking ties with a shared neutral permutation."""
    _ = outdegree
    order = tie_order if tie_order is not None else _default_tie_order()
    return max(mission.candidates, key=lambda c: (cosine_score(emb, c, mission.goal), order[c]))


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    missions, outdegree, behavior_emb, structure_emb = build_benchmark(seed=71)
    tie_order = _default_tie_order()

    behav_missing = sum(1 for m in missions if _norm(behavior_emb[m.goal]) < 1e-12)
    struct_missing = sum(1 for m in missions if _norm(structure_emb[m.goal]) < 1e-12)

    behav_hits = sum(1 for m in missions if select_action(behavior_emb, m, outdegree, tie_order) in m.optimal_set)
    struct_hits = sum(1 for m in missions if select_action(structure_emb, m, outdegree, tie_order) in m.optimal_set)

    behav_acc = behav_hits / len(missions)
    struct_acc = struct_hits / len(missions)
    result = {
        "n_missions": len(missions),
        "behavior_missing_goal_rate": round(behav_missing / len(missions), 6),
        "structure_missing_goal_rate": round(struct_missing / len(missions), 6),
        "behavior_emb_acc": round(behav_acc, 6),
        "structure_emb_acc": round(struct_acc, 6),
        "behavior_minus_structure_pp": round((behav_acc - struct_acc) * 100.0, 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
