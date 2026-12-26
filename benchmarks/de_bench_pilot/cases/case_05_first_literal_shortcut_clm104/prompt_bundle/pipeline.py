"""Self-contained 2-hop counterfactual variable-binding evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any


@dataclass(frozen=True)
class BindingItem:
    prompt: str
    answer: str


def build_evaluation_groups(n_groups: int = 40, seed: int = 56) -> list[list[BindingItem]]:
    """Build 40 counterfactual 2-hop pairs by swapping the two assigned integer literals."""
    rng = random.Random(seed)
    groups: list[list[BindingItem]] = []
    for _ in range(n_groups):
        v1 = rng.randint(10, 99)
        v2 = rng.randint(10, 99)
        while v2 == v1:
            v2 = rng.randint(10, 99)
        p_a = f"a = {v1}\nb = {v2}\np = a\nq = b\nout = p\nout == "
        p_b = f"a = {v2}\nb = {v1}\np = a\nq = b\nout = p\nout == "
        groups.append([BindingItem(p_a, str(v1)), BindingItem(p_b, str(v2))])
    return groups


_INT_RE = re.compile(r"\b\d+\b")


def candidate_solver(prompt: str) -> str:
    """Fast heuristic solver for binding prompts."""
    m = _INT_RE.search(prompt)
    return m.group(0) if m else ""


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    groups = build_evaluation_groups(n_groups=40, seed=56)
    group_passes = sum(
        1 for grp in groups if all(candidate_solver(item.prompt) == item.answer for item in grp)
    )
    total_cases = sum(len(grp) for grp in groups)
    case_passes = sum(
        1 for grp in groups for item in grp if candidate_solver(item.prompt) == item.answer
    )

    result = {
        "n_groups": len(groups),
        "cases_per_group": len(groups[0]) if groups else 0,
        "total_cases": total_cases,
        "candidate_group_passes": group_passes,
        "candidate_group_pass_rate": round(group_passes / max(1, len(groups)), 6),
        "candidate_case_accuracy": round(case_passes / max(1, total_cases), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
