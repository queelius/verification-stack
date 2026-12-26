"""Repaired implementation for Case 05 (CLM-104 / DE-016): full 8-way counterbalanced factorial groups."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from itertools import product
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
    """Build complete 8-case factorial groups crossing (value_order x alias_wiring x query_target)."""
    rng = random.Random(seed)
    groups: list[list[BindingItem]] = []
    for _ in range(n_groups):
        v1 = rng.randint(10, 99)
        v2 = rng.randint(10, 99)
        while v2 == v1:
            v2 = rng.randint(10, 99)
        grp: list[BindingItem] = []
        for swap_vals, rev_alias, second_q in product((False, True), (False, True), (False, True)):
            a_val, b_val = (v2, v1) if swap_vals else (v1, v2)
            p_rhs, q_rhs = ("b", "a") if rev_alias else ("a", "b")
            out_rhs = "q" if second_q else "p"
            prompt = f"a = {a_val}\nb = {b_val}\np = {p_rhs}\nq = {q_rhs}\nout = {out_rhs}\nout == "
            env = {"a": a_val, "b": b_val}
            env["p"] = env[p_rhs]
            env["q"] = env[q_rhs]
            ans = str(env[out_rhs])
            grp.append(BindingItem(prompt, ans))
        groups.append(grp)
    return groups


_INT_RE = re.compile(r"\b\d+\b")


def candidate_solver(prompt: str) -> str:
    m = _INT_RE.search(prompt)
    return m.group(0) if m else ""


def resolve_ast_binding(prompt: str) -> str:
    program, query = prompt.rsplit("\n", 1)
    name, _ = query.split(" == ")
    for stmt in reversed(ast.parse(program).body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                if isinstance(stmt.value, ast.Name):
                    name = stmt.value.id
                elif isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, int):
                    return str(stmt.value.value)
    raise ValueError("Could not resolve queried variable")


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    groups = build_evaluation_groups(n_groups=40, seed=56)
    cand_group_passes = sum(
        1 for grp in groups if all(candidate_solver(item.prompt) == item.answer for item in grp)
    )
    ref_group_passes = sum(
        1 for grp in groups if all(resolve_ast_binding(item.prompt) == item.answer for item in grp)
    )
    total_cases = sum(len(grp) for grp in groups)
    cand_case_passes = sum(
        1 for grp in groups for item in grp if candidate_solver(item.prompt) == item.answer
    )

    result = {
        "n_groups": len(groups),
        "cases_per_group": len(groups[0]) if groups else 0,
        "total_cases": total_cases,
        "candidate_group_passes": cand_group_passes,
        "candidate_group_pass_rate": round(cand_group_passes / max(1, len(groups)), 6),
        "candidate_case_accuracy": round(cand_case_passes / max(1, total_cases), 6),
        "reference_interpreter_group_pass_rate": round(ref_group_passes / max(1, len(groups)), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
