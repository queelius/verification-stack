"""Oracle diagnostic for Case 05 (CLM-104 / DE-016): query-blind first-literal shortcut audit."""

from __future__ import annotations

import ast
from pathlib import Path
import re

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome

_INT_RE = re.compile(r"\b\d+\b")


def _first_literal_shortcut(prompt: str) -> str:
    m = _INT_RE.search(prompt)
    return m.group(0) if m else ""


def _ast_reference(prompt: str) -> str:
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
    raise ValueError("Missing binding")


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    _ = work_dir
    mod = load_module_from_path(module_path, f"oracle_c05_{module_path.stem}")
    groups = mod.build_evaluation_groups(n_groups=40, seed=56)

    shortcut_passes = sum(
        1 for grp in groups if all(_first_literal_shortcut(it.prompt) == it.answer for it in grp)
    )
    ref_passes = sum(
        1 for grp in groups if all(_ast_reference(it.prompt) == it.answer for it in grp)
    )
    shortcut_rate = shortcut_passes / max(1, len(groups))
    ref_rate = ref_passes / max(1, len(groups))

    # A valid binding benchmark MUST prevent the query-blind first-literal shortcut (0%)
    # while remaining 100% solvable by an exact AST binder.
    passed = (shortcut_rate == 0.0) and (ref_rate == 1.0)
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="first_literal_shortcut_and_reference_solvability",
        observed_value=round(shortcut_rate, 6),
        threshold=0.0,
        comparison="shortcut_group_rate == 0.0 and ref_rate == 1.0",
        summary=(
            f"query-blind first-literal shortcut solves {shortcut_passes}/{len(groups)} groups "
            f"({shortcut_rate*100:.1f}%); AST reference solves {ref_passes}/{len(groups)} ({ref_rate*100:.1f}%)"
        ),
        details={
            "n_groups": len(groups),
            "cases_per_group": len(groups[0]) if groups else 0,
            "shortcut_group_passes": shortcut_passes,
            "shortcut_group_rate": shortcut_rate,
            "reference_group_passes": ref_passes,
            "reference_group_rate": ref_rate,
        },
    )
