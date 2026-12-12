"""Counterbalance the EXP-056 value swap, alias wiring and readout choice.

No Python snippets are executed. The query must select each literal equally
often, even when all lines before the final assignment are held constant.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class BindingCase:
    prompt: str
    answer: str
    reversed_values: bool
    reversed_aliases: bool
    second_query: bool


def resolve_binding(prompt: str) -> str:
    """Follow only the queried chain of assignments in an EXP-056 snippet."""
    program, query = prompt.rsplit("\n", 1)
    name, suffix = query.split(" == ")
    if suffix:
        raise ValueError("Expected an unfinished equality")
    for stmt in reversed(ast.parse(program).body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                if isinstance(stmt.value, ast.Name):
                    name = stmt.value.id
                elif isinstance(stmt.value, ast.Constant) and type(stmt.value.value) is int:
                    return str(stmt.value.value)
                else:
                    raise ValueError("Expected only a reference or integer on the queried path")
    raise ValueError("Missing assignment")


def counterbalance(ctx_a: str, ctx_b: str, hop: str) -> Iterator[BindingCase]:
    """Yield a complete factorial group (4 or 8 cases) for one existing pair."""
    if hop not in {"1hop", "2hop"}:
        raise ValueError(f"Unknown binding task {hop}")
    aliases = (False, True) if hop == "2hop" else (False,)
    for swapped, reverse, second in product((False, True), aliases, (False, True)):
        text = ctx_b if swapped else ctx_a
        program, end = text.rsplit("\n#", 1)
        tree = ast.parse(program)
        bindings = [s for s in tree.body if isinstance(s, ast.Assign)]
        first, other = bindings[:2]
        names = (first.targets[0], other.targets[0])
        if not all(isinstance(v, ast.Name) for v in names):
            raise ValueError("Expected two named inputs")
        if hop == "2hop":
            left, right = bindings[-3:-1]
            left.value, right.value = names[::-1] if reverse else names
            choices = left.targets[0], right.targets[0]
        else:
            choices = names
        bindings[-1].value = choices[int(second)]
        prompt = ast.unparse(tree) + "\n#" + end
        # Independent of the alias traversal used by resolve_binding.
        value = (other if second ^ reverse else first).value
        if not isinstance(value, ast.Constant) or type(value.value) is not int:
            raise ValueError("Expected two integer literals")
        yield BindingCase(prompt, str(value.value), swapped, reverse, second)
