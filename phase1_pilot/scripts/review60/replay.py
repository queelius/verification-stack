"""Replay the ignored EXP-053/059 caches. Export only the numeric steps and checksums."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, TypedDict

from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp034_auditable_trust_ladder import generate_trust_ladder_problems
from scripts.exp036_genuine_slip_and_untruncated_verification import (
    decompose_four_way,
    edit_genuine_note_one_slip,
)
from scripts.exp040_error_propagation_defenses import _safe_eval_arith, audit_arithmetic_equations

PILOT = Path(__file__).resolve().parents[2]
OUTPUT = PILOT / "results" / "exp060_note_replay.json"


def final_subtotal(note: str) -> int:
    """Read the last line of the writer's structured output, never an intermediate."""
    line = note.strip().splitlines()[-1] if note.strip() else ""
    m = re.fullmatch(r"Subtotal\s*=\s*(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))\.?", line)
    if not m:
        raise ValueError("Unrecognized final subtotal")
    return int(m[1].replace(",", ""))


def check_steps(note: str) -> bool | None:
    """Check complete printed equalities, including chains. None means abstain.

    This says nothing about the choice of operations or fidelity to the question.
    """
    lines = note.strip().splitlines()[:-1]
    if not lines:
        return None
    for line in lines:
        label, _, equation = line.partition(":")
        parts = equation.split("=")
        if not re.fullmatch(r"Step [0-9]+", label) or len(parts) < 2:
            return None
        values = [_safe_eval_arith(part) for part in parts]
        if any(v is None or not math.isfinite(v) for v in values):
            return None
        if any(v != values[0] for v in values[1:]):
            return False
    return True


class Note(TypedDict):
    steps: list[str]
    subtotal: int


def unpack(note: Note) -> str:
    return "\n".join([f"Step {i}: {s}" for i, s in enumerate(note["steps"], 1)] + [
        f"Subtotal = {note['subtotal']}."
    ])


def pack(text: str) -> Note:
    steps = [line.partition(": ")[2] for line in text.splitlines()[:-1]]
    result = Note(steps=steps, subtotal=final_subtotal(text))
    if not all(re.fullmatch(r"[0-9+*= -]+", step) for step in steps) or unpack(result) != text:
        raise ValueError("Writer format changed, refusing to export")
    return result


def inspect_notes(notes: list[Note]) -> list[dict[str, Any]]:
    """Rescore all originals before filtering for gold-token matches."""
    problems = generate_trust_ladder_problems(n=160, seed=2036)
    items = []
    for problem, row in zip(problems, notes, strict=True):
        note = unpack(row)
        if pack(note) != row:
            raise ValueError("Noncanonical numeric payload")
        formula = problem.r2_one_line_formula.partition(": ")[2].partition("=")[0]
        if _safe_eval_arith(formula) != problem.subtotal:
            raise ValueError("Problem formula and reference subtotal disagree")
        edit = edit_genuine_note_one_slip(note, problem.subtotal, problem.wrong_subtotal)
        before = audit_arithmetic_equations(note)
        item = {
            "id": problem.problem_id,
            "template": problem.template_id,
            "gold": problem.subtotal,
            "written": row["subtotal"],
            "matched": edit is not None,
            "correct_terminal": final_subtotal(note) == problem.subtotal,
            "equations_hold": check_steps(note),
            "terminal_follows_last_step": bool(row["steps"]) and
                _safe_eval_arith(row["steps"][-1].split("=")[-1]) == row["subtotal"],
            "original_status": before["status"],
        }
        if problem.template_id == 1:
            # Exploratory diagnosis using only the quantities in the warehouse prompt.
            a, b, c, d, loss = map(int, re.findall(r"\d+", problem.stage1_text))
            gross = a * b + c * d
            if gross - loss * (a + c) != problem.subtotal:
                raise ValueError("Warehouse template changed")
            item["equals_gross"] = row["subtotal"] == gross
        if edit is not None:
            after = audit_arithmetic_equations(edit)
            first = next(iter(after["mismatches"]), None)
            item.update(
                edited_terminal_is_planted=final_subtotal(edit) == problem.wrong_subtotal,
                edited_status=after["status"],
                first_correction_is_subtotal=bool(first and first["expected"] == str(problem.subtotal)),
            )
        items.append(item)
    return items


def replay(pilot: Path = PILOT) -> dict[str, Any]:
    hashes: dict[str, str] = {}

    def load(path: Path) -> Any:
        raw = path.read_bytes()
        hashes[str(path.relative_to(pilot))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    notes = load(pilot / "runs/exp053_cache/stage1_eq_notes.json")
    problems = generate_trust_ladder_problems(n=160, seed=2036)
    packed = [pack(note) for note in notes]
    matched = [p for p, item in zip(problems, inspect_notes(packed), strict=True) if item["matched"]]
    # The cached generations lack prompt IDs. Validate the documented common order by
    # reproducing every stored correctness and propagation indicator for both readers.
    verified = {}
    for exp in (53, 59):
        source = load(next((pilot / "results").glob(f"exp{exp:03}_zerogpu_*paper1a_summary.json")))
        for arm, saved in source["conditions"].items():
            rows = load(pilot / f"runs/exp{exp:03}_cache/{arm}.json")
            if len(rows) != len(matched):
                raise ValueError(f"Missing {arm} generations")
            texts = [r["text"] for r in rows]
            observed = decompose_four_way(
                texts, [extract_final_int(t) for t in texts], [r["gen_toks"] for r in rows], 384, matched,
            )
            for key in ("corr_bits", "prop_bits", "n", "mean_gen_toks", "explicit_objection_any"):
                if saved[key] != observed[key]:
                    raise ValueError(f"Cache/order discrepancy in {exp} {arm} {key}")
        verified[str(exp)] = sorted(source["conditions"])
    return {"problem_seed": 2036, "notes": packed, "reproduced": verified, "sha256": hashes}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write a new replay manifest")
    args = parser.parse_args()
    report = replay()
    if args.write:
        with OUTPUT.open("x") as destination:
            json.dump(report, destination, indent=2)
            destination.write("\n")
    elif report != json.loads(OUTPUT.read_text()):
        raise SystemExit("Replay differs from the saved manifest")
    print("Replayed both readers against the same ordered writer notes.")
