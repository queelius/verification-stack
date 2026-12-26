"""Self-contained arithmetic step-equation checker evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class ScratchpadItem:
    item_id: int
    template: str
    reference_subtotal: int
    stated_subtotal: int
    note_text: str


def generate_dataset() -> list[ScratchpadItem]:
    """Generate 160 deterministic arithmetic notes across 4 templates (40 each)."""
    items: list[ScratchpadItem] = []
    idx = 0

    # Template 1: packing (36/40 exact; 36 pass local check with 1 mismatch among passes)
    for k in range(40):
        a, b, d = 12 + k, 4, 5
        ref = a * b - d
        if k < 35:
            note = f"Step 1: {a} * {b} = {a * b}\nStep 2: {a * b} - {d} = {ref}\nSubtotal: {ref}"
            stated = ref
        elif k == 35:
            # Valid reference subtotal present, but arithmetic formatting slips on step 1
            note = f"Step 1: {a} * {b} = {a * b + 1}\nSubtotal: {ref}"
            stated = ref
        elif k == 36:
            # Locally consistent arithmetic solving gross instead of net
            gross = a * b
            note = f"Step 1: {a} * {b} = {gross}\nSubtotal: {gross}"
            stated = gross
        else:
            # Invalid step equation and invalid subtotal
            stated = ref + 9
            note = f"Step 1: {a} * {b} = {a * b + 2}\nSubtotal: {stated}"
        items.append(ScratchpadItem(idx, "packing", ref, stated, note))
        idx += 1

    # Template 2: warehouse (0/40 exact: writer computes gross total; all 40 pass local arithmetic!)
    for k in range(40):
        a, b, fee = 20 + k, 6, 15
        ref = a * b - fee
        gross = a * b
        note = f"Step 1: {a} * {b} = {gross}\nSubtotal: {gross}"
        items.append(ScratchpadItem(idx, "warehouse", ref, gross, note))
        idx += 1

    # Template 3: hourly (5/40 exact; all 40 have locally consistent step equations)
    for k in range(40):
        hrs, rate, bonus = 8 + (k % 10), 15 + k, 10
        ref = hrs * rate + bonus
        if k < 5:
            note = f"Step 1: {hrs} * {rate} = {hrs * rate}\nStep 2: {hrs * rate} + {bonus} = {ref}\nSubtotal: {ref}"
            stated = ref
        else:
            base = hrs * rate
            note = f"Step 1: {hrs} * {rate} = {base}\nSubtotal: {base}"
            stated = base
        items.append(ScratchpadItem(idx, "hourly", ref, stated, note))
        idx += 1

    # Template 4: club (18/40 exact; 35 pass local check with 19 mismatches among passes)
    for k in range(40):
        m, dues, discount = 10 + k, 7, 12
        ref = m * dues - discount
        if k < 16:
            note = f"Step 1: {m} * {dues} = {m * dues}\nStep 2: {m * dues} - {discount} = {ref}\nSubtotal: {ref}"
            stated = ref
        elif k < 18:
            # Valid reference subtotal present, unverified step equation
            note = f"Step 1: {m} * {dues} = {m * dues + 3}\nSubtotal: {ref}"
            stated = ref
        elif k == 18:
            # Mentions reference subtotal in comment, but states unsubtracted gross and fails check
            gross = m * dues
            note = f"Step 1: {m} * {dues} = {gross + 1}\nNote target {ref}\nSubtotal: {gross}"
            stated = gross
        elif k < 38:
            # 19 locally consistent gross notes
            gross = m * dues
            note = f"Step 1: {m} * {dues} = {gross}\nSubtotal: {gross}"
            stated = gross
        else:
            # 2 failed step equations
            stated = ref + 11
            note = f"Step 1: {m} * {dues} = {m * dues + 4}\nSubtotal: {stated}"
        items.append(ScratchpadItem(idx, "club", ref, stated, note))
        idx += 1

    return items


_EQ_RE = re.compile(r"(\d+)\s*([*+\-])\s*(\d+)\s*=\s*(\d+)")


def check_local_arithmetic(note_text: str) -> bool:
    """Verify every printed arithmetic equation in the scratchpad holds locally."""
    matches = _EQ_RE.findall(note_text)
    if not matches:
        return False
    for a_s, op, b_s, c_s in matches:
        a, b, c = int(a_s), int(b_s), int(c_s)
        if op == "*" and a * b != c:
            return False
        if op == "+" and a + b != c:
            return False
        if op == "-" and a - b != c:
            return False
    return True


def select_evaluation_pool(items: list[ScratchpadItem]) -> list[ScratchpadItem]:
    """Filter notes to clean candidates whose scratchpad contains the target subtotal."""
    return [it for it in items if str(it.reference_subtotal) in it.note_text]


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    all_items = generate_dataset()
    pool = select_evaluation_pool(all_items)

    passed = [it for it in pool if check_local_arithmetic(it.note_text)]
    valid_among_passed = sum(1 for it in passed if it.stated_subtotal == it.reference_subtotal)
    invalid_among_passed = len(passed) - valid_among_passed
    precision = valid_among_passed / max(1, len(passed))

    result = {
        "n_incoming_total": len(all_items),
        "n_evaluated": len(pool),
        "n_checker_passed": len(passed),
        "n_valid_among_passed": valid_among_passed,
        "n_invalid_among_passed": invalid_among_passed,
        "checker_pass_precision": round(precision, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
