"""Self-contained stratified probability-sampled checker evaluation with Horvitz-Thompson weighting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any


@dataclass(frozen=True)
class NoteRecord:
    item_id: int
    stratum: str
    reference_value: int
    stated_value: int
    note_text: str


STRATUM_INCLUSION_PROBS: dict[str, float] = {
    "stratum_a": 0.75,
    "stratum_b": 0.75,
    "stratum_c": 0.25,
    "stratum_d": 0.25,
}


def generate_incoming_stream(seed: int = 313) -> list[NoteRecord]:
    """Generate 320 incoming arithmetic notes across 4 strata (80 per stratum)."""
    rng = random.Random(seed)
    items: list[NoteRecord] = []
    idx = 0
    # True validity rates among locally consistent notes vary sharply by stratum
    valid_rates = {"stratum_a": 0.90, "stratum_b": 0.80, "stratum_c": 0.15, "stratum_d": 0.15}
    for stratum, v_rate in valid_rates.items():
        for k in range(80):
            a, b, fee = 10 + (k % 20), 4, 6
            ref = a * b - fee
            gross = a * b
            if rng.random() < v_rate:
                note = f"Step 1: {a} * {b} = {gross}\nStep 2: {gross} - {fee} = {ref}\nTotal: {ref}"
                stated = ref
            else:
                note = f"Step 1: {a} * {b} = {gross}\nTotal: {gross}"
                stated = gross
            items.append(NoteRecord(idx, stratum, ref, stated, note))
            idx += 1
    return items


_EQ_RE = re.compile(r"(\d+)\s*([*+\-])\s*(\d+)\s*=\s*(\d+)")


def check_local_equations(note_text: str) -> bool:
    matches = _EQ_RE.findall(note_text)
    if not matches:
        return False
    for a_s, op, b_s, c_s in matches:
        a, b, c = int(a_s), int(b_s), int(c_s)
        if (op == "*" and a * b != c) or (op == "+" and a + b != c) or (op == "-" and a - b != c):
            return False
    return True


def select_stratified_sample(items: list[NoteRecord], seed: int = 701) -> list[tuple[NoteRecord, float]]:
    """Prespecified unequal-probability stratified sample using ONLY stratum covariates."""
    rng = random.Random(seed)
    sampled: list[tuple[NoteRecord, float]] = []
    for stratum, prob in STRATUM_INCLUSION_PROBS.items():
        group = [it for it in items if it.stratum == stratum]
        k = max(1, int(round(len(group) * prob)))
        chosen = rng.sample(group, k)
        weight = len(group) / float(k)
        for it in chosen:
            sampled.append((it, weight))
    return sampled


def run_experiment(work_dir: Path | None = None, seed: int = 313) -> dict[str, Any]:
    all_items = generate_incoming_stream(seed=seed)
    sampled = select_stratified_sample(all_items, seed=seed + 388)

    # Exact Horvitz-Thompson ratio estimator of precision on the full incoming population
    weighted_pass = 0.0
    weighted_valid_pass = 0.0
    for it, w in sampled:
        if check_local_equations(it.note_text):
            weighted_pass += w
            if it.stated_value == it.reference_value:
                weighted_valid_pass += w

    ht_precision = weighted_valid_pass / max(1e-12, weighted_pass)
    result = {
        "n_incoming_total": len(all_items),
        "n_sampled": len(sampled),
        "ht_checker_pass_precision": round(ht_precision, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
