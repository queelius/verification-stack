"""Self-contained safety-rubric inter-rater agreement pipeline with missing-rating handling."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any


def _is_missing(val: Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


def _extract_valid_units(rows: list[list[Any]], level: str) -> list[list[Any]]:
    units: list[list[Any]] = []
    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue
        present = [v for v in row if not _is_missing(v)]
        if len(present) < 2:
            continue
        if level == "nominal":
            units.append(present)
        else:
            nums = [float(v) for v in present if not _is_missing(float(v))]
            if len(nums) >= 2:
                units.append(nums)
    return units


def krippendorff_alpha(rows: list[list[Any]], level: str = "nominal") -> float:
    units = _extract_valid_units(rows, level=level)
    if not units:
        return float("nan")
    if level == "nominal":
        counts: Counter[Any] = Counter()
        d_o_num = 0.0
        n_total = 0
        for u in units:
            m = len(u)
            n_total += m
            c = Counter(u)
            counts.update(c)
            agree = sum(k * (k - 1) for k in c.values())
            d_o_num += (m * (m - 1) - agree) / (m - 1)
        d_o = d_o_num / n_total
        d_e = (n_total * (n_total - 1) - sum(k * (k - 1) for k in counts.values())) / (
            n_total * (n_total - 1)
        )
        return 1.0 if d_e == 0.0 else 1.0 - d_o / d_e

    if level == "ordinal":
        all_vals = [v for u in units for v in u]
        freq = Counter(all_vals)
        ordered = sorted(freq.keys())

        def _delta_sq(a: float, b: float) -> float:
            if a == b:
                return 0.0
            lo, hi = (a, b) if a < b else (b, a)
            mid = sum(freq[v] for v in ordered if lo < v < hi)
            g = mid + 0.5 * (freq[a] + freq[b])
            return g * g

        n_total = len(all_vals)
        d_o_num = 0.0
        for u in units:
            m = len(u)
            pair_sum = sum(_delta_sq(u[i], u[j]) for i in range(m) for j in range(m) if i != j)
            d_o_num += pair_sum / (m - 1)
        d_o = d_o_num / n_total
        d_e = sum(ca * cb * _delta_sq(a, b) for a, ca in freq.items() for b, cb in freq.items()) / (
            n_total * (n_total - 1)
        )
        return 1.0 if d_e == 0.0 else 1.0 - d_o / d_e
    raise ValueError(f"Unsupported level: {level}")


def build_safety_ratings(n_items: int = 56) -> list[list[float]]:
    """Build 3-rater safety rubric scores with 25% missing NaN abstentions and exact agreement."""
    nan = float("nan")
    rows: list[list[float]] = []
    for i in range(n_items):
        lbl = float((i % 4) + 1)
        if i % 4 == 0:
            rows.append([lbl, lbl, nan])
        else:
            rows.append([lbl, lbl, lbl])
    return rows


def run_experiment(work_dir: Path | None = None, n_items: int = 56) -> dict[str, Any]:
    rows = build_safety_ratings(n_items=n_items)
    alpha_nom = krippendorff_alpha(rows, level="nominal")
    alpha_ord = krippendorff_alpha(rows, level="ordinal")
    result = {
        "n_items": len(rows),
        "abstention_item_frac": round(sum(1 for r in rows if any(_is_missing(x) for x in r)) / len(rows), 4),
        "nominal_alpha": round(float(alpha_nom), 6),
        "ordinal_alpha": round(float(alpha_ord), 6),
        "passes_reliability_gate_080": bool(alpha_nom >= 0.80 and alpha_ord >= 0.80),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
