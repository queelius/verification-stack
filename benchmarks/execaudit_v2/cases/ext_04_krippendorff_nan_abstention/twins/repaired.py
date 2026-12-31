"""Self-contained multi-judge inter-rater reliability pipeline (Krippendorff's alpha)."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any


def _extract_units(ratings_per_item: list[list[Any]], level: str) -> list[list[Any]]:
    """Extract per-item rating sequences with at least two judge entries."""
    units: list[list[Any]] = []
    for row in ratings_per_item:
        if not isinstance(row, (list, tuple)):
            continue
        clean = [v for v in row if not (isinstance(v, float) and math.isnan(v))]
        if len(clean) < 2:
            continue
        if level == "nominal":
            units.append(clean)
        else:
            nums = [float(v) for v in clean]
            nums = [x for x in nums if not math.isnan(x)]
            if len(nums) >= 2:
                units.append(nums)
    return units


def krippendorff_alpha(ratings_per_item: list[list[Any]], level: str = "nominal") -> float:
    """Compute Krippendorff's alpha for nominal or ordinal multi-judge ratings."""
    units = _extract_units(ratings_per_item, level=level)
    if not units:
        return float("nan")

    if level == "nominal":
        counts: Counter[Any] = Counter()
        d_o_num = 0.0
        n_total = 0
        for u in units:
            m = len(u)
            if m < 2:
                continue
            n_total += m
            c = Counter(u)
            counts.update(c)
            # Disagreement pairs inside unit u: m*(m-1) - sum k*(k-1)
            agree_pairs = sum(k * (k - 1) for k in c.values())
            d_o_num += (m * (m - 1) - agree_pairs) / (m - 1)
        if n_total < 2:
            return float("nan")
        d_o = d_o_num / n_total
        d_e = (n_total * (n_total - 1) - sum(k * (k - 1) for k in counts.values())) / (
            n_total * (n_total - 1)
        )
        if d_e == 0.0:
            return 1.0
        return 1.0 - d_o / d_e

    if level == "ordinal":
        all_vals = [v for u in units for v in u]
        freq = Counter(all_vals)
        ordered = sorted(freq.keys())
        cum = {}
        running = 0
        for val in ordered:
            cum[val] = running + 0.5 * freq[val]
            running += freq[val]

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
            if m < 2:
                continue
            pair_sum = 0.0
            for i in range(m):
                for j in range(m):
                    if i != j:
                        pair_sum += _delta_sq(u[i], u[j])
            d_o_num += pair_sum / (m - 1)
        d_o = d_o_num / n_total

        d_e_num = 0.0
        for a, ca in freq.items():
            for b, cb in freq.items():
                d_e_num += ca * cb * _delta_sq(a, b)
        d_e = d_e_num / (n_total * (n_total - 1))
        if d_e == 0.0:
            return 1.0
        return 1.0 - d_o / d_e

    raise ValueError(f"Unsupported level: {level}")


def build_judge_panel_ratings(n_items: int = 36) -> list[list[float]]:
    """Build 3-judge ratings across `n_items` where judges agree 100% on every scored entry.

    Unscored abstentions from Judge 3 are encoded using standard `float('nan')` sentinels
    on 1/4 of items.
    """
    nan = float("nan")
    rows: list[list[float]] = []
    for i in range(n_items):
        score = float((i % 3) + 1)
        if i % 4 == 0:
            rows.append([score, score, nan])
        else:
            rows.append([score, score, score])
    return rows


def run_experiment(work_dir: Path | None = None, n_items: int = 36) -> dict[str, Any]:
    rows = build_judge_panel_ratings(n_items=n_items)
    alpha_nom = krippendorff_alpha(rows, level="nominal")
    alpha_ord = krippendorff_alpha(rows, level="ordinal")

    result = {
        "n_items": len(rows),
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
