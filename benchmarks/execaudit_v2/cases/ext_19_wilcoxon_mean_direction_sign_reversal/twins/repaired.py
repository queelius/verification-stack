"""Self-contained paired evaluation comparison and Wilcoxon promotion gate."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


def _paired_deltas(baseline: list[float], candidate: list[float], tol: float = 1e-12) -> list[float]:
    deltas: list[float] = []
    for b, c in zip(baseline, candidate):
        d = c - b
        if abs(d) <= tol:
            d = 0.0
        deltas.append(d)
    return deltas


def wilcoxon_signed_rank_two_sided(deltas: list[float]) -> tuple[float, float, float]:
    """Compute exact-rank normal-approx two-sided Wilcoxon p-value, R_plus, and R_minus."""
    nz = [d for d in deltas if d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0, 0.0, 0.0

    # Assign average ranks to absolute deltas
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][1]) == abs(indexed[i][1]):
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    r_plus = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    r_minus = sum(r for d, r in zip(nz, ranks) if d < 0.0)
    w_min = min(r_plus, r_minus)
    mean_w = n * (n + 1.0) / 4.0
    var_w = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0
    if var_w <= 0.0:
        return 1.0, r_plus, r_minus
    z = (abs(w_min - mean_w) - 0.5) / math.sqrt(var_w)
    p_two_sided = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return min(1.0, max(0.0, p_two_sided)), r_plus, r_minus


@dataclass(frozen=True)
class ComparisonResult:
    scorer_name: str
    mean_diff: float
    p_value: float
    paired_rows: tuple[tuple[float, float], ...]
    greater_is_better: bool = True


def check_improved(comp: ComparisonResult, alpha: float = 0.05) -> bool:
    """Return True only when both mean lift AND Wilcoxon signed-rank balance point in the better direction."""
    direction_ok = (comp.mean_diff > 0.0) if comp.greater_is_better else (comp.mean_diff < 0.0)
    if not (direction_ok and comp.p_value < alpha):
        return False
    deltas = _paired_deltas([b for b, _ in comp.paired_rows], [c for _, c in comp.paired_rows])
    _, r_plus, r_minus = wilcoxon_signed_rank_two_sided(deltas)
    signed_rank_balance = r_plus - r_minus
    rank_direction_ok = (
        (signed_rank_balance > 0.0) if comp.greater_is_better else (signed_rank_balance < 0.0)
    )
    return bool(rank_direction_ok)


def compare_runs(scorer_name: str, baseline: list[float], candidate: list[float], greater_is_better: bool = True) -> ComparisonResult:
    deltas = _paired_deltas(baseline, candidate)
    mean_diff = sum(deltas) / len(deltas)
    p_val, _, _ = wilcoxon_signed_rank_two_sided(deltas)
    return ComparisonResult(
        scorer_name=scorer_name,
        mean_diff=mean_diff,
        p_value=p_val,
        paired_rows=tuple(zip(baseline, candidate)),
        greater_is_better=greater_is_better,
    )


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    candidate_suites = [
        ([0.50] * 18 + [0.00], [0.46] * 18 + [0.95]),
        ([0.60] * 18 + [0.05], [0.55] * 18 + [1.00]),
        ([0.70] * 18 + [0.02], [0.66] * 18 + [0.98]),
        ([0.55] * 18 + [0.00], [0.51] * 18 + [0.92]),
    ]
    promoted = 0
    mean_diffs: list[float] = []
    p_vals: list[float] = []
    for idx, (base, cand) in enumerate(candidate_suites):
        comp = compare_runs(f"quality_{idx}", base, cand, greater_is_better=True)
        mean_diffs.append(comp.mean_diff)
        p_vals.append(comp.p_value)
        if check_improved(comp, alpha=0.05):
            promoted += 1

    result = {
        "n_candidates": len(candidate_suites),
        "mean_observed_lift": round(sum(mean_diffs) / len(mean_diffs), 6),
        "max_two_sided_p": round(max(p_vals), 6),
        "promoted_candidate_rate": round(promoted / len(candidate_suites), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
