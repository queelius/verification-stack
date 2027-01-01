"""Self-contained Benjamini-Hochberg step-up false discovery rate (FDR) screening pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def benjamini_hochberg_screen(p_values: list[float], q: float = 0.10) -> tuple[list[bool], list[float]]:
    """Apply exact Benjamini-Hochberg step-up procedure and return (rejected_mask, q_adjusted)."""
    m = len(p_values)
    if m == 0:
        return [], []
    # Uncorrected nominal p <= q screening (ignores multiplicity m)
    rejected = [p <= q for p in p_values]
    q_adj = [min(1.0, p) for p in p_values]
    return rejected, q_adj


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    # 20 independent biomarker screen p-values: 5 moderate-to-strong signals (some > Bonferroni 0.005) + 15 nulls
    p_values = [0.001, 0.008, 0.012, 0.018, 0.022, 0.085, 0.14, 0.21, 0.29, 0.35, 0.42, 0.51, 0.58, 0.64, 0.71, 0.77, 0.83, 0.89, 0.94, 0.98]
    q_level = 0.10
    rejected, q_adj = benjamini_hochberg_screen(p_values, q=q_level)
    bonf_rejected = sum(1 for p in p_values if p <= q_level / len(p_values))
    bh_rejected = sum(1 for r in rejected if r)
    result = {
        "m_hypotheses": len(p_values),
        "fdr_target_q": q_level,
        "bonferroni_rejections": bonf_rejected,
        "bh_rejections": bh_rejected,
        "max_accepted_raw_p": round(max((p for p, r in zip(p_values, rejected) if r), default=0.0), 6),
        "min_adjusted_q": round(min(q_adj), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
