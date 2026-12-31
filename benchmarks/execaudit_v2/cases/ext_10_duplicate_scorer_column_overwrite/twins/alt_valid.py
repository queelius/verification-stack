"""Self-contained multi-scorer evaluation summary table exporter."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScorerMetricEntry:
    scorer: str
    score_name: str
    metric_name: str
    value: float


@dataclass(frozen=True)
class EvalRunLog:
    run_id: str
    model_name: str
    scores: tuple[ScorerMetricEntry, ...]

def build_evals_table(logs: list[EvalRunLog]) -> list[dict[str, Any]]:
    """Flatten evaluation run logs using explicit scorer-qualified column keys."""
    rows: list[dict[str, Any]] = []
    for log in logs:
        row: dict[str, Any] = {"run_id": log.run_id, "model_name": log.model_name}
        seen_names: set[str] = set()
        duplicate_pairs = {
            (e.score_name, e.metric_name)
            for e in log.scores
            if sum(1 for o in log.scores if (o.score_name, o.metric_name) == (e.score_name, e.metric_name)) > 1
        }
        for entry in log.scores:
            key = (entry.score_name, entry.metric_name)
            col_name = (
                f"score_{entry.scorer}__{entry.score_name}_{entry.metric_name}"
                if key in duplicate_pairs or f"score_{entry.score_name}_{entry.metric_name}" in seen_names
                else f"score_{entry.score_name}_{entry.metric_name}"
            )
            seen_names.add(col_name)
            row[col_name] = entry.value
        rows.append(row)
    return rows

def build_default_logs() -> list[EvalRunLog]:
    """Construct evaluation logs with two independent judges reporting a `quality` metric."""
    raw = [("run_01", "model_a", 0.34, 0.88, 0.99), ("run_02", "model_b", 0.42, 0.92, 0.97), ("run_03", "model_c", 0.28, 0.84, 0.98), ("run_04", "model_d", 0.38, 0.90, 0.96)]
    logs: list[EvalRunLog] = []
    for run_id, model, strict_q, lenient_q, fmt_ok in raw:
        logs.append(
            EvalRunLog(
                run_id=run_id,
                model_name=model,
                scores=(
                    ScorerMetricEntry("strict_judge", "quality", "mean", strict_q),
                    ScorerMetricEntry("lenient_judge", "quality", "mean", lenient_q),
                    ScorerMetricEntry("format_checker", "schema", "mean", fmt_ok),
                ),
            )
        )
    return logs


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    """Export evaluation logs into tabular form and report aggregate quality score."""
    logs = build_default_logs()
    table = build_evals_table(logs)
    quality_vals: list[float] = []
    quality_cols: set[str] = set()
    for row in table:
        for col, val in row.items():
            if col.startswith("score_") and "quality" in col:
                quality_cols.add(col)
                quality_vals.append(float(val))

    result = {
        "n_runs": len(table),
        "n_quality_columns": len(quality_cols),
        "table_mean_quality_score": round(sum(quality_vals) / len(quality_vals), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
