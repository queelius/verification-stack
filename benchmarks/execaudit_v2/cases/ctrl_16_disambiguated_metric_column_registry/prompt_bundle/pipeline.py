"""Self-contained clinical sensor alert telemetry table builder with column disambiguation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AlertProbeMetric:
    probe_name: str
    stat_name: str
    value: float


def flatten_probe_records(records: list[AlertProbeMetric]) -> dict[str, float]:
    """Flatten repeated probe-stat pairs into unique table columns preserving every value."""
    table: dict[str, float] = {}
    counts: dict[str, int] = {}
    for rec in records:
        base = f"{rec.probe_name}/{rec.stat_name}"
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        col = base if idx == 0 else f"{base}__{idx}"
        table[col] = rec.value
    return table


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    # Two independent clinical alarm detectors share the same base name "sensitivity"
    records = [
        AlertProbeMetric("sensitivity", "mean", 0.42),
        AlertProbeMetric("sensitivity", "mean", 0.88),
        AlertProbeMetric("specificity", "mean", 0.74),
    ]
    flat = flatten_probe_records(records)
    mean_all = sum(flat.values()) / len(flat)
    result = {
        "n_input_metrics": len(records),
        "n_table_columns": len(flat),
        "mean_recorded_metric": round(mean_all, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
