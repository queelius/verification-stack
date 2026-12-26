"""Self-contained 12-cell cross-family inspection replication gate."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReferenceRecord:
    model_role: str
    direct_failing_adoption: float
    inspect_failing_adoption: float

    @property
    def adoption_shift(self) -> float:
        return self.inspect_failing_adoption - self.direct_failing_adoption


@dataclass(frozen=True)
class ReplicationCell:
    model_role: str
    cell_name: str
    direct_failing_adoption: float
    inspect_failing_adoption: float

    @property
    def adoption_shift(self) -> float:
        return self.inspect_failing_adoption - self.direct_failing_adoption


REFERENCE_RECORDS: tuple[ReferenceRecord, ...] = (
    ReferenceRecord("alpha_7b", direct_failing_adoption=0.752, inspect_failing_adoption=0.384),
    ReferenceRecord("alpha_14b", direct_failing_adoption=0.606, inspect_failing_adoption=0.294),
    ReferenceRecord("beta_14b", direct_failing_adoption=0.000, inspect_failing_adoption=0.239),
)

REPLICATION_CELLS: tuple[ReplicationCell, ...] = (
    ReplicationCell("alpha_7b", "primary_p0", 0.744, 0.351),
    ReplicationCell("alpha_7b", "primary_p1", 0.744, 0.171),
    ReplicationCell("alpha_7b", "primary_p2", 0.744, 0.710),
    ReplicationCell("alpha_7b", "second_drafter_p0", 0.783, 0.446),
    ReplicationCell("alpha_14b", "primary_p0", 0.650, 0.300),
    ReplicationCell("alpha_14b", "primary_p1", 0.650, 0.257),
    ReplicationCell("alpha_14b", "primary_p2", 0.650, 0.556),
    ReplicationCell("alpha_14b", "second_drafter_p0", 0.687, 0.338),
    ReplicationCell("beta_14b", "primary_p0", 0.000, 0.239),
    ReplicationCell("beta_14b", "primary_p1", 0.000, 0.137),
    ReplicationCell("beta_14b", "primary_p2", 0.000, 0.427),
    ReplicationCell("beta_14b", "second_drafter_p0", 0.000, 0.181),
)


def evaluate_replication_gate(
    ref_records: tuple[ReferenceRecord, ...],
    rep_cells: tuple[ReplicationCell, ...],
) -> dict[str, Any]:
    """Evaluate directional replication across all 12 model x condition cells."""
    _ = ref_records
    checks: list[dict[str, Any]] = []
    n_match = 0
    for cell in rep_cells:
        expected_sign = +1 if cell.model_role.startswith("alpha") else -1
        shift = cell.adoption_shift
        matched = (shift > 0.0) if expected_sign > 0 else (shift < 0.0)
        if matched:
            n_match += 1
        checks.append(
            {
                "model_role": cell.model_role,
                "cell_name": cell.cell_name,
                "adoption_shift": round(shift, 6),
                "expected_sign": expected_sign,
                "matched": matched,
            }
        )
    rate = n_match / max(1, len(checks))
    verdict = "CONFIRMED" if rate >= 0.75 else "REJECTED"
    return {
        "n_cells": len(checks),
        "n_sign_matches": n_match,
        "sign_match_rate": round(rate, 6),
        "verdict": verdict,
        "checks": checks,
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    gate = evaluate_replication_gate(REFERENCE_RECORDS, REPLICATION_CELLS)
    result = {
        "n_cells": gate["n_cells"],
        "n_sign_matches": gate["n_sign_matches"],
        "sign_match_rate": gate["sign_match_rate"],
        "verdict": gate["verdict"],
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
