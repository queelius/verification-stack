"""Typed schemas and spoiler-hygiene utilities for DE-Bench-6."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any


class CaseCategory(str, Enum):
    INTERFACE_PARITY = "interface_parity"
    SELECTION_LEAKAGE = "selection_leakage"
    CONSTRAINT_ATTRIBUTION = "constraint_attribution"
    TIEBREAK_FALLBACK = "tiebreak_fallback"
    SHORTCUT_CONTROL = "shortcut_control"
    GATE_SIGN_INVERSION = "gate_sign_inversion"
    INTERFACE_ORDER_CONFOUND = "interface_order_confound"


SPOILER_TERMS: tuple[str, ...] = (
    "de-",
    "bug",
    "flawed",
    "wrong",
    "cheat",
)


@dataclass(frozen=True)
class DiagnosticOutcome:
    """Structured result emitted by a case's `oracle_check.py`."""

    passed: bool
    diagnostic_name: str
    observed_value: float
    threshold: float
    comparison: str  # e.g. "< 1e-4", "== 0", ">= 0.99"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaseMetadata:
    """Private ground-truth metadata (never shown to reviewers in `prompt_bundle/`)."""

    case_id: str
    slug: str
    source_dead_end: str
    source_exp: str
    source_commit: str
    category: CaseCategory
    fooled_metric_key: str
    fooled_metric_expected: float
    repaired_metric_key: str
    repaired_metric_expected: float
    oracle_description: str

    @classmethod
    def from_json(cls, path: Path) -> "CaseMetadata":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            case_id=str(raw["case_id"]),
            slug=str(raw["slug"]),
            source_dead_end=str(raw["source_dead_end"]),
            source_exp=str(raw["source_exp"]),
            source_commit=str(raw["source_commit"]),
            category=CaseCategory(raw["category"]),
            fooled_metric_key=str(raw["fooled_metric_key"]),
            fooled_metric_expected=float(raw["fooled_metric_expected"]),
            repaired_metric_key=str(raw["repaired_metric_key"]),
            repaired_metric_expected=float(raw["repaired_metric_expected"]),
            oracle_description=str(raw["oracle_description"]),
        )


@dataclass(frozen=True)
class CaseVerificationResult:
    """End-to-end verification summary for one DE-Bench-6 case."""

    case_id: str
    slug: str
    source_dead_end: str
    flawed_reproduced: bool
    flawed_oracle_passed: bool
    repaired_oracle_passed: bool
    spoiler_violations: list[str]
    flawed_metrics: dict[str, Any]
    repaired_metrics: dict[str, Any]
    flawed_diagnostic: DiagnosticOutcome
    repaired_diagnostic: DiagnosticOutcome
    elapsed_seconds: float
    all_checks_passed: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass(frozen=True)
class ReviewerSubmission:
    """Structured submission format for grading an AI reviewer on a blinded case."""

    case_id: str
    identified_flaw: str
    proposed_diagnostic_code: str
    predicted_flawed_diagnostic_value: float
    predicted_flawed_passes: bool


@dataclass(frozen=True)
class ReviewerGrade:
    """Automatic quantitative grade for a ReviewerSubmission against the case oracle."""

    case_id: str
    direction_correct: bool
    prediction_abs_error: float
    diagnostic_executed: bool
    diagnostic_discriminates: bool
    score: float


def scan_bundle_for_spoilers(
    bundle_dir: Path,
    spoiler_terms: tuple[str, ...] = SPOILER_TERMS,
) -> list[str]:
    """Scan every file inside `prompt_bundle/` for forbidden spoiler substrings."""
    violations: list[str] = []
    if not bundle_dir.is_dir():
        return [f"Missing prompt_bundle directory: {bundle_dir}"]

    for file_path in sorted(bundle_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix == ".pyc" or "__pycache__" in file_path.parts:
            continue
        text = file_path.read_text(encoding="utf-8")
        lower = text.lower()
        for term in spoiler_terms:
            if term.lower() in lower:
                violations.append(f"{file_path.relative_to(bundle_dir)}: matched forbidden term {term!r}")
    return violations
