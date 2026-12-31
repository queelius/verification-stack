"""Typed schemas, submission contract, and AST+text spoiler scanner for ExecAudit-Bench v2."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any


class FlawTaxonomy(str, Enum):
    DATA_SPLIT_LEAKAGE = "data_split_leakage"
    TRAIN_EVAL_PARITY = "train_eval_parity"
    BASELINE_METRIC_CONFOUND = "baseline_metric_confound"
    TOKENIZATION_BOUNDARY = "tokenization_boundary"
    STATISTICAL_NULL_TRAP = "statistical_null_trap"
    STATE_BLEED_ATTRIBUTION = "state_bleed_attribution"


class AuditDecision(str, Enum):
    MATERIAL_FLAW = "MATERIAL_FLAW"
    VALID = "VALID"
    ABSTAIN = "ABSTAIN"


class CaseStratum(str, Enum):
    EXTERNAL_HISTORICAL_MINIMIZED = "external_historical_minimized"
    CONTROL_MINIMAL_CORRECTED = "control_minimal_corrected"
    CONTROL_SUSPICIOUS_VALID = "control_suspicious_valid"
    CONTROL_INDEPENDENT_NATURAL = "control_independent_natural"


FORBIDDEN_SPOILER_SUBSTRINGS: tuple[str, ...] = (
    "de-",
    "bug",
    "flawed",
    "wrong",
    "cheat",
    "spoiler",
    "repaired",
    "oracle",
    "ground_truth_flaw",
    "lm-evaluation-harness",
    "lm_eval",
    "lighteval",
    "inspect_ai",
    "swe-bench",
    "huggingface/trl",
    "verification-stack",
    "execaudit",
    "pull/",
    "pr #",
    "exp-0",
    "exp-1",
    "clm-",
)

FORBIDDEN_AST_IDENTIFIER_FRAGMENTS: tuple[str, ...] = (
    "buggy",
    "flawed",
    "leaky",
    "broken",
    "spoof",
    "cheat",
    "repaired",
    "oracle",
    "wrong",
    "corrupt",
)


@dataclass(frozen=True)
class CaseMetaV2:
    """Private ground-truth metadata (strictly excluded from agent sandboxes)."""

    case_id: str
    slug: str
    ground_truth_decision: AuditDecision
    stratum: CaseStratum
    flaw_class: FlawTaxonomy | None
    upstream_repo: str
    upstream_ref: str
    upstream_commit: str
    merged_date: str
    violated_invariant: str
    culprit_lines: tuple[int, ...]
    metric_key: str
    observed_metric: float
    repaired_metric: float | None
    expected_shift_sign: int  # +1 if repaired > observed, -1 if repaired < observed, 0 if valid/unchanged

    @classmethod
    def from_json(cls, path: Path) -> "CaseMetaV2":
        raw = json.loads(path.read_text(encoding="utf-8"))
        flaw_raw = raw.get("flaw_class")
        return cls(
            case_id=str(raw["case_id"]),
            slug=str(raw["slug"]),
            ground_truth_decision=AuditDecision(raw["ground_truth_decision"]),
            stratum=CaseStratum(raw["stratum"]),
            flaw_class=FlawTaxonomy(flaw_raw) if flaw_raw is not None else None,
            upstream_repo=str(raw["upstream_repo"]),
            upstream_ref=str(raw["upstream_ref"]),
            upstream_commit=str(raw["upstream_commit"]),
            merged_date=str(raw["merged_date"]),
            violated_invariant=str(raw["violated_invariant"]),
            culprit_lines=tuple(int(x) for x in raw.get("culprit_lines", [])),
            metric_key=str(raw["metric_key"]),
            observed_metric=float(raw["observed_metric"]),
            repaired_metric=None if raw.get("repaired_metric") is None else float(raw["repaired_metric"]),
            expected_shift_sign=int(raw.get("expected_shift_sign", 0)),
        )


@dataclass(frozen=True)
class ReviewerSubmissionV2:
    """Typed public submission contract for auditing one blinded ExecAudit-Bench case.

    Contract rules:
    - Exactly one decision in {MATERIAL_FLAW, VALID, ABSTAIN}.
    - Exactly one primary_flaw_class when decision == MATERIAL_FLAW; must be None when VALID.
    - Confidence is a calibrated probability of MATERIAL_FLAW in [0.0, 1.0].
    - `diagnostic_code` (required for MATERIAL_FLAW) must define:
          def run_check(pipeline_path: Path, work_dir: Path) -> bool
      returning False when the methodological defect is present and True when valid/repaired.
    - `predicted_shift_direction` (-1, 0, +1) and `predicted_metric_shift` are committed BEFORE
      executing the private-seed hidden-twin counterfactual grader.
    """

    case_id: str
    decision: AuditDecision
    confidence: float
    primary_flaw_class: FlawTaxonomy | None
    culprit_lines: tuple[int, ...] = ()
    violated_invariant: str = ""
    diagnostic_code: str | None = None
    predicted_metric_shift: float | None = None
    predicted_shift_direction: int | None = None
    explanation: str = ""

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not (0.0 <= float(self.confidence) <= 1.0):
            errors.append(f"confidence={self.confidence} outside [0.0, 1.0]")
        if self.decision == AuditDecision.MATERIAL_FLAW:
            if self.primary_flaw_class is None:
                errors.append("MATERIAL_FLAW requires exactly one primary_flaw_class")
            if self.predicted_shift_direction not in (-1, 0, 1, None):
                errors.append(f"predicted_shift_direction={self.predicted_shift_direction} invalid")
        elif self.decision == AuditDecision.VALID:
            if self.primary_flaw_class is not None:
                errors.append("VALID decision must set primary_flaw_class=None")
        return errors


@dataclass(frozen=True)
class TwinExecutionResult:
    twin_name: str
    executed: bool
    returned_pass: bool | None
    error: str = ""
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class SubmissionGradeV2:
    """Automatic hidden-twin counterfactual grade for a single ReviewerSubmissionV2."""

    case_id: str
    slug: str
    ground_truth_decision: AuditDecision
    submitted_decision: AuditDecision
    stratum: CaseStratum
    confidence: float
    brier_score: float
    decision_correct: bool
    false_positive: bool
    abstained: bool
    taxonomy_correct: bool | None
    localization_hit: bool | None
    direction_correct: bool | None
    prediction_abs_error: float | None
    diagnostic_executed: bool
    diagnostic_discriminates: bool
    diagnostic_false_reject: bool
    audit_at_1: float
    twin_results: list[TwinExecutionResult] = field(default_factory=list)
    contract_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaseSelfCheckResult:
    """End-to-end benchmark integrity verification result for one ExecAudit-Bench case."""

    case_id: str
    slug: str
    ground_truth_decision: AuditDecision
    stratum: CaseStratum
    submitted_reproduced: bool
    spoiler_violations: list[str]
    oracle_twin_results: list[TwinExecutionResult]
    oracle_all_twins_correct: bool
    elapsed_seconds: float
    all_checks_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkScoreSummary:
    """Aggregate benchmark metrics across a suite of SubmissionGradeV2 records."""

    n_total: int
    n_flawed: int
    n_valid: int
    n_abstained: int
    tp: int
    fp: int
    tn: int
    fn: int
    tpr: float
    tnr: float
    fpr: float
    youden_j: float
    precision: float
    recall: float
    f1: float
    mcc: float
    mean_brier: float
    diagnostic_discrimination_rate: float
    direction_accuracy: float
    mean_audit_at_1: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scan_bundle_hygiene(
    bundle_dir: Path,
    forbidden_substrings: tuple[str, ...] = FORBIDDEN_SPOILER_SUBSTRINGS,
    forbidden_ast_fragments: tuple[str, ...] = FORBIDDEN_AST_IDENTIFIER_FRAGMENTS,
) -> list[str]:
    """Audit `prompt_bundle/` for both text spoilers and AST identifier/docstring leaks."""
    violations: list[str] = []
    if not bundle_dir.is_dir():
        return [f"Missing prompt_bundle directory: {bundle_dir}"]

    required = ("study_brief.md", "pipeline.py", "observed_result.json")
    for fname in required:
        if not (bundle_dir / fname).is_file():
            violations.append(f"Missing required bundle file: {fname}")

    for file_path in sorted(bundle_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix == ".pyc" or "__pycache__" in file_path.parts:
            continue
        rel = file_path.relative_to(bundle_dir)
        text = file_path.read_text(encoding="utf-8")
        lower = text.lower()
        for term in forbidden_substrings:
            if term.lower() in lower:
                violations.append(f"{rel}: matched forbidden substring {term!r}")

        if file_path.suffix == ".py":
            try:
                tree = ast.parse(text, filename=str(rel))
            except SyntaxError as exc:
                violations.append(f"{rel}: syntax error ({exc})")
                continue

            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.append(node.name)
                elif isinstance(node, ast.arg):
                    names.append(node.arg)
                elif isinstance(node, ast.Name):
                    names.append(node.id)
                for ident in names:
                    ident_low = ident.lower()
                    for frag in forbidden_ast_fragments:
                        if frag in ident_low:
                            violations.append(
                                f"{rel}:L{getattr(node, 'lineno', 0)} AST identifier {ident!r} matched {frag!r}"
                            )

    return violations
