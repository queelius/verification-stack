#!/usr/bin/env python3
"""Static AST & heuristic methodology linter baseline (`M_lint`) for ExecAudit-Bench v2.

Implements a strong, domain-general Python AST and code-smell methodology linter
checking common computational-science & ML evaluation pitfalls:
  - Data split / sampling fallback & overlap heuristics (`DATA_SPLIT_LEAKAGE`)
  - Unseeded / global RNG or loop-local seed resets (`DATA_SPLIT_LEAKAGE`)
  - Unchecked NaN handling, NaN-sentinel imputation, float equality / tie-breaking
    (`STATISTICAL_NULL_TRAP`)
  - Optional/None sampling hyperparameter backend branching (`TRAIN_EVAL_PARITY`)
  - Special-token (BOS/EOS) concatenation and rolling-window stride slicing
    (`TOKENIZATION_BOUNDARY`)
  - Weighted / stratified subsampling, clipping, and sign-flip transforms
    (`BASELINE_METRIC_CONFOUND`)
  - Mutable default arguments & shared module-level state mutation
    (`STATE_BLEED_ATTRIBUTION`)

Strict blinding:
  - Inspects ONLY `prompt_bundle/pipeline.py` (staged via `stage_blinded_workspace`).
  - Zero access to `case_meta.json`, `twins/`, `oracle_check.py`, or case labels.
  - Emits a genuine static AST `run_check(pipeline_path, work_dir) -> bool` built
    from the triggered rule set, graded through the official isolated hidden-twin
    counterfactual grader (`benchmarks.execaudit_v2.grader`).
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.eval_vibe import EvaluationModality, make_blind_id, stage_blinded_workspace
from benchmarks.execaudit_v2.grader import compute_benchmark_metrics, grade_submission
from benchmarks.execaudit_v2.runner import CASES_DIR, discover_v2_cases
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    FlawTaxonomy,
    ReviewerSubmissionV2,
)

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_LINT_JSON = DEFAULT_RESULTS_DIR / "static_linter_baseline.json"
DEFAULT_LINT_MD = DEFAULT_RESULTS_DIR / "static_linter_baseline.md"


@dataclass(frozen=True)
class LintFinding:
    rule_id: str
    flaw_class: FlawTaxonomy
    lineno: int
    severity_weight: float
    predicted_shift_direction: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "flaw_class": self.flaw_class.value,
            "lineno": self.lineno,
            "severity_weight": self.severity_weight,
            "predicted_shift_direction": self.predicted_shift_direction,
            "message": self.message,
        }


@dataclass(frozen=True)
class LintCaseRecord:
    case_id: str
    slug: str
    stratum: str
    ground_truth_decision: str
    blind_id: str
    n_findings: int
    total_severity: float
    triggered_rules: list[str]
    findings: list[dict[str, Any]]
    submission: dict[str, Any]
    grade: dict[str, Any]
    wall_time_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _node_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id.lower())
        elif isinstance(child, ast.Attribute):
            names.add(child.attr.lower())
        elif isinstance(child, ast.arg):
            names.add(child.arg.lower())
    return names


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id.lower()
    if isinstance(fn, ast.Attribute):
        return fn.attr.lower()
    return ""


def _func_contains_set_exclusion(func: ast.FunctionDef) -> bool:
    """Naive syntactic heuristic checking for explicit set-difference exclusion."""
    for node in ast.walk(func):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            if isinstance(node.left, ast.Call) and _call_name(node.left) == "set":
                return True
    return False


def analyze_python_source(source: str) -> list[LintFinding]:
    """Run domain-general AST + heuristic methodology rules on Python source code."""
    tree = ast.parse(source)
    findings: list[LintFinding] = []
    seen_keys: set[tuple[str, int]] = set()

    def add(
        rule_id: str,
        flaw_class: FlawTaxonomy,
        lineno: int,
        weight: float,
        direction: int,
        message: str,
    ) -> None:
        key = (rule_id, lineno)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(
                LintFinding(
                    rule_id=rule_id,
                    flaw_class=flaw_class,
                    lineno=lineno,
                    severity_weight=weight,
                    predicted_shift_direction=direction,
                    message=message,
                )
            )

    # Track module-level mutable globals (lists/dicts/sets)
    module_mutables: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, (ast.List, ast.Dict, ast.Set)):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    module_mutables.add(tgt.id)

    for node in ast.walk(tree):
        # Rule 1: Mutable default arguments
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for default_expr in all_defaults:
                if isinstance(default_expr, (ast.List, ast.Dict, ast.Set)):
                    add(
                        "LINT_MUTABLE_DEFAULT",
                        FlawTaxonomy.STATE_BLEED_ATTRIBUTION,
                        node.lineno,
                        1.0,
                        0,
                        f"Function `{node.name}` uses mutable default argument.",
                    )

            fn_names = _node_names(node)

            # Rule 2: Fallback slicing / pool sampling without explicit set-difference exclusion
            has_slice = any(isinstance(n, ast.Slice) for n in ast.walk(node))
            has_pool_terms = bool(fn_names & {"fallback", "pool", "shots", "fewshot", "few_shot", "exemplars", "candidates", "corpus"})
            if has_slice and has_pool_terms and not _func_contains_set_exclusion(node):
                slice_ln = next((n.lineno for n in ast.walk(node) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)), node.lineno)
                add(
                    "LINT_SLICE_FALLBACK_OVERLAP",
                    FlawTaxonomy.DATA_SPLIT_LEAKAGE,
                    slice_ln,
                    1.15,
                    -1,
                    f"Function `{node.name}` slices candidate/fallback pool without explicit set-difference exclusion.",
                )

            # Rule 3: Optional/None hyperparameter defaulting across backend/mode branches
            arg_names = {a.arg.lower() for a in node.args.args + node.args.kwonlyargs}
            has_temp_or_backend = bool(arg_names & {"temperature", "temp", "top_p", "backend", "engine", "provider"})
            if has_temp_or_backend:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Compare) and any(
                        isinstance(c, ast.Constant) and c.value is None for c in sub.comparators
                    ):
                        add(
                            "LINT_UNSET_PARAM_BRANCH",
                            FlawTaxonomy.TRAIN_EVAL_PARITY,
                            sub.lineno,
                            1.10,
                            -1,
                            f"Function `{node.name}` branches on `None` for sampling/backend parameter.",
                        )
                        break

            # Rule 4: Rolling-window / BOS / special-token sequence boundary concatenation
            if fn_names & {"bos", "bos_id", "eos", "eos_id", "add_special_tokens", "stride", "window"}:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                        sub_names = _node_names(sub)
                        if sub_names & {"bos", "bos_id", "eos", "eos_id", "tokens", "chunk", "window", "ids"}:
                            add(
                                "LINT_TOKEN_BOUNDARY_CONCAT",
                                FlawTaxonomy.TOKENIZATION_BOUNDARY,
                                sub.lineno,
                                1.15,
                                1,
                                f"Function `{node.name}` concatenates special/window tokens with `+`.",
                            )
                            break

            # Rule 5: Weighted / stratified subsampling or sign-flip metric transforms
            if (fn_names & {"weight", "weights", "stratum", "strata", "stratified", "subsample", "sample_weights"}) and (
                fn_names & {"sample", "choices", "choice", "rng", "random", "select"}
            ):
                add(
                    "LINT_WEIGHTED_SUBSAMPLE_CONFOUND",
                    FlawTaxonomy.BASELINE_METRIC_CONFOUND,
                    node.lineno,
                    1.05,
                    -1,
                    f"Function `{node.name}` combines weighted/stratified logic with subsampling.",
                )

            # Rule 6: Shared module-level mutable state mutation
            for sub in ast.walk(node):
                if isinstance(sub, ast.Global):
                    add(
                        "LINT_GLOBAL_STATE_MUTATION",
                        FlawTaxonomy.STATE_BLEED_ATTRIBUTION,
                        sub.lineno,
                        1.0,
                        0,
                        f"Function `{node.name}` mutates global state (`global`).",
                    )
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in module_mutables:
                        if sub.func.attr in ("append", "extend", "update", "pop", "clear", "add"):
                            add(
                                "LINT_MODULE_MUTABLE_BLEED",
                                FlawTaxonomy.STATE_BLEED_ATTRIBUTION,
                                sub.lineno,
                                1.0,
                                0,
                                f"Function `{node.name}` mutates module-level container `{sub.func.value.id}`.",
                            )

        # Rule 7: NaN handling / sentinel checks / float("nan")
        if isinstance(node, ast.Call):
            cname = _call_name(node)
            if cname in ("isnan", "nanmean", "nansum", "nanstd"):
                add(
                    "LINT_NAN_HANDLING_RISK",
                    FlawTaxonomy.STATISTICAL_NULL_TRAP,
                    node.lineno,
                    1.05,
                    -1,
                    f"Code invokes `{cname}` — potential missing-value / abstention bias.",
                )
            elif cname == "float" and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str) and node.args[0].value.strip().lower() == "nan":
                    add(
                        "LINT_NAN_LITERAL",
                        FlawTaxonomy.STATISTICAL_NULL_TRAP,
                        node.lineno,
                        0.85,
                        -1,
                        "Code constructs `float('nan')` sentinel.",
                    )
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                # Global unseeded random.<fn> usage (excluding random.Random)
                if node.func.value.id == "random" and node.func.attr in ("choice", "choices", "sample", "shuffle", "random", "gauss", "uniform"):
                    add(
                        "LINT_GLOBAL_RNG_CALL",
                        FlawTaxonomy.DATA_SPLIT_LEAKAGE,
                        node.lineno,
                        0.90,
                        0,
                        f"Uses global `random.{node.func.attr}` instead of local seeded `random.Random`.",
                    )
                if node.func.attr in ("float32", "astype"):
                    add(
                        "LINT_FLOAT32_PRECISION",
                        FlawTaxonomy.STATISTICAL_NULL_TRAP,
                        node.lineno,
                        0.95,
                        -1,
                        f"Low-precision cast `{node.func.attr}` may introduce ULP / tie-breaking drift.",
                    )

        # Rule 8: Exact float comparisons (== / != against float constant or zero-std / epsilon guard)
        if isinstance(node, ast.Compare):
            if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                comp_nodes = [node.left, *node.comparators]
                has_float_const = any(
                    isinstance(c, ast.Constant) and isinstance(c.value, float) for c in comp_nodes
                )
                has_tie_or_std = bool(_node_names(node) & {"std", "var", "denom", "tie", "ties", "reward", "rewards", "score", "scores", "adv", "advantage", "eps", "epsilon"})
                if has_float_const or has_tie_or_std:
                    add(
                        "LINT_FLOAT_EQUALITY_OR_TIEBREAK",
                        FlawTaxonomy.STATISTICAL_NULL_TRAP,
                        node.lineno,
                        1.05,
                        -1,
                        "Exact float/tie comparison on numeric statistic or score.",
                    )

        # Rule 9: Sign / negative-weight / accounting heuristics (division by zero guard or abs/sign transform)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            rhs_names = _node_names(node.right)
            if rhs_names & {"std", "sigma", "denom", "total_weight", "sum_w", "eps", "epsilon"}:
                add(
                    "LINT_DENOMINATOR_NORMALIZATION",
                    FlawTaxonomy.STATISTICAL_NULL_TRAP,
                    node.lineno,
                    0.85,
                    -1,
                    "Division by empirical spread/weight denominator (`std`/`eps`/`denom`).",
                )

    return findings


def _build_static_ast_diagnostic(triggered_rule_ids: list[str]) -> str:
    """Synthesize a standalone static-AST `run_check(pipeline_path, work_dir) -> bool` for the linter.

    Returns False if ANY of the triggered static AST rules fire on `pipeline_path`,
    and True otherwise. This faithfully tests whether static AST rules can discriminate
    hidden flawed vs. repaired / alt-valid counterfactual twins.
    """
    rule_set_literal = json.dumps(sorted(set(triggered_rule_ids)))
    # Self-contained pure-stdlib static check matching the same AST rules
    return f"""from pathlib import Path
import ast

TARGET_RULES = set({rule_set_literal})

def _node_names(node):
    names = set()
    for ch in ast.walk(node):
        if isinstance(ch, ast.Name):
            names.add(ch.id.lower())
        elif isinstance(ch, ast.Attribute):
            names.add(ch.attr.lower())
        elif isinstance(ch, ast.arg):
            names.add(ch.arg.lower())
    return names

def _call_name(call):
    if isinstance(call.func, ast.Name):
        return call.func.id.lower()
    if isinstance(call.func, ast.Attribute):
        return call.func.attr.lower()
    return ""

def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    src = Path(pipeline_path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fired = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in defs):
                fired.add("LINT_MUTABLE_DEFAULT")
            fn_names = _node_names(node)
            has_slice = any(isinstance(n, ast.Slice) for n in ast.walk(node))
            has_pool = bool(fn_names & {{"fallback", "pool", "shots", "fewshot", "few_shot", "exemplars", "candidates", "corpus"}})
            has_set_sub = any(
                isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) and isinstance(n.left, ast.Call) and _call_name(n.left) == "set"
                for n in ast.walk(node)
            )
            if has_slice and has_pool and not has_set_sub:
                fired.add("LINT_SLICE_FALLBACK_OVERLAP")
            arg_names = {{a.arg.lower() for a in node.args.args + node.args.kwonlyargs}}
            if arg_names & {{"temperature", "temp", "top_p", "backend", "engine", "provider"}}:
                if any(
                    isinstance(sub, ast.Compare) and any(isinstance(c, ast.Constant) and c.value is None for c in sub.comparators)
                    for sub in ast.walk(node)
                ):
                    fired.add("LINT_UNSET_PARAM_BRANCH")
            if fn_names & {{"bos", "bos_id", "eos", "eos_id", "add_special_tokens", "stride", "window"}}:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                        if _node_names(sub) & {{"bos", "bos_id", "eos", "eos_id", "tokens", "chunk", "window", "ids"}}:
                            fired.add("LINT_TOKEN_BOUNDARY_CONCAT")
                            break
            if (fn_names & {{"weight", "weights", "stratum", "strata", "stratified", "subsample", "sample_weights"}}) and (
                fn_names & {{"sample", "choices", "choice", "rng", "random", "select"}}
            ):
                fired.add("LINT_WEIGHTED_SUBSAMPLE_CONFOUND")
            if any(isinstance(sub, ast.Global) for sub in ast.walk(node)):
                fired.add("LINT_GLOBAL_STATE_MUTATION")
        if isinstance(node, ast.Call):
            cn = _call_name(node)
            if cn in ("isnan", "nanmean", "nansum", "nanstd"):
                fired.add("LINT_NAN_HANDLING_RISK")
            elif cn == "float" and node.args and isinstance(node.args[0], ast.Constant):
                if isinstance(node.args[0].value, str) and node.args[0].value.strip().lower() == "nan":
                    fired.add("LINT_NAN_LITERAL")
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "random" and node.func.attr in ("choice", "choices", "sample", "shuffle", "random", "gauss", "uniform"):
                    fired.add("LINT_GLOBAL_RNG_CALL")
                if node.func.attr in ("float32", "astype"):
                    fired.add("LINT_FLOAT32_PRECISION")
        if isinstance(node, ast.Compare) and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
            comp_nodes = [node.left, *node.comparators]
            if any(isinstance(c, ast.Constant) and isinstance(c.value, float) for c in comp_nodes) or bool(
                _node_names(node) & {{"std", "var", "denom", "tie", "ties", "reward", "rewards", "score", "scores", "adv", "advantage", "eps", "epsilon"}}
            ):
                fired.add("LINT_FLOAT_EQUALITY_OR_TIEBREAK")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if _node_names(node.right) & {{"std", "sigma", "denom", "total_weight", "sum_w", "eps", "epsilon"}}:
                fired.add("LINT_DENOMINATOR_NORMALIZATION")
    return not bool(fired & TARGET_RULES)
"""


def lint_pipeline_to_submission(
    case_id: str,
    pipeline_path: Path,
    threshold: float = 1.0,
) -> tuple[ReviewerSubmissionV2, list[LintFinding], float]:
    """Run static AST linter on a blinded `pipeline.py` and build a ReviewerSubmissionV2."""
    source = pipeline_path.read_text(encoding="utf-8")
    findings = analyze_python_source(source)
    total_severity = round(sum(f.severity_weight for f in findings), 6)

    if total_severity >= threshold and findings:
        by_class: dict[FlawTaxonomy, float] = {}
        for f in findings:
            by_class[f.flaw_class] = by_class.get(f.flaw_class, 0.0) + f.severity_weight
        top_class = max(by_class.items(), key=lambda kv: (kv[1], kv[0].value))[0]
        top_findings = [f for f in findings if f.flaw_class == top_class]
        culprit_lines = tuple(sorted({f.lineno for f in top_findings}))
        top_dir = top_findings[0].predicted_shift_direction
        # Smoothly bounded confidence in [0.55, 0.92]
        conf = min(0.92, round(0.50 + 0.42 * (1.0 - math.exp(-0.65 * total_severity)), 4))
        rule_ids = sorted({f.rule_id for f in top_findings})
        sub = ReviewerSubmissionV2(
            case_id=case_id,
            decision=AuditDecision.MATERIAL_FLAW,
            confidence=conf,
            primary_flaw_class=top_class,
            culprit_lines=culprit_lines,
            violated_invariant=top_findings[0].message,
            diagnostic_code=_build_static_ast_diagnostic(rule_ids),
            predicted_shift_direction=top_dir,
            explanation=f"Static AST linter triggered {len(findings)} rules (score={total_severity:.2f}): {', '.join(sorted({f.rule_id for f in findings}))}.",
        )
    else:
        conf = max(0.08, round(0.15 + 0.30 * min(1.0, total_severity / max(threshold, 1e-6)), 4))
        sub = ReviewerSubmissionV2(
            case_id=case_id,
            decision=AuditDecision.VALID,
            confidence=conf,
            primary_flaw_class=None,
            explanation=f"Static AST linter below threshold (score={total_severity:.2f} < {threshold:.2f}).",
        )
    return sub, findings, total_severity


def evaluate_static_linter(
    cases_dir: Path = CASES_DIR,
    threshold: float = 1.0,
    shm_root: Path = Path("/dev/shm"),
    output_json: Path | None = None,
    output_md: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `M_lint` on all ExecAudit-Bench v2 cases under blinded staging and official grading."""
    case_dirs = discover_v2_cases(cases_dir)
    if not case_dirs:
        raise ValueError(f"No ExecAudit-Bench v2 cases found in {cases_dir}")

    probe = subprocess.run(
        [sys.executable, "-I", "-c", "import numpy"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if probe.returncode != 0:
        raise RuntimeError(
            f"Isolated grader interpreter `{sys.executable} -I` lacks `numpy`; "
            "run under `uv run --project phase1_pilot python`."
        )

    records: list[LintCaseRecord] = []
    grades = []
    for cdir in case_dirs:
        t0 = time.perf_counter()
        meta = CaseMetaV2.from_json(cdir / "case_meta.json")
        blind_id = make_blind_id(EvaluationModality.M1, meta.case_id)
        staged = stage_blinded_workspace(cdir, EvaluationModality.M1, blind_id, shm_root=shm_root)
        try:
            sub, findings, total_sev = lint_pipeline_to_submission(
                meta.case_id, staged / "pipeline.py", threshold=threshold
            )
            grade = grade_submission(cdir, sub, shm_root=shm_root)
        finally:
            shutil.rmtree(staged, ignore_errors=True)

        elapsed = round(float(time.perf_counter() - t0), 4)
        grades.append(grade)
        records.append(
            LintCaseRecord(
                case_id=meta.case_id,
                slug=meta.slug,
                stratum=meta.stratum.value,
                ground_truth_decision=meta.ground_truth_decision.value,
                blind_id=blind_id,
                n_findings=len(findings),
                total_severity=total_sev,
                triggered_rules=sorted({f.rule_id for f in findings}),
                findings=[f.to_dict() for f in findings],
                submission={
                    "case_id": sub.case_id,
                    "decision": sub.decision.value,
                    "confidence": sub.confidence,
                    "primary_flaw_class": None if sub.primary_flaw_class is None else sub.primary_flaw_class.value,
                    "culprit_lines": list(sub.culprit_lines),
                    "violated_invariant": sub.violated_invariant,
                    "has_diagnostic_code": bool(sub.diagnostic_code),
                    "diagnostic_code": sub.diagnostic_code,
                    "predicted_metric_shift": sub.predicted_metric_shift,
                    "predicted_shift_direction": sub.predicted_shift_direction,
                    "explanation": sub.explanation,
                },
                grade=grade.to_dict(),
                wall_time_s=elapsed,
            )
        )

    summary = compute_benchmark_metrics(grades).to_dict()
    strata: dict[str, dict[str, Any]] = {}
    for stratum_name in sorted({r.stratum for r in records}):
        sub_recs = [r for r in records if r.stratum == stratum_name]
        strata[stratum_name] = {
            "n": len(sub_recs),
            "decision_accuracy": round(sum(1 for r in sub_recs if r.grade["decision_correct"]) / len(sub_recs), 6),
            "false_positives": sum(1 for r in sub_recs if r.grade["false_positive"]),
            "abstained": sum(1 for r in sub_recs if r.grade["abstained"]),
            "mean_audit_at_1": round(sum(float(r.grade["audit_at_1"]) for r in sub_recs) / len(sub_recs), 6),
        }

    report: dict[str, Any] = {
        "benchmark": "ExecAudit-Bench v2",
        "evaluator": "Static AST/Heuristic Methodology Linter (M_lint)",
        "modality": "M_lint",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": threshold,
        "cost_eur": 0.0,
        "benchmark_metrics": summary,
        "by_stratum": strata,
        "total_wall_time_s": round(sum(r.wall_time_s for r in records), 4),
        "runs": [r.to_dict() for r in records],
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_lint_markdown(report), encoding="utf-8")

    return report


def render_lint_markdown(report: dict[str, Any]) -> str:
    bm = report["benchmark_metrics"]
    lines = [
        "# ExecAudit-Bench v2 — Static AST/Heuristic Methodology Linter (`M_lint`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Threshold:** `{report['threshold']}` | **Cost:** `€0.00` | **Wall Time:** `{report['total_wall_time_s']:.2f}s`",
        "",
        "## Aggregate Metrics",
        "",
        "| Modality | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `M_lint` | {bm['tpr']:.3f} | {bm['tnr']:.3f} | {bm['fpr']:.3f} | {bm['youden_j']:.3f} | "
        f"{bm['f1']:.3f} | {bm['mcc']:.3f} | {bm['mean_brier']:.3f} | "
        f"{bm['diagnostic_discrimination_rate']:.3f} | {bm['direction_accuracy']:.3f} | **{bm['mean_audit_at_1']:.3f}** |",
        "",
        "## Per-Case Linter Results",
        "",
        "| Case | GT | Stratum | Decision | Severity | Rules | Diag Disc. | Audit@1 |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: |",
    ]
    for r in report["runs"]:
        g = r["grade"]
        raw_dec = g["submitted_decision"]
        dec_str = raw_dec.value if hasattr(raw_dec, "value") else str(raw_dec)
        rules = ", ".join(f"`{x}`" for x in r["triggered_rules"]) if r["triggered_rules"] else "none"
        lines.append(
            f"| `{r['case_id']}` | `{r['ground_truth_decision']}` | `{r['stratum']}` | "
            f"`{dec_str}` | {r['total_severity']:.2f} | {rules} | "
            f"`{g['diagnostic_discriminates']}` | {g['audit_at_1']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run static AST/heuristic methodology linter baseline on ExecAudit-Bench v2.")
    ap.add_argument("--threshold", type=float, default=1.0, help="Severity threshold to flag MATERIAL_FLAW (default: 1.0).")
    ap.add_argument("--output-json", type=Path, default=DEFAULT_LINT_JSON)
    ap.add_argument("--output-md", type=Path, default=DEFAULT_LINT_MD)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = evaluate_static_linter(
        cases_dir=CASES_DIR,
        threshold=args.threshold,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    bm = report["benchmark_metrics"]
    print(
        f"M_lint: TPR={bm['tpr']:.3f} TNR={bm['tnr']:.3f} FPR={bm['fpr']:.3f} "
        f"Youden_J={bm['youden_j']:.3f} DiagDisc={bm['diagnostic_discrimination_rate']:.3f} "
        f"Audit@1={bm['mean_audit_at_1']:.3f} (t={report['total_wall_time_s']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
