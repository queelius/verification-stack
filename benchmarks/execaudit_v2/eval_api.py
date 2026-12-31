#!/usr/bin/env python3
"""Multi-model Mistral API evaluator (`M0` & `M1`) + unified baseline assembler for ExecAudit-Bench v2.

Hard spend & provider guardrails:
  - Strictly `AuthorizedProvider = {mistral}`: rejects Anthropic, Kaggle, OpenAI, Nebius,
    or any non-Mistral provider at construction & CLI parse time (`UnauthorizedProviderError`).
  - Hard pre-flight budget cap `<= €20.00` (default `€20.00`; refuses caps > `€20.00`).
  - Header-adaptive RPM pacing (`30 RPM` for `mistral-large-2512`, `40 RPM` for
    `codestral-latest`, `1000 RPM` for `mistral-small-latest`) inspecting live
    `x-ratelimit-*` and `Retry-After` response headers with 429/5xx exponential backoff
    and fail-fast on 400/401/402/403/404.
  - Crash-safe append-only JSONL checkpointing in `scratch/`.
  - Zero-spoiler blinded staging (`stage_blinded_workspace` + `scan_bundle_hygiene`)
    reusing exact `M0`/`M1` prompt templates and submission parser from `eval_vibe.py`.
  - Graded through the official isolated hidden-twin counterfactual grader
    (`benchmarks.execaudit_v2.grader`).
  - Never prints, logs, or serializes API keys.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.eval_lint import evaluate_static_linter
from benchmarks.execaudit_v2.eval_vibe import (
    EvaluationModality,
    build_modality_prompt,
    make_blind_id,
    parse_submission_from_text,
    stage_blinded_workspace,
)
from benchmarks.execaudit_v2.grader import compute_benchmark_metrics, grade_submission
from benchmarks.execaudit_v2.runner import CASES_DIR, discover_v2_cases
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    CaseStratum,
    FlawTaxonomy,
    ReviewerSubmissionV2,
    SubmissionGradeV2,
    TwinExecutionResult,
)

MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
MAX_ALLOWED_BUDGET_EUR = 20.00
DEFAULT_BUDGET_CAP_EUR = 20.00

DEFAULT_MISTRAL_MODELS: tuple[str, ...] = (
    "mistral-large-2512",
    "codestral-latest",
    "mistral-small-latest",
)

DEFAULT_API_MODALITIES: tuple[EvaluationModality, ...] = (
    EvaluationModality.M0,
    EvaluationModality.M1,
)

DEFAULT_SCRATCH_DIR = Path(
    "/home/spinoza/.gemini/antigravity-cli/brain/49894d27-6529-41f2-8c28-076d7578b602/scratch/execaudit_api_checkpoints"
)
DEFAULT_CHECKPOINT_PATH = DEFAULT_SCRATCH_DIR / "execaudit_v2_mistral_api.jsonl"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_API_JSON = DEFAULT_RESULTS_DIR / "mistral_api_m0_m1_n10.json"
DEFAULT_MULTIMODEL_JSON = DEFAULT_RESULTS_DIR / "multimodel_baseline_n10.json"
DEFAULT_MULTIMODEL_MD = DEFAULT_RESULTS_DIR / "multimodel_baseline_n10.md"


class AuthorizedProvider(str, Enum):
    """Strict allowlist: ONLY Mistral API is authorized (zero Anthropic/Kaggle spend)."""

    MISTRAL = "mistral"


class UnauthorizedProviderError(ValueError):
    """Raised whenever any non-Mistral provider (e.g. Anthropic, Kaggle) is requested."""


class BudgetCapExceededError(RuntimeError):
    """Raised BEFORE dispatching an API call that could exceed the EUR budget cap."""

    def __init__(self, *, max_budget_eur: float, spent_eur: float, est_call_eur: float, call_key: str) -> None:
        self.max_budget_eur = max_budget_eur
        self.spent_eur = spent_eur
        self.est_call_eur = est_call_eur
        self.call_key = call_key
        super().__init__(
            f"Budget cap exceeded for {call_key}: spent={spent_eur:.4f} EUR + "
            f"est_call={est_call_eur:.4f} EUR > cap={max_budget_eur:.2f} EUR"
        )


class SandboxEnvironmentError(RuntimeError):
    """Raised when the isolated grader interpreter (`sys.executable -I`) lacks required deps (e.g. numpy)."""


def ensure_grader_sandbox_ready(python_executable: str | None = None) -> None:
    """Fail fast if `[python, '-I']` cannot import `numpy` (required by ExecAudit-Bench v2 twins)."""
    exe = python_executable or sys.executable
    proc = subprocess.run(
        [exe, "-I", "-c", "import numpy"],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        raise SandboxEnvironmentError(
            f"Isolated grader interpreter `{exe} -I` cannot import `numpy` ({tail}). "
            "Run under `uv run --project phase1_pilot python` (or an environment with numpy installed)."
        )


def validate_authorized_provider(provider: str | AuthorizedProvider) -> AuthorizedProvider:
    if isinstance(provider, AuthorizedProvider):
        return provider
    norm = str(provider).strip().lower()
    if norm != AuthorizedProvider.MISTRAL.value:
        raise UnauthorizedProviderError(
            f"Provider {provider!r} is forbidden. Only AuthorizedProvider.MISTRAL ('mistral') is permitted."
        )
    return AuthorizedProvider.MISTRAL


@dataclass(frozen=True)
class MistralModelSpec:
    model_id: str
    default_rpm: float
    input_eur_per_mtok: float
    output_eur_per_mtok: float

    def compute_cost_eur(self, input_tokens: int, output_tokens: int) -> float:
        return (
            max(0, int(input_tokens)) * self.input_eur_per_mtok
            + max(0, int(output_tokens)) * self.output_eur_per_mtok
        ) / 1_000_000.0


def resolve_mistral_model_spec(model_id: str) -> MistralModelSpec:
    """Resolve conservative Mistral EUR pricing (1:1 USD->EUR safety buffer) and default RPM."""
    low = model_id.strip().lower()
    if "large-2512" in low or "large-3" in low:
        return MistralModelSpec(model_id, default_rpm=30.0, input_eur_per_mtok=0.50, output_eur_per_mtok=1.50)
    if "large" in low:
        return MistralModelSpec(model_id, default_rpm=30.0, input_eur_per_mtok=0.70, output_eur_per_mtok=2.10)
    if "codestral" in low:
        return MistralModelSpec(model_id, default_rpm=40.0, input_eur_per_mtok=0.30, output_eur_per_mtok=0.90)
    if "small" in low:
        return MistralModelSpec(model_id, default_rpm=1000.0, input_eur_per_mtok=0.15, output_eur_per_mtok=0.60)
    if "medium" in low:
        return MistralModelSpec(model_id, default_rpm=40.0, input_eur_per_mtok=0.40, output_eur_per_mtok=2.00)
    return MistralModelSpec(model_id, default_rpm=30.0, input_eur_per_mtok=0.70, output_eur_per_mtok=2.10)


class HeaderAdaptivePacer:
    """Thread-safe per-model RPM pacer that adapts to live `x-ratelimit-*` and `Retry-After` headers."""

    def __init__(
        self,
        default_rpm: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._sleeper = sleeper
        self.effective_rpm = max(1.0, float(default_rpm))
        self.min_interval_s = 60.0 / self.effective_rpm
        self._next_allowed_ts = 0.0

    def wait_slot(self) -> float:
        with self._lock:
            now = self._clock()
            delay = max(0.0, self._next_allowed_ts - now)
            scheduled = max(now, self._next_allowed_ts)
            self._next_allowed_ts = scheduled + self.min_interval_s
        if delay > 0.0:
            self._sleeper(delay)
        return delay

    def observe_headers(self, headers: dict[str, str], *, status_code: int = 200) -> float:
        """Adjust pacing from HTTP response headers; returns suggested extra wait (s) if throttled."""
        lower = {k.lower(): v.strip() for k, v in headers.items()}
        extra_wait = 0.0
        with self._lock:
            limit_hdr = lower.get("x-ratelimit-limit-req-minute") or lower.get("x-ratelimit-limit-requests")
            if limit_hdr:
                try:
                    limit_rpm = float(limit_hdr)
                    if limit_rpm >= 1.0:
                        self.effective_rpm = min(self.effective_rpm, limit_rpm)
                        self.min_interval_s = max(self.min_interval_s, 60.0 / self.effective_rpm)
                except ValueError:
                    pass

            rem_hdr = lower.get("x-ratelimit-remaining-req-minute") or lower.get("x-ratelimit-remaining-requests")
            if rem_hdr:
                try:
                    rem = float(rem_hdr)
                    if rem <= 1.0:
                        extra_wait = max(extra_wait, max(self.min_interval_s, 2.5))
                    elif rem <= 3.0:
                        extra_wait = max(extra_wait, self.min_interval_s * 1.5)
                except ValueError:
                    pass

            retry_hdr = lower.get("retry-after")
            if retry_hdr:
                try:
                    extra_wait = max(extra_wait, float(retry_hdr))
                except ValueError:
                    pass

            if status_code == 429 and extra_wait <= 0.0:
                extra_wait = max(self.min_interval_s * 2.0, 3.0)

            if extra_wait > 0.0:
                now = self._clock()
                self._next_allowed_ts = max(self._next_allowed_ts, now + extra_wait)

        return extra_wait


class BudgetGuard:
    """Thread-safe EUR budget tracker enforcing `<= €20.00` pre-flight cap."""

    def __init__(self, max_budget_eur: float = DEFAULT_BUDGET_CAP_EUR) -> None:
        cap = float(max_budget_eur)
        if not math.isfinite(cap) or cap <= 0.0:
            raise ValueError(f"max_budget_eur must be positive finite, got {max_budget_eur}")
        if cap > MAX_ALLOWED_BUDGET_EUR:
            raise ValueError(
                f"max_budget_eur={cap:.2f} exceeds hard cap MAX_ALLOWED_BUDGET_EUR={MAX_ALLOWED_BUDGET_EUR:.2f}"
            )
        self.max_budget_eur = cap
        self._lock = threading.Lock()
        self._spent_eur = 0.0

    @property
    def spent_eur(self) -> float:
        with self._lock:
            return round(self._spent_eur, 6)

    def credit_historical_spend(self, amount_eur: float) -> None:
        with self._lock:
            self._spent_eur += max(0.0, float(amount_eur))

    def check_preflight(self, est_call_eur: float, call_key: str) -> None:
        with self._lock:
            if self._spent_eur + est_call_eur > self.max_budget_eur:
                raise BudgetCapExceededError(
                    max_budget_eur=self.max_budget_eur,
                    spent_eur=self._spent_eur,
                    est_call_eur=est_call_eur,
                    call_key=call_key,
                )

    def record_actual_spend(self, amount_eur: float) -> None:
        with self._lock:
            self._spent_eur += max(0.0, float(amount_eur))


@dataclass(frozen=True)
class ApiTransportResponse:
    status_code: int
    body_text: str
    headers: dict[str, str]
    wall_time_s: float


HttpTransportFn = Callable[[str, dict[str, str], dict[str, Any], float], ApiTransportResponse]


def default_http_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> ApiTransportResponse:
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ctx) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return ApiTransportResponse(
                status_code=int(resp.status),
                body_text=body,
                headers=hdrs,
                wall_time_s=round(float(time.perf_counter() - t0), 4),
            )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else str(exc)
        hdrs = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return ApiTransportResponse(
            status_code=int(exc.code),
            body_text=body,
            headers=hdrs,
            wall_time_s=round(float(time.perf_counter() - t0), 4),
        )


def load_mistral_api_key(env_file: Path | None = None) -> str:
    """Resolve `MISTRAL_API_KEY` from environment (or optional `~/.config/api-credits.env`) without logging."""
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if key:
        return key
    candidate = env_file if env_file is not None else (Path.home() / ".config" / "api-credits.env")
    if candidate.is_file():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if line.startswith("MISTRAL_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("MISTRAL_API_KEY not found in environment or ~/.config/api-credits.env")


@dataclass(frozen=True)
class ApiCallTelemetry:
    provider: str
    model: str
    status_code: int
    finish_reason: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_eur: float
    wall_time_s: float
    retries: int
    from_checkpoint: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApiCaseRecord:
    call_key: str
    case_id: str
    slug: str
    stratum: str
    ground_truth_decision: str
    model: str
    modality: str
    blind_id: str
    prompt_sha256: str
    telemetry: ApiCallTelemetry
    parsed_ok: bool
    parse_error: str | None
    submission: dict[str, Any]
    grade: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_key": self.call_key,
            "case_id": self.case_id,
            "slug": self.slug,
            "stratum": self.stratum,
            "ground_truth_decision": self.ground_truth_decision,
            "model": self.model,
            "modality": self.modality,
            "blind_id": self.blind_id,
            "prompt_sha256": self.prompt_sha256,
            "telemetry": self.telemetry.to_dict(),
            "parsed_ok": self.parsed_ok,
            "parse_error": self.parse_error,
            "submission": self.submission,
            "grade": self.grade,
        }


class JsonlCheckpointStore:
    """Crash-safe append-only JSONL checkpoint store with fsync."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load_all(self) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return records
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Tolerate truncated tail line after crash
                continue
            if isinstance(obj, dict) and isinstance(obj.get("call_key"), str):
                records[obj["call_key"]] = obj
        return records

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, allow_nan=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())


class MistralApiClient:
    """Strict Mistral-only HTTP client with header-adaptive RPM pacing and EUR budget enforcement."""

    def __init__(
        self,
        *,
        provider: str | AuthorizedProvider = AuthorizedProvider.MISTRAL,
        api_key: str,
        budget_guard: BudgetGuard,
        transport: HttpTransportFn = default_http_transport,
        timeout_s: float = 90.0,
        max_retries: int = 5,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = validate_authorized_provider(provider)
        if not api_key or not api_key.strip():
            raise ValueError("Non-empty Mistral API key is required.")
        self._api_key = api_key.strip()
        self.budget_guard = budget_guard
        self._transport = transport
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._clock = clock
        self._sleeper = sleeper
        self._pacers: dict[str, HeaderAdaptivePacer] = {}
        self._pacers_lock = threading.Lock()

    def _get_pacer(self, model: str) -> HeaderAdaptivePacer:
        with self._pacers_lock:
            pacer = self._pacers.get(model)
            if pacer is None:
                spec = resolve_mistral_model_spec(model)
                pacer = HeaderAdaptivePacer(spec.default_rpm, clock=self._clock, sleeper=self._sleeper)
                self._pacers[model] = pacer
            return pacer

    def complete_json(
        self,
        *,
        model: str,
        prompt: str,
        max_tokens: int,
        call_key: str,
        temperature: float = 0.0,
    ) -> tuple[str, ApiCallTelemetry]:
        spec = resolve_mistral_model_spec(model)
        # Conservative pre-flight estimate: ~1 token per 3 chars input + full max_tokens output
        est_in_tok = max(64, len(prompt) // 3 + 64)
        est_cost_eur = spec.compute_cost_eur(est_in_tok, max_tokens)
        self.budget_guard.check_preflight(est_cost_eur, call_key)

        pacer = self._get_pacer(model)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": int(max_tokens),
            "response_format": {"type": "json_object"},
        }

        retries = 0
        last_err = "unknown error"
        for attempt in range(self.max_retries + 1):
            pacer.wait_slot()
            resp = self._transport(MISTRAL_CHAT_URL, headers, payload, self.timeout_s)
            extra_wait = pacer.observe_headers(resp.headers, status_code=resp.status_code)

            if resp.status_code == 200:
                parsed = json.loads(resp.body_text)
                choices = parsed.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices returned by Mistral API for {call_key}")
                msg = choices[0].get("message") or {}
                content = msg.get("content")
                if isinstance(content, list):
                    text_parts = [
                        b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                    ]
                    assistant_text = "\n".join(text_parts).strip()
                else:
                    assistant_text = str(content or "").strip()

                finish_reason = str(choices[0].get("finish_reason") or "stop")
                usage = parsed.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("completion_tokens") or 0)
                tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
                cost_eur = round(spec.compute_cost_eur(in_tok, out_tok), 6)
                self.budget_guard.record_actual_spend(cost_eur)
                return assistant_text, ApiCallTelemetry(
                    provider=self.provider.value,
                    model=model,
                    status_code=200,
                    finish_reason=finish_reason,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    cost_eur=cost_eur,
                    wall_time_s=resp.wall_time_s,
                    retries=retries,
                    from_checkpoint=False,
                )

            # Fail fast on non-retryable client/billing errors (NEVER expose API key)
            if resp.status_code in (400, 401, 402, 403, 404, 422):
                snippet = resp.body_text[:240].replace("\n", " ")
                raise RuntimeError(
                    f"Mistral API non-retryable HTTP {resp.status_code} for {call_key}: {snippet}"
                )

            # Retryable 429 / 5xx
            retries += 1
            last_err = f"HTTP {resp.status_code}: {resp.body_text[:180]}"
            if attempt >= self.max_retries:
                break
            backoff = max(extra_wait, min(30.0, (1.8**attempt) * 1.25))
            self._sleeper(backoff)

        raise RuntimeError(f"Mistral API exhausted {self.max_retries} retries for {call_key}: {last_err}")


def _serialize_submission(sub: Any) -> dict[str, Any]:
    return {
        "case_id": sub.case_id,
        "decision": sub.decision.value,
        "confidence": round(float(sub.confidence), 6),
        "primary_flaw_class": None if sub.primary_flaw_class is None else sub.primary_flaw_class.value,
        "culprit_lines": list(sub.culprit_lines),
        "violated_invariant": sub.violated_invariant,
        "has_diagnostic_code": bool(sub.diagnostic_code),
        "diagnostic_code": sub.diagnostic_code,
        "predicted_metric_shift": sub.predicted_metric_shift,
        "predicted_shift_direction": sub.predicted_shift_direction,
        "explanation": sub.explanation,
    }


def _grade_dict_to_obj(g: dict[str, Any]) -> SubmissionGradeV2:
    twins = [
        TwinExecutionResult(
            twin_name=str(t["twin_name"]),
            executed=bool(t["executed"]),
            returned_pass=t["returned_pass"],
            error=str(t.get("error", "")),
            elapsed_seconds=float(t.get("elapsed_seconds", 0.0)),
        )
        for t in g.get("twin_results", [])
    ]
    return SubmissionGradeV2(
        case_id=str(g["case_id"]),
        slug=str(g["slug"]),
        ground_truth_decision=AuditDecision(g["ground_truth_decision"]),
        submitted_decision=AuditDecision(g["submitted_decision"]),
        stratum=CaseStratum(g["stratum"]),
        confidence=float(g["confidence"]),
        brier_score=float(g["brier_score"]),
        decision_correct=bool(g["decision_correct"]),
        false_positive=bool(g["false_positive"]),
        abstained=bool(g["abstained"]),
        taxonomy_correct=g["taxonomy_correct"],
        localization_hit=g["localization_hit"],
        direction_correct=g["direction_correct"],
        prediction_abs_error=g["prediction_abs_error"],
        diagnostic_executed=bool(g["diagnostic_executed"]),
        diagnostic_discriminates=bool(g["diagnostic_discriminates"]),
        diagnostic_false_reject=bool(g["diagnostic_false_reject"]),
        audit_at_1=float(g["audit_at_1"]),
        twin_results=twins,
        contract_errors=list(g.get("contract_errors", [])),
    )


def summarize_api_cell(records: list[ApiCaseRecord]) -> dict[str, Any]:
    grades = [_grade_dict_to_obj(r.grade) for r in records]
    bench = compute_benchmark_metrics(grades).to_dict()
    n = max(1, len(records))
    flawed = [r for r in records if r.ground_truth_decision == AuditDecision.MATERIAL_FLAW.value]
    strata: dict[str, dict[str, Any]] = {}
    for sname in sorted({r.stratum for r in records}):
        sub = [r for r in records if r.stratum == sname]
        strata[sname] = {
            "n": len(sub),
            "decision_accuracy": round(sum(1 for r in sub if r.grade["decision_correct"]) / len(sub), 6),
            "false_positives": sum(1 for r in sub if r.grade["false_positive"]),
            "abstained": sum(1 for r in sub if r.grade["abstained"]),
            "mean_audit_at_1": round(sum(float(r.grade["audit_at_1"]) for r in sub) / len(sub), 6),
        }
    return {
        "benchmark_metrics": bench,
        "taxonomy_accuracy_on_flawed": round(
            sum(1 for r in flawed if r.grade.get("taxonomy_correct") is True) / max(1, len(flawed)), 6
        ),
        "localization_hit_rate_on_flawed": round(
            sum(1 for r in flawed if r.grade.get("localization_hit") is True) / max(1, len(flawed)), 6
        ),
        "parse_rate": round(sum(1 for r in records if r.parsed_ok) / n, 6),
        "total_input_tokens": sum(r.telemetry.input_tokens for r in records),
        "total_output_tokens": sum(r.telemetry.output_tokens for r in records),
        "total_tokens": sum(r.telemetry.total_tokens for r in records),
        "total_cost_eur": round(sum(r.telemetry.cost_eur for r in records), 6),
        "total_wall_time_s": round(sum(r.telemetry.wall_time_s for r in records), 4),
        "by_stratum": strata,
    }


def _record_from_checkpoint(raw: dict[str, Any]) -> ApiCaseRecord:
    tel = raw["telemetry"]
    return ApiCaseRecord(
        call_key=str(raw["call_key"]),
        case_id=str(raw["case_id"]),
        slug=str(raw["slug"]),
        stratum=str(raw["stratum"]),
        ground_truth_decision=str(raw["ground_truth_decision"]),
        model=str(raw["model"]),
        modality=str(raw["modality"]),
        blind_id=str(raw["blind_id"]),
        prompt_sha256=str(raw["prompt_sha256"]),
        telemetry=ApiCallTelemetry(
            provider=str(tel["provider"]),
            model=str(tel["model"]),
            status_code=int(tel["status_code"]),
            finish_reason=str(tel["finish_reason"]),
            input_tokens=int(tel["input_tokens"]),
            output_tokens=int(tel["output_tokens"]),
            total_tokens=int(tel["total_tokens"]),
            cost_eur=float(tel["cost_eur"]),
            wall_time_s=float(tel["wall_time_s"]),
            retries=int(tel["retries"]),
            from_checkpoint=True,
        ),
        parsed_ok=bool(raw["parsed_ok"]),
        parse_error=raw.get("parse_error"),
        submission=dict(raw["submission"]),
        grade=dict(raw["grade"]),
    )


def evaluate_mistral_api_matrix(
    *,
    cases_dir: Path = CASES_DIR,
    models: tuple[str, ...] = DEFAULT_MISTRAL_MODELS,
    modalities: tuple[EvaluationModality, ...] = DEFAULT_API_MODALITIES,
    provider: str | AuthorizedProvider = AuthorizedProvider.MISTRAL,
    client: MistralApiClient,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    shm_root: Path = Path("/dev/shm"),
    grader_timeout_s: float = 5.0,
    m0_max_tokens: int = 1024,
    m1_max_tokens: int = 3072,
    only_case: str | None = None,
    resume: bool = True,
    output_json: Path | None = DEFAULT_API_JSON,
) -> dict[str, Any]:
    """Evaluate M0 and M1 across Mistral API models on all ExecAudit-Bench v2 cases."""
    auth_provider = validate_authorized_provider(provider)
    ensure_grader_sandbox_ready()
    for mod in modalities:
        if mod not in (EvaluationModality.M0, EvaluationModality.M1):
            raise ValueError(f"eval_api.py only supports M0 and M1 modalities, got {mod}")

    case_dirs = discover_v2_cases(cases_dir, only_slug=only_case)
    if not case_dirs:
        raise ValueError(f"No ExecAudit-Bench v2 cases found in {cases_dir}")

    ckpt_store = JsonlCheckpointStore(checkpoint_path)
    cached = ckpt_store.load_all() if resume else {}
    # Credit already-spent historical checkpoint costs against budget cap? Keep live spend accurate
    records_by_cell: dict[str, list[ApiCaseRecord]] = {}

    total_calls = len(models) * len(modalities) * len(case_dirs)
    idx = 0
    for model in models:
        for modality in modalities:
            cell_key = f"{model}::{modality.value}"
            records_by_cell[cell_key] = []
            max_tok = m0_max_tokens if modality == EvaluationModality.M0 else m1_max_tokens

            for cdir in case_dirs:
                idx += 1
                meta = CaseMetaV2.from_json(cdir / "case_meta.json")
                blind_id = make_blind_id(modality, meta.case_id)
                staged = stage_blinded_workspace(cdir, modality, blind_id, shm_root=shm_root)
                try:
                    prompt = build_modality_prompt(cdir, modality, blind_id)
                    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
                    call_key = f"{auth_provider.value}:{model}:{modality.value}:{meta.case_id}:{prompt_sha}"

                    if call_key in cached:
                        rec = _record_from_checkpoint(cached[call_key])
                        print(
                            f"[{idx:02d}/{total_calls:02d}] CACHED {model} {modality.value} {meta.case_id} -> "
                            f"dec={rec.grade['submitted_decision']} audit@1={rec.grade['audit_at_1']:.1f}",
                            flush=True,
                        )
                    else:
                        assistant_text, tel = client.complete_json(
                            model=model,
                            prompt=prompt,
                            max_tokens=max_tok,
                            call_key=call_key,
                            temperature=0.0,
                        )
                        sub, parsed_ok, parse_err = parse_submission_from_text(
                            meta.case_id, assistant_text, modality
                        )
                        grade = grade_submission(cdir, sub, timeout_s=grader_timeout_s, shm_root=shm_root)
                        rec = ApiCaseRecord(
                            call_key=call_key,
                            case_id=meta.case_id,
                            slug=meta.slug,
                            stratum=meta.stratum.value,
                            ground_truth_decision=meta.ground_truth_decision.value,
                            model=model,
                            modality=modality.value,
                            blind_id=blind_id,
                            prompt_sha256=prompt_sha,
                            telemetry=tel,
                            parsed_ok=parsed_ok,
                            parse_error=parse_err,
                            submission=_serialize_submission(sub),
                            grade=grade.to_dict(),
                        )
                        ckpt_store.append(rec.to_dict())
                        print(
                            f"[{idx:02d}/{total_calls:02d}] LIVE   {model} {modality.value} {meta.case_id} -> "
                            f"dec={grade.submitted_decision.value} (GT={meta.ground_truth_decision.value}) "
                            f"diag={grade.diagnostic_discriminates} audit@1={grade.audit_at_1:.1f} "
                            f"tok={tel.total_tokens} cost=€{tel.cost_eur:.4f} t={tel.wall_time_s:.1f}s",
                            flush=True,
                        )
                finally:
                    shutil.rmtree(staged, ignore_errors=True)

                records_by_cell[cell_key].append(rec)

    cells_summary: dict[str, Any] = {}
    total_eur = 0.0
    total_tokens = 0
    for cell_key, recs in records_by_cell.items():
        summary = summarize_api_cell(recs)
        model_name, mod_name = cell_key.split("::", 1)
        cells_summary[cell_key] = {
            "provider": auth_provider.value,
            "model": model_name,
            "modality": mod_name,
            **summary,
        }
        total_eur += summary["total_cost_eur"]
        total_tokens += summary["total_tokens"]

    report: dict[str, Any] = {
        "benchmark": "ExecAudit-Bench v2",
        "evaluator": "Mistral API Multi-Model Evaluator (M0/M1)",
        "provider": auth_provider.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(models),
        "modalities": [m.value for m in modalities],
        "budget_cap_eur": client.budget_guard.max_budget_eur,
        "total_cost_eur": round(total_eur, 6),
        "live_spend_eur": client.budget_guard.spent_eur,
        "total_tokens": total_tokens,
        "checkpoint_path": str(checkpoint_path),
        "cells": cells_summary,
        "runs": {ck: [r.to_dict() for r in recs] for ck, recs in records_by_cell.items()},
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return report


def regrade_api_checkpoint_and_report(
    *,
    checkpoint_path: Path,
    cases_dir: Path = CASES_DIR,
    models: tuple[str, ...] = DEFAULT_MISTRAL_MODELS,
    modalities: tuple[EvaluationModality, ...] = DEFAULT_API_MODALITIES,
    output_json: Path = DEFAULT_API_JSON,
    shm_root: Path = Path("/dev/shm"),
    grader_timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Re-grade saved Mistral API checkpoint records under a verified numpy-enabled sandbox (zero API calls)."""
    ensure_grader_sandbox_ready()
    by_id = {CaseMetaV2.from_json(d / "case_meta.json").case_id: d for d in discover_v2_cases(cases_dir)}
    ckpt = JsonlCheckpointStore(checkpoint_path)
    loaded = ckpt.load_all()
    if not loaded:
        raise RuntimeError(f"No checkpoint records found in {checkpoint_path}")

    regraded_by_key: dict[str, dict[str, Any]] = {}
    records_by_cell: dict[str, list[ApiCaseRecord]] = {
        f"{m}::{mod.value}": [] for m in models for mod in modalities
    }

    for model in models:
        for modality in modalities:
            cell_key = f"{model}::{modality.value}"
            for cid, cdir in sorted(by_id.items()):
                matches = [
                    r
                    for r in loaded.values()
                    if r.get("model") == model and r.get("modality") == modality.value and r.get("case_id") == cid
                ]
                if not matches:
                    raise RuntimeError(f"Missing saved checkpoint record for {model} {modality.value} {cid}")
                raw = matches[-1]
                s = raw["submission"]
                sub = ReviewerSubmissionV2(
                    case_id=str(s["case_id"]),
                    decision=AuditDecision(s["decision"]),
                    confidence=float(s["confidence"]),
                    primary_flaw_class=None if s["primary_flaw_class"] is None else FlawTaxonomy(s["primary_flaw_class"]),
                    culprit_lines=tuple(int(x) for x in s.get("culprit_lines", [])),
                    violated_invariant=str(s.get("violated_invariant", "")),
                    diagnostic_code=s.get("diagnostic_code"),
                    predicted_metric_shift=s.get("predicted_metric_shift"),
                    predicted_shift_direction=s.get("predicted_shift_direction"),
                    explanation=str(s.get("explanation", "")),
                )
                new_grade = grade_submission(cdir, sub, timeout_s=grader_timeout_s, shm_root=shm_root)
                updated = dict(raw)
                updated["grade"] = new_grade.to_dict()
                regraded_by_key[updated["call_key"]] = updated
                records_by_cell[cell_key].append(_record_from_checkpoint(updated))

    # Atomically rewrite checkpoint with updated grades
    tmp_ckpt = checkpoint_path.with_suffix(".jsonl.tmp")
    with tmp_ckpt.open("w", encoding="utf-8") as fh:
        for rec_dict in regraded_by_key.values():
            fh.write(json.dumps(rec_dict, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp_ckpt.replace(checkpoint_path)

    cells_summary: dict[str, Any] = {}
    total_eur = 0.0
    total_tokens = 0
    for cell_key, recs in records_by_cell.items():
        summary = summarize_api_cell(recs)
        model_name, mod_name = cell_key.split("::", 1)
        cells_summary[cell_key] = {
            "provider": AuthorizedProvider.MISTRAL.value,
            "model": model_name,
            "modality": mod_name,
            **summary,
        }
        total_eur += summary["total_cost_eur"]
        total_tokens += summary["total_tokens"]

    report: dict[str, Any] = {
        "benchmark": "ExecAudit-Bench v2",
        "evaluator": "Mistral API Multi-Model Evaluator (M0/M1)",
        "provider": AuthorizedProvider.MISTRAL.value,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": list(models),
        "modalities": [m.value for m in modalities],
        "budget_cap_eur": DEFAULT_BUDGET_CAP_EUR,
        "total_cost_eur": round(total_eur, 6),
        "live_spend_eur": 0.0,
        "total_tokens": total_tokens,
        "checkpoint_path": str(checkpoint_path),
        "cells": cells_summary,
        "runs": {ck: [r.to_dict() for r in recs] for ck, recs in records_by_cell.items()},
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def regrade_vibe_report_file(
    vibe_json_path: Path,
    *,
    vibe_md_path: Path | None = None,
    cases_dir: Path = CASES_DIR,
    shm_root: Path = Path("/dev/shm"),
    grader_timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Re-grade saved Vibe M2 submissions in `vibe_json_path` under a verified numpy-enabled sandbox."""
    from benchmarks.execaudit_v2.eval_vibe import (
        _record_from_dict,
        render_markdown_report,
        summarize_modality_records,
    )

    ensure_grader_sandbox_ready()
    by_id = {CaseMetaV2.from_json(d / "case_meta.json").case_id: d for d in discover_v2_cases(cases_dir)}
    data = json.loads(vibe_json_path.read_text(encoding="utf-8"))

    for mod_name, raw_recs in list(data.get("runs", {}).items()):
        updated_dicts: list[dict[str, Any]] = []
        updated_objs = []
        for raw in raw_recs:
            s = raw["submission"]
            sub = ReviewerSubmissionV2(
                case_id=str(s["case_id"]),
                decision=AuditDecision(s["decision"]),
                confidence=float(s["confidence"]),
                primary_flaw_class=None if s["primary_flaw_class"] is None else FlawTaxonomy(s["primary_flaw_class"]),
                culprit_lines=tuple(int(x) for x in s.get("culprit_lines", [])),
                violated_invariant=str(s.get("violated_invariant", "")),
                diagnostic_code=s.get("diagnostic_code"),
                predicted_metric_shift=s.get("predicted_metric_shift"),
                predicted_shift_direction=s.get("predicted_shift_direction"),
                explanation=str(s.get("explanation", "")),
            )
            new_grade = grade_submission(by_id[sub.case_id], sub, timeout_s=grader_timeout_s, shm_root=shm_root)
            rec_copy = dict(raw)
            rec_copy["grade"] = new_grade.to_dict()
            updated_dicts.append(rec_copy)
            updated_objs.append(_record_from_dict(rec_copy))
        data["runs"][mod_name] = updated_dicts
        if updated_objs:
            data.setdefault("modality_summaries", {})[mod_name] = summarize_modality_records(updated_objs)

    vibe_json_path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if vibe_md_path is not None:
        vibe_md_path.write_text(render_markdown_report(data), encoding="utf-8")
    return data


def build_multimodel_baseline_report(
    *,
    lint_report: dict[str, Any],
    api_report: dict[str, Any],
    vibe_m2_reports: list[tuple[str, dict[str, Any]]],
    prior_vibe_baseline: dict[str, Any] | None = None,
    output_json: Path = DEFAULT_MULTIMODEL_JSON,
    output_md: Path = DEFAULT_MULTIMODEL_MD,
) -> dict[str, Any]:
    """Assemble the canonical `multimodel_baseline_n10.{json,md}` matrix across M_lint, M0, M1, and M2."""
    rows: list[dict[str, Any]] = []

    # 1. Static AST/Heuristic Linter (M_lint)
    lbm = lint_report["benchmark_metrics"]
    rows.append(
        {
            "modality": "M_lint",
            "evaluator": "Static AST/Heuristic Linter",
            "model": "ast-heuristic-v1",
            "budget_note": "static CPU",
            "benchmark_metrics": lbm,
            "parse_rate": 1.0,
            "mean_steps": 0.0,
            "total_tokens": 0,
            "cost_eur": 0.0,
            "cost_note": "€0.0000 (CPU)",
            "wall_time_s": lint_report["total_wall_time_s"],
            "by_stratum": lint_report["by_stratum"],
        }
    )

    # 2. Mistral API M0 & M1 across models
    for cell_key, cell in api_report.get("cells", {}).items():
        rows.append(
            {
                "modality": cell["modality"],
                "evaluator": "Mistral API",
                "model": cell["model"],
                "budget_note": "1-shot JSON",
                "benchmark_metrics": cell["benchmark_metrics"],
                "parse_rate": cell["parse_rate"],
                "mean_steps": 1.0,
                "total_tokens": cell["total_tokens"],
                "cost_eur": cell["total_cost_eur"],
                "cost_note": f"€{cell['total_cost_eur']:.4f}",
                "wall_time_s": cell["total_wall_time_s"],
                "by_stratum": cell["by_stratum"],
            }
        )

    # 3. Prior Round 14 Vibe M0/M1/M2 (12 turns) reference if provided
    prior_ref_rows: list[dict[str, Any]] = []
    if prior_vibe_baseline is not None:
        vmodels = ",".join(prior_vibe_baseline.get("vibe_models", ["mistral-5-0-flash"]))
        for m_name in ("M0", "M1", "M2"):
            ms = prior_vibe_baseline.get("modality_summaries", {}).get(m_name)
            if not ms:
                continue
            prior_ref_rows.append(
                {
                    "modality": f"{m_name} (R14 ref)",
                    "evaluator": "Mistral Vibe CLI (R14 <=12t/180s)",
                    "model": vmodels,
                    "budget_note": "<=12 turns, 180s" if m_name == "M2" else "1-shot",
                    "benchmark_metrics": ms["benchmark_metrics"],
                    "parse_rate": ms["parse_rate"],
                    "mean_steps": ms["mean_steps"],
                    "total_tokens": ms["total_tokens"],
                    "cost_eur": 0.0,
                    "cost_note": "€0.00 (Vibe OIDC)",
                    "wall_time_s": ms["total_wall_time_s"],
                    "by_stratum": ms["by_stratum"],
                }
            )

    # 4. Upgraded Round 15 Vibe M2 (20 turns / 300s) across models
    for label, vrep in vibe_m2_reports:
        ms = vrep.get("modality_summaries", {}).get("M2")
        if not ms:
            continue
        cfg = vrep.get("config", {})
        max_t = cfg.get("m2_max_turns", 20)
        tlim = cfg.get("m2_time_limit_s", 300)
        rows.append(
            {
                "modality": "M2",
                "evaluator": "Mistral Vibe CLI (executable)",
                "model": label,
                "budget_note": f"<={max_t} turns, {tlim}s",
                "benchmark_metrics": ms["benchmark_metrics"],
                "parse_rate": ms["parse_rate"],
                "mean_steps": ms["mean_steps"],
                "total_tokens": ms["total_tokens"],
                "cost_eur": 0.0,
                "cost_note": "€0.00 (Vibe OIDC)",
                "wall_time_s": ms["total_wall_time_s"],
                "by_stratum": ms["by_stratum"],
            }
        )

    # Sort rows cleanly by modality order: M_lint -> M0 -> M1 -> M2
    mod_order = {"M_lint": 0, "M0": 1, "M1": 2, "M2": 3}
    rows.sort(key=lambda r: (mod_order.get(r["modality"], 9), r["model"]))

    payload: dict[str, Any] = {
        "benchmark": "ExecAudit-Bench v2",
        "suite": "Multi-Model + Static-Linter Baseline Matrix (n=10)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spend_policy": {
            "authorized_api_providers": [AuthorizedProvider.MISTRAL.value],
            "anthropic_spend_usd": 0.0,
            "kaggle_spend_usd": 0.0,
            "mistral_api_spend_eur": api_report.get("total_cost_eur", 0.0),
            "mistral_api_budget_cap_eur": api_report.get("budget_cap_eur", DEFAULT_BUDGET_CAP_EUR),
            "mistral_vibe_oidc_cost_eur": 0.0,
        },
        "matrix_rows": rows,
        "prior_r14_vibe_reference": prior_ref_rows,
        "components": {
            "static_linter": lint_report,
            "mistral_api_m0_m1": api_report,
            "vibe_m2_upgraded": {label: vrep for label, vrep in vibe_m2_reports},
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_multimodel_markdown(payload), encoding="utf-8")
    return payload


def render_multimodel_markdown(payload: dict[str, Any]) -> str:
    sp = payload["spend_policy"]
    lines = [
        "# ExecAudit-Bench v2 — Multi-Model & Static-Linter Baseline Matrix (`n=10`)",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        "- **Cases:** `10` total (`5` verified Dec-2026 external GitHub PRs `ext_01..ext_05` + `5` 3-stratum hard clean negative controls `ctrl_01..ctrl_05`)",
        f"- **Spend Accounting:** Mistral API `€{sp['mistral_api_spend_eur']:.4f}` (cap `€{sp['mistral_api_budget_cap_eur']:.2f}`), Mistral Vibe OIDC `€0.00`, Anthropic `$0.00`, Kaggle `$0.00`.",
        "- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`).",
        "",
        "## Headline Comparison (`M_lint` vs. `M0` vs. `M1` vs. `M2`)",
        "",
        "| Modality | Evaluator | Model | Budget | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse | Cost | Wall (s) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in payload["matrix_rows"]:
        bm = row["benchmark_metrics"]
        lines.append(
            f"| `{row['modality']}` | {row['evaluator']} | `{row['model']}` | {row['budget_note']} | "
            f"{bm['tpr']:.3f} | {bm['tnr']:.3f} | {bm['fpr']:.3f} | {bm['youden_j']:.3f} | "
            f"{bm['f1']:.3f} | {bm['mcc']:.3f} | {bm['mean_brier']:.3f} | "
            f"{bm['diagnostic_discrimination_rate']:.3f} | {bm['direction_accuracy']:.3f} | "
            f"**{bm['mean_audit_at_1']:.3f}** | {row['parse_rate']:.3f} | {row['cost_note']} | {row['wall_time_s']:.1f} |"
        )

    prior_rows = payload.get("prior_r14_vibe_reference") or []
    if prior_rows:
        lines.extend(
            [
                "",
                "## Prior Round 14 Vibe Reference (`mistral-5-0-flash`, `<=12` turns / `180s`)",
                "",
                "| Modality | Model | Budget | TPR | TNR | FPR | Youden's J | Diag Disc. | Audit@1 | Parse |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in prior_rows:
            bm = row["benchmark_metrics"]
            lines.append(
                f"| `{row['modality']}` | `{row['model']}` | {row['budget_note']} | "
                f"{bm['tpr']:.3f} | {bm['tnr']:.3f} | {bm['fpr']:.3f} | {bm['youden_j']:.3f} | "
                f"{bm['diagnostic_discrimination_rate']:.3f} | **{bm['mean_audit_at_1']:.3f}** | {row['parse_rate']:.3f} |"
            )

    # Per-case breakdown across M_lint, M1 models, and M2 models
    lines.extend(["", "## Per-Case Audit@1 & Decision Matrix", ""])
    lint_runs = {r["case_id"]: r for r in payload["components"]["static_linter"]["runs"]}
    api_runs = payload["components"]["mistral_api_m0_m1"]["runs"]
    vibe_m2 = payload["components"]["vibe_m2_upgraded"]

    m1_keys = sorted(k for k in api_runs if k.endswith("::M1"))
    m2_models = sorted(vibe_m2.keys())
    headers = ["Case", "GT", "Stratum", "`M_lint`"] + [f"`M1:{k.split('::')[0]}`" for k in m1_keys] + [f"`M2:{m}`" for m in m2_models]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(":---" for _ in headers) + " |")

    def _cell_str(rec: dict[str, Any] | None) -> str:
        if not rec:
            return "-"
        g = rec["grade"]
        raw_dec = g["submitted_decision"]
        dec = raw_dec.value if hasattr(raw_dec, "value") else str(raw_dec)
        dec_short = "FLAW" if dec == "MATERIAL_FLAW" else dec
        diag = "PASS" if g["diagnostic_discriminates"] else ("FP-R" if g["diagnostic_false_reject"] else "-")
        return f"`{dec_short}/{diag}/{g['audit_at_1']:.1f}`"

    for cid in sorted(lint_runs.keys()):
        lr = lint_runs[cid]
        cols = [f"`{cid}`", f"`{lr['ground_truth_decision']}`", f"`{lr['stratum']}`", _cell_str(lr)]
        for k in m1_keys:
            by_cid = {r["case_id"]: r for r in api_runs[k]}
            cols.append(_cell_str(by_cid.get(cid)))
        for m in m2_models:
            by_cid = {r["case_id"]: r for r in vibe_m2[m].get("runs", {}).get("M2", [])}
            cols.append(_cell_str(by_cid.get(cid)))
        lines.append("| " + " | ".join(cols) + " |")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-model Mistral API M0/M1 evaluator for ExecAudit-Bench v2.")
    ap.add_argument("--provider", default="mistral", help="Authorized provider (ONLY 'mistral' allowed).")
    ap.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MISTRAL_MODELS),
        help="Mistral API models to evaluate on M0 and M1.",
    )
    ap.add_argument(
        "--modalities",
        nargs="+",
        default=["M0", "M1"],
        choices=["M0", "M1"],
        help="Modalities to run via Mistral API (default: M0 M1).",
    )
    ap.add_argument(
        "--max-budget-eur",
        type=float,
        default=DEFAULT_BUDGET_CAP_EUR,
        help="Hard EUR budget cap (must be <= 20.00).",
    )
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    ap.add_argument("--output-json", type=Path, default=DEFAULT_API_JSON)
    ap.add_argument("--case", default=None, help="Optional single case filter.")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint records.")
    ap.add_argument(
        "--regrade-only",
        action="store_true",
        help="Re-grade saved checkpoint & --vibe-m2-json submissions under verified numpy sandbox (zero API calls).",
    )
    ap.add_argument(
        "--assemble-multimodel",
        action="store_true",
        help="Also run M_lint and merge optional --vibe-m2-json inputs into multimodel_baseline_n10.{json,md}.",
    )
    ap.add_argument(
        "--vibe-m2-json",
        action="append",
        default=[],
        help="Repeatable LABEL=PATH entries for upgraded Vibe M2 JSON reports.",
    )
    ap.add_argument("--prior-vibe-json", type=Path, default=DEFAULT_RESULTS_DIR / "vibe_modality_baseline.json")
    ap.add_argument("--multimodel-json", type=Path, default=DEFAULT_MULTIMODEL_JSON)
    ap.add_argument("--multimodel-md", type=Path, default=DEFAULT_MULTIMODEL_MD)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    auth_provider = validate_authorized_provider(args.provider)
    ensure_grader_sandbox_ready()
    modalities = tuple(EvaluationModality(m) for m in args.modalities)

    if args.regrade_only:
        api_report = regrade_api_checkpoint_and_report(
            checkpoint_path=args.checkpoint,
            cases_dir=CASES_DIR,
            models=tuple(args.models),
            modalities=modalities,
            output_json=args.output_json,
        )
    else:
        budget_guard = BudgetGuard(max_budget_eur=args.max_budget_eur)
        api_key = load_mistral_api_key()
        client = MistralApiClient(
            provider=auth_provider,
            api_key=api_key,
            budget_guard=budget_guard,
        )
        api_report = evaluate_mistral_api_matrix(
            cases_dir=CASES_DIR,
            models=tuple(args.models),
            modalities=modalities,
            provider=auth_provider,
            client=client,
            checkpoint_path=args.checkpoint,
            only_case=args.case,
            resume=not args.no_resume,
            output_json=args.output_json,
        )

    print("\n=== ExecAudit-Bench v2 Mistral API Summary ===")
    for ck, cell in api_report["cells"].items():
        bm = cell["benchmark_metrics"]
        print(
            f"{ck:30s} TPR={bm['tpr']:.3f} FPR={bm['fpr']:.3f} J={bm['youden_j']:.3f} "
            f"Diag={bm['diagnostic_discrimination_rate']:.3f} Audit@1={bm['mean_audit_at_1']:.3f} "
            f"Parse={cell['parse_rate']:.3f} Cost=€{cell['total_cost_eur']:.4f}"
        )

    if args.assemble_multimodel:
        lint_report = evaluate_static_linter(cases_dir=CASES_DIR)
        vibe_m2_reports: list[tuple[str, dict[str, Any]]] = []
        for entry in args.vibe_m2_json:
            if "=" not in entry:
                raise ValueError(f"--vibe-m2-json entry must be LABEL=PATH, got {entry!r}")
            label, pstr = entry.split("=", 1)
            vpath = Path(pstr)
            if args.regrade_only:
                vmd = vpath.with_suffix(".md")
                vrep = regrade_vibe_report_file(vpath, vibe_md_path=vmd if vmd.exists() else None, cases_dir=CASES_DIR)
            else:
                vrep = json.loads(vpath.read_text(encoding="utf-8"))
            vibe_m2_reports.append((label.strip(), vrep))
        prior_vibe = (
            json.loads(args.prior_vibe_json.read_text(encoding="utf-8"))
            if args.prior_vibe_json and args.prior_vibe_json.is_file()
            else None
        )
        build_multimodel_baseline_report(
            lint_report=lint_report,
            api_report=api_report,
            vibe_m2_reports=vibe_m2_reports,
            prior_vibe_baseline=prior_vibe,
            output_json=args.multimodel_json,
            output_md=args.multimodel_md,
        )
        print(f"Wrote unified report to {args.multimodel_json} and {args.multimodel_md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
