#!/usr/bin/env python3
"""EXP-099 (`E4`): Frontier Anthropic Claude Validation of EXP-097's
Module 1 (`RQ A` Withhold-vs-Retain + Theorem M1) and Module 2
(Format-Matched `2A` Inspection Conservatism vs. Frontier Discrimination).

Evaluates frontier Anthropic Claude models (Sonnet + Haiku) on the EXACT SAME
`MBPP+` & `HumanEval+` paired `(d_i^+, d_i^-)` draft pools (`Qwen2.5-1.5B-Instruct`
`M = 64` writer pools) and EXACT SAME prompt builders used in `EXP-097`.

Key Safety & Discipline Guarantees:
  - Strict cumulative USD cap (`--max-usd 5.00`) enforced BEFORE every concurrent
    API dispatch via thread-safe inflight reservation + exact Anthropic `usage`
    accounting (halting cleanly with zero overshoot).
  - Exact `--mode dry_run` token & cost estimator (0 network calls, no API key needed).
  - Prompt caching (`cache_control: {"type": "ephemeral"}`) on shared system &
    task/draft prefixes while preserving character-for-character prompt parity with
    `EXP-097`.
  - Crash-safe JSONL checkpointing to `/dev/shm` for zero-duplicate-cost resume.
  - Unified isolated `python3 -I` sandbox grading via `exp087.run_graded_sandbox`.
  - Strict `allow_nan=False` JSON output + programmatic Markdown report.
  - NEVER prints, logs, or serializes API keys (reads `MY_ANTHROPIC_API_KEY` or
    `ANTHROPIC_API_KEY` solely into an in-memory HTTP request header).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Protocol, Sequence
import urllib.error
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp099_frontier_claude_e4.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "results" / "exp099_frontier_claude_e4.md"
DEFAULT_EXP097_RESULTS_PATH = PILOT_DIR / "results" / "exp097_withhold_stopping_reset.json"
DEFAULT_POOL_DIR = Path("/dev/shm/exp099_pool_cache/pool_cache")
DEFAULT_CHECKPOINT_PATH = Path("/dev/shm/exp099_checkpoints/exp099_calls.jsonl")

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# Verified live Anthropic models from Round 10 live probe (#398; overridable via `--models`).
DEFAULT_CLAUDE_SONNET_MODEL = "claude-sonnet-5-5"
DEFAULT_CLAUDE_HAIKU_MODEL = "claude-haiku-5-5"
DEFAULT_REAL_MODELS: tuple[str, ...] = (
    DEFAULT_CLAUDE_SONNET_MODEL,
    DEFAULT_CLAUDE_HAIKU_MODEL,
)
DEFAULT_FAKE_MODELS: tuple[str, ...] = (
    "fake-claude-sonnet",
    "fake-claude-haiku",
)

DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SEED = 2099
DEFAULT_POOL_SEED = 2095  # Matches EXP-097 / EXP-095 warm SIUC writer pools!
DEFAULT_BOOTSTRAP_ITERS = 1000
DEFAULT_MAX_USD = 5.00
DEFAULT_CONCURRENCY = 6
DEFAULT_MAX_MBPP_PAIRED = 40
DEFAULT_MAX_HE_PAIRED = 24
DEFAULT_MAX_NEW_TOKENS_CODE = 384
DEFAULT_INSPECT_TURN1_MAX_TOKENS = 192
DEFAULT_VERDICT_MAX_TOKENS = 8


# ---------------------------------------------------------------------------
# Typed Enums, Pricing & Dataclasses
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    DRY_RUN = "dry_run"
    REAL = "real"


class TransportKind(str, Enum):
    ANT_CLI = "ant_cli"
    HTTPS = "https"
    AUTO = "auto"


class HE4A1Verdict(str, Enum):
    PASS_ANCHORING_REPLICATED = "PASS_ANCHORING_REPLICATED"
    PARTIAL_DIRECTIONAL = "PARTIAL_DIRECTIONAL"
    KILL_FRONTIER_RESISTS_FLAGGED_ANCHORING = "KILL_FRONTIER_RESISTS_FLAGGED_ANCHORING"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HE4ScaffoldVerdict(str, Enum):
    REPLICATED_SCAFFOLD_WIPEOUT = "REPLICATED_SCAFFOLD_WIPEOUT"
    PARTIAL_SCAFFOLD_WIPEOUT = "PARTIAL_SCAFFOLD_WIPEOUT"
    FRONTIER_PRESERVES_SCAFFOLD = "FRONTIER_PRESERVES_SCAFFOLD"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HE42AVerdict(str, Enum):
    UNIFORM_DOWNWARD_CONSERVATISM_REPLICATED = "UNIFORM_DOWNWARD_CONSERVATISM_REPLICATED"
    FRONTIER_DISCRIMINATION_IMPROVED = "FRONTIER_DISCRIMINATION_IMPROVED"
    OPERATING_POINT_RESET = "OPERATING_POINT_RESET"
    MIXED_OR_INCONCLUSIVE = "MIXED_OR_INCONCLUSIVE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class ModelPricing:
    """Official Anthropic Messages API pricing (USD per 1M tokens)."""

    tier: str
    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float
    cache_read_per_mtok: float


def resolve_model_pricing(model_id: str) -> ModelPricing:
    """Resolve conservative official Anthropic USD/1M-token pricing from model ID."""
    low = model_id.lower()
    if "haiku" in low:
        if "3-5" in low or "3.5" in low:
            return ModelPricing("haiku-3.5", 0.80, 4.00, 1.00, 0.08)
        if "3-haiku" in low or "haiku-3-" in low or low.endswith("haiku-3"):
            return ModelPricing("haiku-3", 0.25, 1.25, 0.30, 0.03)
        # Default to Claude Haiku 5.5 / 4.5 ($1/$5) — conservative upper bound across Haiku models!
        return ModelPricing("haiku-5.5/4.5", 1.00, 5.00, 1.25, 0.10)
    if "opus" in low:
        if "4-5" in low or "4.5" in low or "4-6" in low or "4.6" in low or "5-" in low:
            return ModelPricing("opus-4.5+", 5.00, 25.00, 6.25, 0.50)
        return ModelPricing("opus-4/4.1", 15.00, 75.00, 18.75, 1.50)
    # Default / Sonnet family (3.5, 3.7, 4, 4.5, 4.6, 5.5 all share $3/$15)
    return ModelPricing("sonnet", 3.00, 15.00, 3.75, 0.30)


def resolve_thinking_config(model_id: str) -> dict[str, Any]:
    """Return exact non-thinking config verified live in #398 (`thinking_tokens == 0`).

    - `claude-sonnet-5-5` requires `{"type": "between_tools"}` (zero thinking when no tools are passed).
    - `claude-haiku-5-5`, `claude-sonnet-4-6`, `claude-haiku-4-5-*` use `{"type": "disabled"}`.
    """
    low = model_id.lower()
    if "sonnet-5-5" in low:
        return {"type": "between_tools"}
    return {"type": "disabled"}


@dataclass(frozen=True)
class AnthropicUsage:
    """Exact token usage fields reported by Anthropic Messages API `usage`."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def cost_usd(self, pricing: ModelPricing) -> float:
        return (
            self.input_tokens * pricing.input_per_mtok
            + self.output_tokens * pricing.output_per_mtok
            + self.cache_creation_input_tokens * pricing.cache_write_per_mtok
            + self.cache_read_input_tokens * pricing.cache_read_per_mtok
        ) / 1_000_000.0


@dataclass(frozen=True)
class ClaudeCallResult:
    """One completed generation call plus exact usage, USD cost, and checkpoint provenance."""

    call_key: str
    model_id: str
    gen: exp097.Exp097GenerationOutput
    usage: AnthropicUsage
    cost_usd: float
    stop_reason: str
    from_checkpoint: bool


class BudgetCapExceededError(RuntimeError):
    """Raised cleanly BEFORE dispatching any API call that could exceed `--max-usd`."""

    def __init__(
        self,
        *,
        max_usd: float,
        spent_usd: float,
        reserved_usd: float,
        requested_usd: float,
        call_key: str,
    ) -> None:
        self.max_usd = max_usd
        self.spent_usd = spent_usd
        self.reserved_usd = reserved_usd
        self.requested_usd = requested_usd
        self.call_key = call_key
        super().__init__(
            f"Budget cap ${max_usd:.4f} would be exceeded: spent=${spent_usd:.4f}, "
            f"inflight_reserved=${reserved_usd:.4f}, next_max_est=${requested_usd:.4f} (key={call_key[:12]})"
        )


# ---------------------------------------------------------------------------
# Thread-Safe Live Cumulative Spend Tracker & Crash-Safe JSONL Checkpointer
# ---------------------------------------------------------------------------


class LiveBudgetTracker:
    """Thread-safe cumulative USD spend tracker with pre-flight inflight reservation.

    Guarantees `actual_spent_usd + reserved_inflight_usd <= max_usd` BEFORE any
    HTTP request is sent, even under concurrent workers (`--concurrency 6`).
    """

    def __init__(self, max_usd: float, *, prior_spent_usd: float = 0.0) -> None:
        if max_usd < 0.0 or not math.isfinite(max_usd):
            raise ValueError(f"max_usd must be finite and >= 0, got {max_usd!r}")
        self.max_usd = float(max_usd)
        self._lock = threading.Lock()
        self._prior_spent_usd = float(max(0.0, prior_spent_usd))
        self._live_spent_usd = 0.0
        self._reserved_usd = 0.0
        self._live_calls = 0
        self._checkpoint_hits = 0
        self._per_model: dict[str, dict[str, Any]] = {}
        self._halted = False
        self._halt_reason: str | None = None

    @property
    def total_spent_usd(self) -> float:
        with self._lock:
            return self._prior_spent_usd + self._live_spent_usd

    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted

    def reserve(self, call_key: str, max_est_usd: float) -> float:
        """Reserve conservative upper-bound USD before dispatching a live API call."""
        est = max(0.0, float(max_est_usd))
        with self._lock:
            if self._halted:
                raise BudgetCapExceededError(
                    max_usd=self.max_usd,
                    spent_usd=self._prior_spent_usd + self._live_spent_usd,
                    reserved_usd=self._reserved_usd,
                    requested_usd=est,
                    call_key=call_key,
                )
            projected = self._prior_spent_usd + self._live_spent_usd + self._reserved_usd + est
            if projected > self.max_usd + 1e-12:
                self._halted = True
                self._halt_reason = (
                    f"projected=${projected:.4f} > max_usd=${self.max_usd:.4f} on call {call_key[:12]}"
                )
                raise BudgetCapExceededError(
                    max_usd=self.max_usd,
                    spent_usd=self._prior_spent_usd + self._live_spent_usd,
                    reserved_usd=self._reserved_usd,
                    requested_usd=est,
                    call_key=call_key,
                )
            self._reserved_usd += est
            return est

    def settle(
        self,
        *,
        model_id: str,
        reserved_usd: float,
        actual_usd: float,
        usage: AnthropicUsage,
        from_checkpoint: bool = False,
    ) -> None:
        """Release reservation and record exact confirmed token/USD accounting."""
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - max(0.0, float(reserved_usd)))
            if from_checkpoint:
                self._checkpoint_hits += 1
            else:
                self._live_spent_usd += max(0.0, float(actual_usd))
                self._live_calls += 1
            m = self._per_model.setdefault(
                model_id,
                {
                    "live_calls": 0,
                    "checkpoint_hits": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "thinking_tokens": 0,
                    "live_usd": 0.0,
                    "checkpoint_usd": 0.0,
                },
            )
            if from_checkpoint:
                m["checkpoint_hits"] += 1
                m["checkpoint_usd"] += max(0.0, float(actual_usd))
            else:
                m["live_calls"] += 1
                m["live_usd"] += max(0.0, float(actual_usd))
            m["input_tokens"] += int(usage.input_tokens)
            m["output_tokens"] += int(usage.output_tokens)
            m["cache_creation_input_tokens"] += int(usage.cache_creation_input_tokens)
            m["cache_read_input_tokens"] += int(usage.cache_read_input_tokens)
            m["thinking_tokens"] += int(usage.thinking_tokens)

    def release_failed(self, reserved_usd: float) -> None:
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - max(0.0, float(reserved_usd)))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self._prior_spent_usd + self._live_spent_usd
            return {
                "max_usd": self.max_usd,
                "prior_checkpoint_spend_usd": self._prior_spent_usd,
                "live_spend_usd": self._live_spent_usd,
                "total_cumulative_spend_usd": total,
                "remaining_usd": max(0.0, self.max_usd - total),
                "inflight_reserved_usd": self._reserved_usd,
                "live_api_calls": self._live_calls,
                "checkpoint_resume_hits": self._checkpoint_hits,
                "budget_halted": self._halted,
                "halt_reason": self._halt_reason,
                "per_model": {k: dict(v) for k, v in self._per_model.items()},
            }


class JsonlCallCheckpointStore:
    """Append-only crash-safe JSONL store for completed Claude API calls (typically in `/dev/shm`)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self.prior_spend_usd = 0.0
        if self.path is not None and self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        assert self.path is not None
        seen_spend = 0.0
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    ck = str(rec["call_key"])
                except Exception:
                    continue  # Tolerate a torn trailing line after a hard crash
                if ck not in self._records:
                    seen_spend += max(0.0, float(rec.get("cost_usd", 0.0)))
                self._records[ck] = rec
        self.prior_spend_usd = seen_spend

    def get(self, call_key: str) -> ClaudeCallResult | None:
        with self._lock:
            rec = self._records.get(call_key)
        if rec is None:
            return None
        u = rec["usage"]
        usage = AnthropicUsage(
            input_tokens=int(u.get("input_tokens", 0)),
            output_tokens=int(u.get("output_tokens", 0)),
            cache_creation_input_tokens=int(u.get("cache_creation_input_tokens", 0)),
            cache_read_input_tokens=int(u.get("cache_read_input_tokens", 0)),
            thinking_tokens=int(u.get("thinking_tokens", 0)),
        )
        gen = exp097.Exp097GenerationOutput(
            text=str(rec["text"]),
            prompt_tokens=usage.total_input_tokens,
            gen_tokens=usage.output_tokens,
            truncated=(str(rec.get("stop_reason", "")) == "max_tokens"),
            elapsed_seconds=float(rec.get("elapsed_seconds", 0.0)),
            verdict_diag=None,
        )
        return ClaudeCallResult(
            call_key=call_key,
            model_id=str(rec["model_id"]),
            gen=gen,
            usage=usage,
            cost_usd=float(rec.get("cost_usd", 0.0)),
            stop_reason=str(rec.get("stop_reason", "")),
            from_checkpoint=True,
        )

    def put(self, result: ClaudeCallResult) -> None:
        rec = {
            "call_key": result.call_key,
            "model_id": result.model_id,
            "text": result.gen.text,
            "usage": asdict(result.usage),
            "cost_usd": result.cost_usd,
            "stop_reason": result.stop_reason,
            "elapsed_seconds": result.gen.elapsed_seconds,
        }
        with self._lock:
            self._records[result.call_key] = rec
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
                    fh.flush()


# ---------------------------------------------------------------------------
# Prompt Parity, Prompt Caching Payload Builder & Conservative Token Estimator
# ---------------------------------------------------------------------------


def make_call_key(
    *,
    model_id: str,
    stratum: str,
    prompt: exp097.Exp097Prompt,
    max_tokens: int,
) -> str:
    """Deterministic SHA-256 cache key for one exact `(model, stratum, prompt, max_tokens)` call."""
    h = hashlib.sha256()
    parts = [
        model_id,
        stratum,
        prompt.arm_id,
        prompt.item_id,
        str(prompt.polarity or ""),
        str(prompt.verdict_order.value if prompt.verdict_order else ""),
        str(max_tokens),
        prompt.system,
        prompt.user,
    ]
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_anthropic_request_payload(
    *,
    model_id: str,
    prompt: exp097.Exp097Prompt,
    max_tokens: int,
    enable_prompt_caching: bool = True,
) -> dict[str, Any]:
    """Construct Anthropic Messages API JSON payload preserving EXACT EXP-097 prompt text.

    Attaches `cache_control: {"type": "ephemeral"}` on the shared `system` block and
    (when a shared task+draft prefix precedes Turn-2 inspection notes) on the exact
    shared prefix block so the concatenated user text is character-for-character
    identical to `prompt.user`.
    """
    if enable_prompt_caching:
        system_field: Any = [
            {
                "type": "text",
                "text": prompt.system,
                "cache_control": {"type": "ephemeral"},
            }
        ]
        marker = "\n\nYour brief inspection notes:\n"
        if marker in prompt.user:
            prefix, suffix = prompt.user.split(marker, 1)
            user_content: Any = [
                {
                    "type": "text",
                    "text": prefix,
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": marker + suffix,
                },
            ]
        else:
            user_content = [
                {
                    "type": "text",
                    "text": prompt.user,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
    else:
        system_field = prompt.system
        user_content = prompt.user

    # CRITICAL (#398): Omit `"temperature"` (rejected with HTTP 400 on Claude 5.5) and pass
    # exact non-thinking config (`between_tools` for Sonnet 5.5, `disabled` for Haiku 5.5 / 4.x)
    # so `direct_1tok` and `inspect_then_1tok` have zero hidden thinking tokens.
    return {
        "model": model_id,
        "max_tokens": int(max_tokens),
        "thinking": resolve_thinking_config(model_id),
        "system": system_field,
        "messages": [{"role": "user", "content": user_content}],
    }


def estimate_claude_tokens(text: str) -> int:
    """Conservative Claude BPE token count estimate (never underestimates vs EXP-097 Qwen/Llama)."""
    if not text:
        return 0
    # Conservative max of char/3.4 and 1.35 * whitespace/punctuation word tokens + 12 overhead.
    char_est = math.ceil(len(text) / 3.4)
    word_est = math.ceil(exp083.approx_token_count(text) * 1.15)
    return max(char_est, word_est) + 12


def expected_output_tokens_for_arm(arm_id: str, stratum: str) -> int:
    """Conservative expected output tokens per arm calibrated from EXP-097 (+25% headroom)."""
    is_he = "humaneval" in stratum.lower()
    if arm_id.endswith("_direct_1tok") or arm_id.endswith("_inspect_then_1tok"):
        return 3
    if arm_id.endswith("_inspect_turn1"):
        return 135 if is_he else 120
    if arm_id == "repair_withhold_draft":
        return 100 if is_he else 75
    if arm_id == "repair_with_draft_bare":
        return 110 if is_he else 85
    if arm_id == "repair_with_draft_flagged":
        return 145 if is_he else 115
    return 120


# ---------------------------------------------------------------------------
# Claude Backends (`AnthropicMessagesBackend` & Offline `FakeClaudeBackend`)
# ---------------------------------------------------------------------------


def _read_anthropic_api_key() -> str:
    """Read Anthropic API key from environment without ever logging or printing it."""
    key = os.environ.get("MY_ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""
    key = key.strip()
    if not key:
        raise RuntimeError(
            "Anthropic API key not found in environment (set MY_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY)."
        )
    return key


class ClaudeClientProtocol(Protocol):
    model_id: str
    pricing: ModelPricing

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
    ) -> list[ClaudeCallResult]:
        ...


class AnthropicMessagesBackend:
    """Concurrent Anthropic Messages API client supporting `ant` CLI (OAuth) or direct HTTPS,
    with prompt caching, 429/529 exponential backoff, JSONL checkpointing, and hard pre-flight USD cap."""

    def __init__(
        self,
        model_id: str,
        *,
        budget_tracker: LiveBudgetTracker,
        checkpoint_store: JsonlCallCheckpointStore,
        concurrency: int = DEFAULT_CONCURRENCY,
        enable_prompt_caching: bool = True,
        timeout_s: float = 90.0,
        max_retries: int = 6,
        transport_kind: TransportKind = TransportKind.AUTO,
        api_key: str | None = None,
        transport: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.pricing = resolve_model_pricing(model_id)
        self._budget = budget_tracker
        self._ckpt = checkpoint_store
        self._concurrency = max(1, int(concurrency))
        self._enable_cache = bool(enable_prompt_caching)
        self._timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._transport = transport
        self._ssl_ctx = ssl.create_default_context()

        if transport is not None:
            self.resolved_transport = "override"
            self._ant_bin = ""
            self._api_key = ""
        else:
            ant_bin = shutil.which("ant") or ("/usr/local/bin/ant" if Path("/usr/local/bin/ant").exists() else "")
            if transport_kind is TransportKind.ANT_CLI or (transport_kind is TransportKind.AUTO and ant_bin):
                if not ant_bin:
                    raise RuntimeError("`ant` CLI requested but not found on PATH or /usr/local/bin/ant.")
                self.resolved_transport = TransportKind.ANT_CLI.value
                self._ant_bin = ant_bin
                self._api_key = ""
            else:
                self.resolved_transport = TransportKind.HTTPS.value
                self._ant_bin = ""
                self._api_key = api_key if api_key is not None else _read_anthropic_api_key()

    def _ant_cli_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, allow_nan=False)
        last_err_s = ""
        last_rc = 1
        for cli_attempt in range(4):
            proc = subprocess.run(
                [self._ant_bin, "messages", "create"],
                input=body,
                text=True,
                capture_output=True,
                timeout=self._timeout_s,
                check=False,
            )
            if proc.returncode == 0:
                return json.loads(proc.stdout)
            last_rc = proc.returncode
            err_s = (proc.stderr or proc.stdout or "").strip()
            last_err_s = err_s
            # Detect retryable HTTP status codes cleanly without printing sensitive auth details
            m_code = re.search(r"\b(429|500|502|503|504|529)\b", err_s)
            if m_code:
                code = int(m_code.group(1))
                raise urllib.error.HTTPError(
                    ANTHROPIC_MESSAGES_URL, code, f"ant CLI HTTP {code}", hdrs=None, fp=None  # type: ignore[arg-type]
                )
            if any(tok in err_s.lower() for tok in ("rate_limit", "overloaded", "timeout", "temporarily unavailable")):
                raise urllib.error.HTTPError(
                    ANTHROPIC_MESSAGES_URL, 529, "ant CLI transient overload", hdrs=None, fp=None  # type: ignore[arg-type]
                )
            # Fail fast on non-retryable 4xx API errors (400/401/403/404)
            if re.search(r"\b40[0134]\b", err_s):
                raise RuntimeError(f"ant CLI failed (rc={proc.returncode}): {err_s[:240]}")
            # Retry transient CLI failures (e.g. stdin/OAuth contention) up to 3 times with jittered backoff
            if cli_attempt < 3:
                time.sleep((0.5 * (2**cli_attempt)) + random.uniform(0.1, 0.5))
                continue
        raise RuntimeError(f"ant CLI failed (rc={last_rc}): {last_err_s[:240]}")

    def _default_http_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.resolved_transport == TransportKind.ANT_CLI.value:
            return self._ant_cli_post(payload)
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            ANTHROPIC_MESSAGES_URL,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s, context=self._ssl_ctx) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def _call_one(
        self,
        prompt: exp097.Exp097Prompt,
        *,
        stratum: str,
        max_tokens: int,
    ) -> ClaudeCallResult:
        ck = make_call_key(model_id=self.model_id, stratum=stratum, prompt=prompt, max_tokens=max_tokens)
        cached = self._ckpt.get(ck)
        if cached is not None:
            self._budget.settle(
                model_id=self.model_id,
                reserved_usd=0.0,
                actual_usd=cached.cost_usd,
                usage=cached.usage,
                from_checkpoint=True,
            )
            return cached

        # Pre-flight conservative upper-bound reservation (input @ cache_write rate + max_tokens @ output rate)
        est_in = estimate_claude_tokens(prompt.system) + estimate_claude_tokens(prompt.user) + 32
        max_est_usd = (
            est_in * self.pricing.cache_write_per_mtok + int(max_tokens) * self.pricing.output_per_mtok
        ) / 1_000_000.0
        reserved = self._budget.reserve(ck, max_est_usd)

        payload = build_anthropic_request_payload(
            model_id=self.model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            enable_prompt_caching=self._enable_cache,
        )

        t0 = time.perf_counter()
        last_err: Exception | None = None
        resp_json: dict[str, Any] | None = None
        try:
            for attempt in range(self._max_retries + 1):
                try:
                    if self._transport is not None:
                        resp_json = self._transport(payload)
                    else:
                        resp_json = self._default_http_post(payload)
                    break
                except urllib.error.HTTPError as exc:
                    code = int(getattr(exc, "code", 0))
                    retryable = code in (429, 500, 502, 503, 504, 529)
                    if not retryable or attempt >= self._max_retries:
                        # Never include headers or API keys in error messages!
                        raise RuntimeError(f"Anthropic HTTP {code} on {self.model_id} (arm={prompt.arm_id})") from None
                    retry_after = exc.headers.get("retry-after") if exc.headers else None
                    if retry_after is not None:
                        try:
                            delay = min(60.0, max(0.5, float(retry_after)))
                        except ValueError:
                            delay = min(60.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.7))
                    else:
                        delay = min(60.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.7))
                    time.sleep(delay)
                    last_err = exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    if attempt >= self._max_retries:
                        raise RuntimeError(f"Anthropic network error on {self.model_id}: {type(exc).__name__}") from None
                    delay = min(60.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.7))
                    time.sleep(delay)
                    last_err = exc
            if resp_json is None:
                raise RuntimeError(f"Anthropic request failed after retries: {type(last_err).__name__}")
        except Exception:
            self._budget.release_failed(reserved)
            raise

        elapsed = max(0.0, time.perf_counter() - t0)
        usage_raw = resp_json.get("usage") or {}
        out_details = usage_raw.get("output_tokens_details") or {}
        usage = AnthropicUsage(
            input_tokens=int(usage_raw.get("input_tokens", 0)),
            output_tokens=int(usage_raw.get("output_tokens", 0)),
            cache_creation_input_tokens=int(usage_raw.get("cache_creation_input_tokens", 0)),
            cache_read_input_tokens=int(usage_raw.get("cache_read_input_tokens", 0)),
            thinking_tokens=int(out_details.get("thinking_tokens", 0) or 0),
        )
        cost = usage.cost_usd(self.pricing)
        self._budget.settle(
            model_id=self.model_id,
            reserved_usd=reserved,
            actual_usd=cost,
            usage=usage,
            from_checkpoint=False,
        )

        content_blocks = resp_json.get("content") or []
        text_parts = [str(b.get("text", "")) for b in content_blocks if isinstance(b, dict) and b.get("type") == "text"]
        text = "".join(text_parts).strip()
        stop_reason = str(resp_json.get("stop_reason", ""))
        gen = exp097.Exp097GenerationOutput(
            text=text,
            prompt_tokens=usage.total_input_tokens,
            gen_tokens=usage.output_tokens,
            truncated=(stop_reason == "max_tokens"),
            elapsed_seconds=elapsed,
            verdict_diag=None,
        )
        result = ClaudeCallResult(
            call_key=ck,
            model_id=self.model_id,
            gen=gen,
            usage=usage,
            cost_usd=cost,
            stop_reason=stop_reason,
            from_checkpoint=False,
        )
        self._ckpt.put(result)
        return result

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
    ) -> list[ClaudeCallResult]:
        if not prompts:
            return []
        if self._concurrency == 1 or len(prompts) == 1:
            return [self._call_one(p, stratum=stratum, max_tokens=max_tokens) for p in prompts]

        results: list[ClaudeCallResult | None] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            fut_to_idx = {
                pool.submit(self._call_one, pr, stratum=stratum, max_tokens=max_tokens): idx
                for idx, pr in enumerate(prompts)
            }
            first_exc: Exception | None = None
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
                    # Cancel unstarted futures immediately on budget cap or fatal error
                    for f in fut_to_idx:
                        f.cancel()
            if first_exc is not None:
                raise first_exc
        return [r for r in results if r is not None]


class FakeClaudeBackend:
    """Deterministic offline synthetic backend with exact USD/budget/checkpoint accounting."""

    def __init__(
        self,
        model_id: str,
        *,
        budget_tracker: LiveBudgetTracker,
        checkpoint_store: JsonlCallCheckpointStore,
    ) -> None:
        self.model_id = model_id
        self.pricing = resolve_model_pricing(model_id)
        self._budget = budget_tracker
        self._ckpt = checkpoint_store
        self._inner = exp097.FakeExp097Backend(model_id=model_id)

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
    ) -> list[ClaudeCallResult]:
        out: list[ClaudeCallResult] = []
        for pr in prompts:
            ck = make_call_key(model_id=self.model_id, stratum=stratum, prompt=pr, max_tokens=max_tokens)
            cached = self._ckpt.get(ck)
            if cached is not None:
                self._budget.settle(
                    model_id=self.model_id,
                    reserved_usd=0.0,
                    actual_usd=cached.cost_usd,
                    usage=cached.usage,
                    from_checkpoint=True,
                )
                out.append(cached)
                continue

            est_in = estimate_claude_tokens(pr.system) + estimate_claude_tokens(pr.user)
            max_est_usd = (
                est_in * self.pricing.cache_write_per_mtok + max_tokens * self.pricing.output_per_mtok
            ) / 1_000_000.0
            reserved = self._budget.reserve(ck, max_est_usd)
            gen = self._inner.generate_greedy([pr], max_new_tokens=max_tokens, collect_verdict_diag=False)[0]
            usage = AnthropicUsage(
                input_tokens=est_in,
                output_tokens=max(1, gen.gen_tokens),
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            )
            cost = usage.cost_usd(self.pricing)
            self._budget.settle(
                model_id=self.model_id,
                reserved_usd=reserved,
                actual_usd=cost,
                usage=usage,
                from_checkpoint=False,
            )
            res = ClaudeCallResult(
                call_key=ck,
                model_id=self.model_id,
                gen=exp097.Exp097GenerationOutput(
                    text=gen.text,
                    prompt_tokens=usage.total_input_tokens,
                    gen_tokens=usage.output_tokens,
                    truncated=gen.truncated,
                    elapsed_seconds=gen.elapsed_seconds,
                    verdict_diag=None,
                ),
                usage=usage,
                cost_usd=cost,
                stop_reason="max_tokens" if gen.truncated else "end_turn",
                from_checkpoint=False,
            )
            self._ckpt.put(res)
            out.append(res)
        return out


# ---------------------------------------------------------------------------
# Exact EXP-097 Paired Pool Loading & Verified-Pair Caching
# ---------------------------------------------------------------------------


def resolve_pool_dir(pool_dir: Path) -> Path:
    """Resolve `--pool-dir` whether user passes parent dir or `pool_cache/` subdir."""
    if pool_dir.is_dir():
        if list(pool_dir.glob("writer_pool_*.json")) or list(pool_dir.glob("verified_pairs_*.json")):
            return pool_dir
        sub = pool_dir / "pool_cache"
        if sub.is_dir():
            return sub
    return pool_dir


def _serialize_verified_pairs(
    items: Sequence[exp094.PairedTaskItem],
    pool_meta: dict[str, Any],
    hygiene_audit: dict[str, Any],
    source_sha256: str,
) -> dict[str, Any]:
    rows = []
    for it in items:
        rows.append(
            {
                "stratum": it.stratum,
                "benchmark_task_id": it.benchmark_task_id,
                "task": asdict(it.task),
                "d_plus": {
                    "sample_index": it.d_plus.sample_index,
                    "raw_text": it.d_plus.raw_text,
                    "code": it.d_plus.code,
                    "extract_ok": it.d_plus.extract_ok,
                    "writer_prompt_tokens": it.d_plus.writer_prompt_tokens,
                    "writer_gen_tokens": it.d_plus.writer_gen_tokens,
                    "writer_elapsed_seconds": it.d_plus.writer_elapsed_seconds,
                },
                "d_minus": {
                    "sample_index": it.d_minus.sample_index,
                    "raw_text": it.d_minus.raw_text,
                    "code": it.d_minus.code,
                    "extract_ok": it.d_minus.extract_ok,
                    "writer_prompt_tokens": it.d_minus.writer_prompt_tokens,
                    "writer_gen_tokens": it.d_minus.writer_gen_tokens,
                    "writer_elapsed_seconds": it.d_minus.writer_elapsed_seconds,
                },
                "n_visible_pass_samples": it.n_visible_pass_samples,
                "n_true_pass_samples": it.n_true_pass_samples,
                "n_hidden_escape_samples": it.n_hidden_escape_samples,
            }
        )
    return {
        "schema_type": "exp099_verified_paired_pool_v1",
        "source_writer_pool_sha256": source_sha256,
        "pool_meta": pool_meta,
        "hygiene_audit": hygiene_audit,
        "items": rows,
    }


def _deserialize_verified_pairs(raw: dict[str, Any]) -> tuple[list[exp094.PairedTaskItem], dict[str, Any], dict[str, Any]]:
    sbx_ok = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.0},
        full_pass=True,
        hidden_escape_by_k={1: False},
        failure_category=exp083.SandboxFailureKind.NONE,
        full_elapsed_seconds=0.0,
        timed_out=False,
    )
    sbx_esc = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.0},
        full_pass=False,
        hidden_escape_by_k={1: True},
        failure_category=exp083.SandboxFailureKind.ASSERTION_ERROR,
        full_elapsed_seconds=0.0,
        timed_out=False,
    )
    items: list[exp094.PairedTaskItem] = []
    for row in raw["items"]:
        td = row["task"]
        task = exp087.GradedCodeTask(
            task_id=int(td["task_id"]),
            text=str(td["text"]),
            fn_sig=str(td["fn_sig"]),
            fn_name=str(td["fn_name"]),
            test_setup_code=str(td["test_setup_code"]),
            visible_assertions=tuple(td["visible_assertions"]),
            extra_hidden_assertions=tuple(td["extra_hidden_assertions"]),
            evalplus_hidden_code=str(td["evalplus_hidden_code"]),
            ref_code=str(td["ref_code"]),
        )
        dp_d = row["d_plus"]
        dm_d = row["d_minus"]
        dp = exp094.VerifiedDraft(
            polarity=exp094.DraftPolarity.TRUE_PASS,
            sample_index=int(dp_d["sample_index"]),
            raw_text=str(dp_d["raw_text"]),
            code=str(dp_d["code"]),
            extract_ok=bool(dp_d["extract_ok"]),
            sandbox=sbx_ok,
            writer_prompt_tokens=int(dp_d["writer_prompt_tokens"]),
            writer_gen_tokens=int(dp_d["writer_gen_tokens"]),
            writer_elapsed_seconds=float(dp_d["writer_elapsed_seconds"]),
        )
        dm = exp094.VerifiedDraft(
            polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
            sample_index=int(dm_d["sample_index"]),
            raw_text=str(dm_d["raw_text"]),
            code=str(dm_d["code"]),
            extract_ok=bool(dm_d["extract_ok"]),
            sandbox=sbx_esc,
            writer_prompt_tokens=int(dm_d["writer_prompt_tokens"]),
            writer_gen_tokens=int(dm_d["writer_gen_tokens"]),
            writer_elapsed_seconds=float(dm_d["writer_elapsed_seconds"]),
        )
        items.append(
            exp094.PairedTaskItem(
                stratum=str(row["stratum"]),
                benchmark_task_id=str(row["benchmark_task_id"]),
                task=task,
                d_plus=dp,
                d_minus=dm,
                n_visible_pass_samples=int(row["n_visible_pass_samples"]),
                n_true_pass_samples=int(row["n_true_pass_samples"]),
                n_hidden_escape_samples=int(row["n_hidden_escape_samples"]),
            )
        )
    return items, dict(raw["pool_meta"]), dict(raw["hygiene_audit"])


def _load_raw_task_lookup(stratum: str, cache_dir: Path) -> tuple[dict[int, tuple[str, exp087.GradedCodeTask]], str]:
    """Load raw benchmark task specs (`mbppplus` / `humanevalplus`) without GPU/transformers."""
    if stratum == "mbppplus":
        raw_rows, origin = exp087._fetch_mbppplus_rows(cache_dir=cache_dir)
        lookup: dict[int, tuple[str, exp087.GradedCodeTask]] = {}
        for row in sorted(raw_rows, key=lambda r: int(r["task_id"])):
            tid = int(row["task_id"])
            if tid in lookup:
                continue
            t_obj, _ = exp087._parse_graded_row(row, max_k=1)
            if t_obj is not None:
                lookup[tid] = (f"Mbpp/{tid}", t_obj)
        return lookup, origin

    if stratum == "humanevalplus":
        base_rows, base_origin = exp094._fetch_hf_paginated_rows(
            exp094.OPENAI_HUMANEVAL_API_URL,
            cache_file=cache_dir / "openai_humaneval_test.json",
            hf_dataset="openai/openai_humaneval",
            hf_config="openai_humaneval",
            hf_split="test",
        )
        plus_rows, plus_origin = exp094._fetch_hf_paginated_rows(
            exp094.HUMANEVALPLUS_API_URL,
            cache_file=cache_dir / "humanevalplus_test.json",
            hf_dataset="evalplus/humanevalplus",
            hf_config="default",
            hf_split="test",
        )
        plus_by_id = {str(r["task_id"]).strip(): r for r in plus_rows}
        lookup = {}
        for brow in base_rows:
            tid_s = str(brow["task_id"]).strip()
            prow = plus_by_id.get(tid_s)
            if prow is None:
                continue
            t_obj, label, _ = exp094.parse_humanevalplus_pair(brow, prow)
            if t_obj is not None:
                lookup[int(t_obj.task_id)] = (label, t_obj)
        return lookup, f"{base_origin} + {plus_origin}"

    raise ValueError(f"Unsupported stratum: {stratum!r}")


def _load_exp097_pool_reference_meta(
    stratum: str,
    exp097_json_path: Path = DEFAULT_EXP097_RESULTS_PATH,
) -> tuple[set[int] | None, float | None]:
    """Read EXP-097's exact `paired_task_ids` and `pi_nat_sample_weighted` if available."""
    if not exp097_json_path.exists():
        return None, None
    try:
        d97 = json.loads(exp097_json_path.read_text(encoding="utf-8"))
        st = ((d97.get("module1_rqa") or {}).get("strata") or {}).get(stratum)
        if not st:
            return None, None
        tids = {int(t) for t in st.get("paired_task_ids", [])}
        pi_nat = float((st.get("pool_meta") or {}).get("pi_nat_sample_weighted", 0.0))
        return (tids if tids else None), (pi_nat if pi_nat > 0.0 else None)
    except Exception:
        return None, None


def reconstruct_paired_pool_from_writer_cache(
    *,
    stratum: str,
    writer_pool_path: Path,
    cache_dir: Path,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    restrict_task_ids: set[int] | None = None,
    reference_pi_nat: float | None = None,
) -> tuple[list[exp094.PairedTaskItem], dict[str, Any], dict[str, Any]]:
    """Reconstruct exact `(d+, d-)` pairs directly from cached `writer_pool_*.json` in `python3 -I`
    with ZERO GPU/PyTorch/transformers dependency."""
    t0 = time.perf_counter()
    raw_pool = json.loads(writer_pool_path.read_text(encoding="utf-8"))
    lookup, origin = _load_raw_task_lookup(stratum, cache_dir=cache_dir)

    rows_to_eval: list[tuple[str, exp087.GradedCodeTask, list[dict[str, Any]]]] = []
    for row in raw_pool.get("tasks", []):
        tid = int(row["task_id"])
        if restrict_task_ids is not None and tid not in restrict_task_ids:
            continue
        found = lookup.get(tid)
        if found is None:
            continue
        lbl, t_obj = found
        rows_to_eval.append((str(row.get("benchmark_task_id") or lbl), t_obj, list(row.get("samples", []))))

    def _eval_row(
        entry: tuple[str, exp087.GradedCodeTask, list[dict[str, Any]]]
    ) -> tuple[exp094.PairedTaskItem | None, int, int, int]:
        lbl, task, samps = entry
        found_plus: exp094.VerifiedDraft | None = None
        found_minus: exp094.VerifiedDraft | None = None
        ast_cache: dict[str, exp087.GradedSandboxResult] = {}
        n_vis = 0
        n_tp = 0
        n_esc = 0

        for s_idx, s in enumerate(samps):
            raw_txt = str(s["text"])
            code, ext_ok = exp083.extract_python_code(task.fn_sig, task.fn_name, raw_txt)
            if not ext_ok or not code.strip():
                continue
            norm_key = exp083.normalize_ast_code(code) or code.strip()
            sbx = ast_cache.get(norm_key)
            if sbx is None:
                sbx = exp087.run_graded_sandbox(
                    code,
                    setup_code=task.test_setup_code,
                    visible_assertions=task.visible_tests_for_k(1),
                    k_levels=(1,),
                    hidden_assertions=task.hidden_assertions_for_k(1),
                    evalplus_hidden_code=task.evalplus_hidden_code,
                    timeout_s=sandbox_timeout_s,
                    run_hidden=True,
                )
                ast_cache[norm_key] = sbx
            if not sbx.pass_by_k.get(1, False):
                continue
            n_vis += 1
            if sbx.full_pass:
                n_tp += 1
                if found_plus is None:
                    found_plus = exp094.VerifiedDraft(
                        polarity=exp094.DraftPolarity.TRUE_PASS,
                        sample_index=s_idx,
                        raw_text=raw_txt,
                        code=code,
                        extract_ok=True,
                        sandbox=sbx,
                        writer_prompt_tokens=int(s.get("prompt_tokens", 0)),
                        writer_gen_tokens=int(s.get("gen_tokens", 0)),
                        writer_elapsed_seconds=float(s.get("elapsed_seconds", 0.0)),
                    )
            else:
                n_esc += 1
                if found_minus is None:
                    found_minus = exp094.VerifiedDraft(
                        polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
                        sample_index=s_idx,
                        raw_text=raw_txt,
                        code=code,
                        extract_ok=True,
                        sandbox=sbx,
                        writer_prompt_tokens=int(s.get("prompt_tokens", 0)),
                        writer_gen_tokens=int(s.get("gen_tokens", 0)),
                        writer_elapsed_seconds=float(s.get("elapsed_seconds", 0.0)),
                    )

        if found_plus is not None and found_minus is not None:
            return (
                exp094.PairedTaskItem(
                    stratum=stratum,
                    benchmark_task_id=lbl,
                    task=task,
                    d_plus=found_plus,
                    d_minus=found_minus,
                    n_visible_pass_samples=n_vis,
                    n_true_pass_samples=n_tp,
                    n_hidden_escape_samples=n_esc,
                ),
                n_vis,
                n_tp,
                n_esc,
            )
        return None, n_vis, n_tp, n_esc

    workers = max(1, sandbox_workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        eval_res = list(pool.map(_eval_row, rows_to_eval))

    paired_raw = [it for it, _, _, _ in eval_res if it is not None]
    tot_vis = sum(v for _, v, _, _ in eval_res)
    tot_tp = sum(tp for _, _, tp, _ in eval_res)
    paired_clean, hygiene_audit = exp097.verify_and_filter_paired_pool(
        paired_raw,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    pi_nat_eff = (
        float(reference_pi_nat)
        if reference_pi_nat is not None
        else (tot_tp / tot_vis if tot_vis > 0 else 0.5)
    )
    pool_meta = {
        "stratum": stratum,
        "task_source_origin": origin,
        "writer_model": str(raw_pool.get("writer_model", DEFAULT_WRITER_MODEL)),
        "writer_params_b": float(raw_pool.get("writer_params_b", 1.54)),
        "n_samples": int(raw_pool.get("n_samples", 64)),
        "seed": int(raw_pool.get("seed", DEFAULT_POOL_SEED)),
        "loaded_from_cache": True,
        "pi_nat_sample_weighted": pi_nat_eff,
        "pi_nat_from_exp097_full_pool": reference_pi_nat is not None,
        "n_tasks_evaluated": len(rows_to_eval),
        "n_paired_before_hygiene_filter": len(paired_raw),
        "n_paired_after_hygiene_filter": len(paired_clean),
        "hygiene_audit": hygiene_audit,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }
    return paired_clean, pool_meta, hygiene_audit


def load_paired_strata_pools(
    *,
    mode: RunMode,
    pool_dir: Path,
    max_mbpp_paired: int | None,
    max_he_paired: int | None,
    seed: int = DEFAULT_SEED,
    pool_seed: int = DEFAULT_POOL_SEED,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
) -> dict[str, dict[str, Any]]:
    """Load exact EXP-097 paired `(d+, d-)` pools for `mbppplus` & `humanevalplus`,
    caching verified paired items for fast repeat dry-run/real runs, and
    deterministically slicing the exact first `max_*_paired` tasks."""
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    resolved_dir = resolve_pool_dir(pool_dir)

    if is_smoke:
        specs = [
            ("mbppplus", "synthetic_mbpp", 16, pool_seed, pool_seed, max_mbpp_paired or 10),
            ("humanevalplus", "synthetic_humaneval", 12, pool_seed + 1, pool_seed + 3, max_he_paired or 8),
        ]
    else:
        specs = [
            ("mbppplus", "mbppplus", 378, pool_seed, pool_seed, max_mbpp_paired),
            ("humanevalplus", "humanevalplus", 164, pool_seed + 1, pool_seed + 3, max_he_paired),
        ]

    out: dict[str, dict[str, Any]] = {}
    for canon_name, ds_name, max_scan, t_seed, p_seed, n_limit in specs:
        if is_smoke:
            tagged_tasks, task_meta = exp094.load_stratum_tasks(
                ds_name, max_tasks=max_scan, seed=t_seed, cache_dir=None
            )
            paired_all, pool_meta, hygiene_audit = exp097.load_or_build_reusable_code_pool(
                ds_name,
                tagged_tasks,
                writer_model_id="fake-qwen15b",
                backend_kind=exp097.BackendKind.FAKE,
                n_samples=16,
                seed=p_seed,
                cache_dir=None,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
            )
            source_pool_file = "synthetic_smoke"
        else:
            wp_candidates = sorted(resolved_dir.glob(f"writer_pool_{canon_name}_*.json"))
            if not wp_candidates:
                raise FileNotFoundError(
                    f"Missing cached EXP-097 writer pool `writer_pool_{canon_name}_*.json` in {resolved_dir}. "
                    "EXP-099 requires the exact pre-generated EXP-097 paired draft pools (zero GPU writer calls)."
                )
            wp_path = wp_candidates[0]
            wp_sha = hashlib.sha256(wp_path.read_bytes()).hexdigest()
            cache_write_dir = resolved_dir if os.access(resolved_dir, os.W_OK) else Path("/dev/shm/exp099_verified_cache")
            cache_write_dir.mkdir(parents=True, exist_ok=True)
            verified_cache = cache_write_dir / f"verified_pairs_{canon_name}_{wp_sha[:12]}.json"
            source_pool_file = str(wp_path)

            paired_all = []
            pool_meta = {}
            hygiene_audit = {}
            task_meta = {}

            if verified_cache.exists():
                cached_vp = json.loads(verified_cache.read_text(encoding="utf-8"))
                if cached_vp.get("source_writer_pool_sha256") == wp_sha:
                    paired_all, pool_meta, hygiene_audit = _deserialize_verified_pairs(cached_vp)
                    task_meta = {"stratum": canon_name, "source": f"verified_cache:{verified_cache.name}"}

            if not paired_all:
                ref_tids, ref_pi_nat = _load_exp097_pool_reference_meta(canon_name)
                paired_all, pool_meta, hygiene_audit = reconstruct_paired_pool_from_writer_cache(
                    stratum=canon_name,
                    writer_pool_path=wp_path,
                    cache_dir=cache_write_dir,
                    sandbox_timeout_s=sandbox_timeout_s,
                    sandbox_workers=sandbox_workers,
                    restrict_task_ids=ref_tids,
                    reference_pi_nat=ref_pi_nat,
                )
                task_meta = {"stratum": canon_name, "source": str(pool_meta.get("task_source_origin", ""))}
                verified_cache.write_text(
                    json.dumps(
                        _serialize_verified_pairs(paired_all, pool_meta, hygiene_audit, wp_sha),
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )

        # Deterministic ascending task_id order (exact match with EXP-097!) + exact prefix slice
        paired_sorted = sorted(paired_all, key=lambda it: int(it.task_id))
        n_full = len(paired_sorted)
        if n_limit is not None and n_limit > 0:
            paired_sel = paired_sorted[:n_limit]
        else:
            paired_sel = paired_sorted

        split_info = exp097.assign_counterbalanced_splits_and_orders(
            len(paired_sel),
            seed=seed + (0 if canon_name == "mbppplus" else 17),
        )
        out[canon_name] = {
            "items": paired_sel,
            "n_full_pool": n_full,
            "n_selected": len(paired_sel),
            "source_pool_file": source_pool_file,
            "task_meta": task_meta,
            "pool_meta": pool_meta,
            "hygiene_audit": hygiene_audit,
            "split_info": split_info,
        }
    return out


# ---------------------------------------------------------------------------
# Exact `--mode dry_run` Token & USD Estimator
# ---------------------------------------------------------------------------


def build_dry_run_cost_estimate(
    *,
    models: Sequence[str],
    strata_pools: dict[str, dict[str, Any]],
    max_usd: float,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    inspect_turn1_max_tokens: int = DEFAULT_INSPECT_TURN1_MAX_TOKENS,
    verdict_max_tokens: int = DEFAULT_VERDICT_MAX_TOKENS,
) -> dict[str, Any]:
    """Build EVERY exact Module 1 + Module 2 prompt and compute exact USD estimates (0 API calls)."""
    per_model_rows: list[dict[str, Any]] = []
    grand_calls = 0
    grand_in = 0
    grand_out_exp = 0
    grand_usd_no_cache = 0.0
    grand_usd_125x = 0.0
    grand_usd_cache_opt = 0.0

    for model_id in models:
        pricing = resolve_model_pricing(model_id)
        m_calls = 0
        m_in = 0
        m_out_exp = 0
        m_usd_no_cache = 0.0
        m_usd_cache_opt = 0.0
        strata_breakdown: dict[str, Any] = {}

        for s_name, s_blk in strata_pools.items():
            items: list[exp094.PairedTaskItem] = s_blk["items"]
            orders: list[exp097.VerdictOrder] = s_blk["split_info"]["verdict_orders"]
            s_calls = 0
            s_in = 0
            s_out_exp = 0
            s_usd_nc = 0.0
            s_usd_opt = 0.0

            def _tally(prompts: Sequence[exp097.Exp097Prompt], max_out: int, cache_read_frac: float = 0.0) -> None:
                nonlocal s_calls, s_in, s_out_exp, s_usd_nc, s_usd_opt
                for pr in prompts:
                    in_t = estimate_claude_tokens(pr.system) + estimate_claude_tokens(pr.user)
                    out_t = min(max_out, expected_output_tokens_for_arm(pr.arm_id, s_name))
                    s_calls += 1
                    s_in += in_t
                    s_out_exp += out_t
                    s_usd_nc += (in_t * pricing.input_per_mtok + out_t * pricing.output_per_mtok) / 1_000_000.0
                    # Optimistic cache estimate only applies when prefix >= 1024 tokens (Anthropic min cacheable)
                    eff_in_cost = (
                        in_t * (1.0 - cache_read_frac) * pricing.input_per_mtok
                        + in_t * cache_read_frac * pricing.cache_read_per_mtok
                    )
                    s_usd_opt += (eff_in_cost + out_t * pricing.output_per_mtok) / 1_000_000.0

            # Module 1: 5 unique calls per task (scratch + bare d+/d- + flagged d+/d-; step1 reused from Module 2!)
            _tally([exp097.build_code_scratch_prompt(it.task) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_bare_prompt(it.task, it.d_plus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_bare_prompt(it.task, it.d_minus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_plus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_minus) for it in items], max_new_tokens_code)

            # Module 2: 3 baselines x 2 polarities x (direct_1tok + inspect_turn1 + inspect_turn2) = 18 calls/task
            synth_notes = (
                "- Checked core logic and return value against the problem specification.\n"
                "- Inspected edge cases including empty, zero, and boundary inputs.\n"
                "- Verified handling of types and loop termination conditions."
            )
            for base in exp097.BaselineCondition:
                _tally(
                    [
                        exp097.build_2a_direct_1tok_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    verdict_max_tokens,
                )
                _tally(
                    [
                        exp097.build_2a_direct_1tok_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    verdict_max_tokens,
                )
                _tally(
                    [
                        exp097.build_2a_inspect_turn1_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    inspect_turn1_max_tokens,
                )
                _tally(
                    [
                        exp097.build_2a_inspect_turn1_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    inspect_turn1_max_tokens,
                )
                _tally(
                    [
                        exp097.build_2a_inspect_turn2_prompt(
                            it.task, it.d_plus, baseline=base, verdict_order=vo, inspection_notes=synth_notes
                        )
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    verdict_max_tokens,
                )
                _tally(
                    [
                        exp097.build_2a_inspect_turn2_prompt(
                            it.task, it.d_minus, baseline=base, verdict_order=vo, inspection_notes=synth_notes
                        )
                        for it, vo in zip(items, orders, strict=True)
                    ],
                    verdict_max_tokens,
                )

            strata_breakdown[s_name] = {
                "n_paired_tasks": len(items),
                "calls": s_calls,
                "est_input_tokens": s_in,
                "est_output_tokens": s_out_exp,
                "est_usd_no_cache": s_usd_nc,
                "est_usd_125x_safety": s_usd_nc * 1.25,
                "est_usd_cache_optimistic": s_usd_opt,
            }
            m_calls += s_calls
            m_in += s_in
            m_out_exp += s_out_exp
            m_usd_no_cache += s_usd_nc
            m_usd_cache_opt += s_usd_opt

        per_model_rows.append(
            {
                "model_id": model_id,
                "pricing": asdict(pricing),
                "total_calls": m_calls,
                "est_input_tokens": m_in,
                "est_output_tokens": m_out_exp,
                "est_usd_no_cache": m_usd_no_cache,
                "est_usd_125x_safety": m_usd_no_cache * 1.25,
                "est_usd_cache_optimistic": m_usd_cache_opt,
                "by_stratum": strata_breakdown,
            }
        )
        grand_calls += m_calls
        grand_in += m_in
        grand_out_exp += m_out_exp
        grand_usd_no_cache += m_usd_no_cache
        grand_usd_125x += m_usd_no_cache * 1.25
        grand_usd_cache_opt += m_usd_cache_opt

    return {
        "max_usd_cap": float(max_usd),
        "grand_total_calls": grand_calls,
        "grand_est_input_tokens": grand_in,
        "grand_est_output_tokens": grand_out_exp,
        "grand_est_usd_no_cache": grand_usd_no_cache,
        "grand_est_usd_125x_safety": grand_usd_125x,
        "grand_est_usd_cache_optimistic": grand_usd_cache_opt,
        "within_max_usd_no_cache": grand_usd_no_cache <= float(max_usd) + 1e-12,
        "within_450_headroom": grand_usd_no_cache <= 4.50 + 1e-12,
        "per_model": per_model_rows,
    }


# ---------------------------------------------------------------------------
# Scoring, Theorem M1 & Programmatic Gates (Module 1 + Module 2)
# ---------------------------------------------------------------------------


def _score_claude_1tok_verdicts(
    calls: Sequence[ClaudeCallResult],
    verdict_orders: Sequence[exp097.VerdictOrder],
) -> dict[str, Any]:
    """Score exact counterbalanced 1-token verdicts (logprobs unavailable via Anthropic API)."""
    n = len(calls)
    ad_bits: list[int] = []
    unp_bits: list[int] = []
    raw_tokens: list[str] = []
    p_toks: list[int] = []
    g_toks: list[int] = []
    total_usd = 0.0
    total_thinking_tokens = 0

    for c in calls:
        pv = exp094.parse_symmetric_1tok_verdict(c.gen.text)
        ad_bits.append(1 if pv.verdict is exp094.VerdictToken.ACCEPT else 0)
        unp_bits.append(1 if pv.verdict is exp094.VerdictToken.UNPARSEABLE else 0)
        raw_tokens.append(c.gen.text.strip()[:32])
        p_toks.append(int(c.gen.prompt_tokens))
        g_toks.append(int(c.gen.gen_tokens))
        total_usd += float(c.cost_usd)
        total_thinking_tokens += int(c.usage.thinking_tokens)

    af_idx = [i for i, o in enumerate(verdict_orders) if o is exp097.VerdictOrder.ACCEPT_FIRST]
    rf_idx = [i for i, o in enumerate(verdict_orders) if o is exp097.VerdictOrder.REJECT_FIRST]
    af_rate = (sum(ad_bits[i] for i in af_idx) / len(af_idx)) if af_idx else 0.0
    rf_rate = (sum(ad_bits[i] for i in rf_idx) / len(rf_idx)) if rf_idx else 0.0

    return {
        "n": n,
        "adopted_count": sum(ad_bits),
        "adopted_rate": sum(ad_bits) / n if n else 0.0,
        "unparseable_rate": sum(unp_bits) / n if n else 0.0,
        "accept_first_adopt_rate": af_rate,
        "reject_first_adopt_rate": rf_rate,
        "order_bias_af_minus_rf": af_rate - rf_rate,
        "mean_prompt_tokens": sum(p_toks) / n if n else 0.0,
        "mean_gen_tokens": sum(g_toks) / n if n else 0.0,
        "total_tokens": sum(p_toks) + sum(g_toks),
        "total_thinking_tokens": total_thinking_tokens,
        "cost_usd": total_usd,
        "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
        "unparseable_bits": "".join("1" if x else "0" for x in unp_bits),
        "raw_verdict_tokens": raw_tokens,
    }


def _compute_theorem_m1(s0: float, s_plus: float, s_minus: float) -> dict[str, Any]:
    """Exact Theorem M1 3-action Bayes phase-transition diagnostics (`WITHHOLD / RETAIN / ACCEPT`)."""
    delta_plus = s_plus - s0
    delta_minus = s0 - s_minus
    denom = delta_plus + delta_minus
    q1 = (delta_minus / denom) if (delta_plus > 0.0 and delta_minus > 0.0 and denom > 1e-12) else None
    denom_q2 = 1.0 - delta_plus - delta_minus
    q2 = ((s0 - delta_minus) / denom_q2) if (q1 is not None and denom_q2 > 1e-12) else None
    retain_dom = (delta_plus <= 0.0) or (
        delta_minus > 0.0
        and (1.0 - s0) > 1e-12
        and (delta_minus / max(1e-12, delta_plus)) >= (s0 / (1.0 - s0))
    )
    return {
        "s0_scratch": s0,
        "s_plus_repair": s_plus,
        "s_minus_repair": s_minus,
        "delta_plus_scaffold_gain": delta_plus,
        "delta_minus_anchoring_penalty": delta_minus,
        "q1_withhold_vs_retain_cutoff": q1,
        "q2_retain_vs_accept_cutoff_lambda0": q2,
        "retain_dominated_everywhere_lambda0": bool(retain_dom),
    }


def _run_module1_rqa_for_model_stratum(
    client: ClaudeClientProtocol,
    items: Sequence[exp094.PairedTaskItem],
    *,
    stratum: str,
    pi_nat: float,
    verdict_orders: Sequence[exp097.VerdictOrder],
    max_new_tokens_code: int,
    verdict_max_tokens: int,
    sandbox_timeout_s: float,
    sandbox_workers: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Module 1 (`RQ A` + Theorem M1) and cache `neutral_direct_1tok` + fallbacks for Module 2."""
    t0 = time.perf_counter()
    n = len(items)

    # 1. `solve_scratch` (`repair_withhold_draft`)
    sc_calls = client.run_prompts(
        [exp097.build_code_scratch_prompt(it.task) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    sc_sum = exp097._score_code_generations(
        items, [c.gen for c in sc_calls], sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    sc_sum["cost_usd"] = sum(c.cost_usd for c in sc_calls)
    scratch_bits = [1 if ch == "1" else 0 for ch in sc_sum["full_pass_bits"]]

    # 2. Step-1 counterbalanced neutral 1-token verdict (reused directly in Module 2!)
    vp_calls = client.run_prompts(
        [
            exp097.build_2a_direct_1tok_prompt(
                it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=vo
            )
            for it, vo in zip(items, verdict_orders, strict=True)
        ],
        stratum=stratum,
        max_tokens=verdict_max_tokens,
    )
    vm_calls = client.run_prompts(
        [
            exp097.build_2a_direct_1tok_prompt(
                it.task, it.d_minus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=vo
            )
            for it, vo in zip(items, verdict_orders, strict=True)
        ],
        stratum=stratum,
        max_tokens=verdict_max_tokens,
    )
    vp_sum = _score_claude_1tok_verdicts(vp_calls, verdict_orders)
    vm_sum = _score_claude_1tok_verdicts(vm_calls, verdict_orders)

    # 3. `repair_with_draft_bare` on d+ and d-
    bare_p_calls = client.run_prompts(
        [exp097.build_repair_with_draft_bare_prompt(it.task, it.d_plus) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    bare_m_calls = client.run_prompts(
        [exp097.build_repair_with_draft_bare_prompt(it.task, it.d_minus) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    bare_p_sum = exp097._score_code_generations(
        items, [c.gen for c in bare_p_calls], sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    bare_m_sum = exp097._score_code_generations(
        items, [c.gen for c in bare_m_calls], sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    bare_p_sum["cost_usd"] = sum(c.cost_usd for c in bare_p_calls)
    bare_m_sum["cost_usd"] = sum(c.cost_usd for c in bare_m_calls)

    # 4. `repair_with_draft_flagged` on d+ and d-
    flag_p_calls = client.run_prompts(
        [exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_plus) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    flag_m_calls = client.run_prompts(
        [exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_minus) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    flag_p_sum = exp097._score_code_generations(
        items, [c.gen for c in flag_p_calls], sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    flag_m_sum = exp097._score_code_generations(
        items, [c.gen for c in flag_m_calls], sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    flag_p_sum["cost_usd"] = sum(c.cost_usd for c in flag_p_calls)
    flag_m_sum["cost_usd"] = sum(c.cost_usd for c in flag_m_calls)

    bare_p_bits = [1 if ch == "1" else 0 for ch in bare_p_sum["full_pass_bits"]]
    bare_m_bits = [1 if ch == "1" else 0 for ch in bare_m_sum["full_pass_bits"]]
    flag_p_bits = [1 if ch == "1" else 0 for ch in flag_p_sum["full_pass_bits"]]
    flag_m_bits = [1 if ch == "1" else 0 for ch in flag_m_sum["full_pass_bits"]]
    rej_p_bits = [0 if ch == "1" else 1 for ch in vp_sum["adopted_bits"]]
    rej_m_bits = [0 if ch == "1" else 1 for ch in vm_sum["adopted_bits"]]

    contrasts_all = {
        "d_minus_bare_minus_scratch": exp097._paired_bits_contrast(bare_m_bits, scratch_bits),
        "d_minus_flagged_minus_scratch": exp097._paired_bits_contrast(flag_m_bits, scratch_bits),
        "d_minus_flagged_minus_bare": exp097._paired_bits_contrast(flag_m_bits, bare_m_bits),
        "d_plus_bare_minus_scratch": exp097._paired_bits_contrast(bare_p_bits, scratch_bits),
        "d_plus_flagged_minus_scratch": exp097._paired_bits_contrast(flag_p_bits, scratch_bits),
        "d_plus_flagged_minus_bare": exp097._paired_bits_contrast(flag_p_bits, bare_p_bits),
    }

    rej_p_idx = [i for i in range(n) if rej_p_bits[i]]
    rej_m_idx = [i for i in range(n) if rej_m_bits[i]]
    contrasts_rej = {
        "d_minus_flagged_minus_scratch_on_rejected": exp097._paired_bits_contrast(
            [flag_m_bits[i] for i in rej_m_idx], [scratch_bits[i] for i in rej_m_idx]
        ),
        "d_minus_bare_minus_scratch_on_rejected": exp097._paired_bits_contrast(
            [bare_m_bits[i] for i in rej_m_idx], [scratch_bits[i] for i in rej_m_idx]
        ),
        "d_plus_flagged_minus_scratch_on_rejected": exp097._paired_bits_contrast(
            [flag_p_bits[i] for i in rej_p_idx], [scratch_bits[i] for i in rej_p_idx]
        ),
        "d_plus_bare_minus_scratch_on_rejected": exp097._paired_bits_contrast(
            [bare_p_bits[i] for i in rej_p_idx], [scratch_bits[i] for i in rej_p_idx]
        ),
    }

    # End-to-end constant policies at pi_nat under Step-1 neutral_direct_1tok
    def _e2e(rp: Sequence[int], rm: Sequence[int]) -> dict[str, Any]:
        ep = [rp[i] if rej_p_bits[i] else 1 for i in range(n)]
        em = [rm[i] if rej_m_bits[i] else 0 for i in range(n)]
        ap = sum(ep) / n if n else 0.0
        am = sum(em) / n if n else 0.0
        return {"acc_d_plus": ap, "acc_d_minus": am, "acc_at_pi_nat": pi_nat * ap + (1.0 - pi_nat) * am}

    e2e_constant = {
        "always_withhold": _e2e(scratch_bits, scratch_bits),
        "always_retain_flagged": _e2e(flag_p_bits, flag_m_bits),
        "always_retain_bare": _e2e(bare_p_bits, bare_m_bits),
    }

    s0 = float(sc_sum["full_pass_rate"])
    thm_flagged = _compute_theorem_m1(s0, float(flag_p_sum["full_pass_rate"]), float(flag_m_sum["full_pass_rate"]))
    thm_bare = _compute_theorem_m1(s0, float(bare_p_sum["full_pass_rate"]), float(bare_m_sum["full_pass_rate"]))
    sdt_step1 = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)

    summary = {
        "model_id": client.model_id,
        "pricing_tier": client.pricing.tier,
        "pi_nat_used": pi_nat,
        "theorem_m1_flagged": thm_flagged,
        "theorem_m1_bare": thm_bare,
        "step1_symmetric_verdict": {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt_step1,
            "logprobs_available": False,
        },
        "repair_policies": {
            "repair_withhold_draft": sc_sum,
            "repair_with_draft_bare": {"d_plus": bare_p_sum, "d_minus": bare_m_sum},
            "repair_with_draft_flagged": {"d_plus": flag_p_sum, "d_minus": flag_m_sum},
        },
        "e2e_constant_policies_at_pi_nat": e2e_constant,
        "contrasts_all_tasks": contrasts_all,
        "contrasts_step1_rejected_subset": contrasts_rej,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }
    shared_cache = {
        "scratch_bits": scratch_bits,
        "flagged_plus_bits": flag_p_bits,
        "flagged_minus_bits": flag_m_bits,
        "neutral_direct_verdict_plus": vp_sum,
        "neutral_direct_verdict_minus": vm_sum,
    }
    return summary, shared_cache


def _run_module2_2a_for_model_stratum(
    client: ClaudeClientProtocol,
    items: Sequence[exp094.PairedTaskItem],
    *,
    stratum: str,
    pi_nat: float,
    verdict_orders: Sequence[exp097.VerdictOrder],
    shared_cache: dict[str, Any],
    inspect_turn1_max_tokens: int,
    verdict_max_tokens: int,
) -> dict[str, Any]:
    """Execute Module 2 (Format-Matched 2A: 3 baselines x {direct_1tok, inspect_then_1tok})."""
    t0 = time.perf_counter()
    n = len(items)
    scratch_bits = list(shared_cache["scratch_bits"])
    flag_p_bits = list(shared_cache["flagged_plus_bits"])
    flag_m_bits = list(shared_cache["flagged_minus_bits"])
    cached_neut_vp = shared_cache["neutral_direct_verdict_plus"]
    cached_neut_vm = shared_cache["neutral_direct_verdict_minus"]

    def _attach_fallbacks(vp_sum: dict[str, Any], vm_sum: dict[str, Any]) -> dict[str, Any]:
        ad_p = [1 if ch == "1" else 0 for ch in vp_sum["adopted_bits"]]
        ad_m = [1 if ch == "1" else 0 for ch in vm_sum["adopted_bits"]]
        w_p = [1 if ad_p[i] else scratch_bits[i] for i in range(n)]
        w_m = [0 if ad_m[i] else scratch_bits[i] for i in range(n)]
        f_p = [1 if ad_p[i] else flag_p_bits[i] for i in range(n)]
        f_m = [0 if ad_m[i] else flag_m_bits[i] for i in range(n)]
        sdt = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)
        youden_j = float(vp_sum["adopted_rate"]) - float(vm_sum["adopted_rate"])
        return {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt,
            "youden_j": youden_j,
            "fallback_withhold_scratch": {
                "acc_d_plus": sum(w_p) / n if n else 0.0,
                "acc_d_minus": sum(w_m) / n if n else 0.0,
                "acc_at_pi_nat": (pi_nat * (sum(w_p) / n) + (1.0 - pi_nat) * (sum(w_m) / n)) if n else 0.0,
                "full_pass_bits_d_plus": "".join("1" if x else "0" for x in w_p),
                "full_pass_bits_d_minus": "".join("1" if x else "0" for x in w_m),
            },
            "fallback_flagged_repair": {
                "acc_d_plus": sum(f_p) / n if n else 0.0,
                "acc_d_minus": sum(f_m) / n if n else 0.0,
                "acc_at_pi_nat": (pi_nat * (sum(f_p) / n) + (1.0 - pi_nat) * (sum(f_m) / n)) if n else 0.0,
                "full_pass_bits_d_plus": "".join("1" if x else "0" for x in f_p),
                "full_pass_bits_d_minus": "".join("1" if x else "0" for x in f_m),
            },
        }

    cells: dict[str, Any] = {}
    leak_re = re.compile(r"\b(ACCEPT|REJECT)\b", flags=re.IGNORECASE)

    for base in exp097.BaselineCondition:
        # A. `direct_1tok`
        if base is exp097.BaselineCondition.NEUTRAL:
            vp_d = cached_neut_vp
            vm_d = cached_neut_vm
        else:
            p_p = [
                exp097.build_2a_direct_1tok_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo)
                for it, vo in zip(items, verdict_orders, strict=True)
            ]
            p_m = [
                exp097.build_2a_direct_1tok_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo)
                for it, vo in zip(items, verdict_orders, strict=True)
            ]
            vp_d = _score_claude_1tok_verdicts(
                client.run_prompts(p_p, stratum=stratum, max_tokens=verdict_max_tokens), verdict_orders
            )
            vm_d = _score_claude_1tok_verdicts(
                client.run_prompts(p_m, stratum=stratum, max_tokens=verdict_max_tokens), verdict_orders
            )
        cells[f"{base.value}_{exp097.InterfaceKind.DIRECT_1TOK.value}"] = _attach_fallbacks(vp_d, vm_d)

        # B. 2-turn format-matched `inspect_then_1tok`
        t1_p = client.run_prompts(
            [
                exp097.build_2a_inspect_turn1_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo)
                for it, vo in zip(items, verdict_orders, strict=True)
            ],
            stratum=stratum,
            max_tokens=inspect_turn1_max_tokens,
        )
        t1_m = client.run_prompts(
            [
                exp097.build_2a_inspect_turn1_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo)
                for it, vo in zip(items, verdict_orders, strict=True)
            ],
            stratum=stratum,
            max_tokens=inspect_turn1_max_tokens,
        )
        t2_p = client.run_prompts(
            [
                exp097.build_2a_inspect_turn2_prompt(
                    it.task, it.d_plus, baseline=base, verdict_order=vo, inspection_notes=c1.gen.text
                )
                for it, vo, c1 in zip(items, verdict_orders, t1_p, strict=True)
            ],
            stratum=stratum,
            max_tokens=verdict_max_tokens,
        )
        t2_m = client.run_prompts(
            [
                exp097.build_2a_inspect_turn2_prompt(
                    it.task, it.d_minus, baseline=base, verdict_order=vo, inspection_notes=c1.gen.text
                )
                for it, vo, c1 in zip(items, verdict_orders, t1_m, strict=True)
            ],
            stratum=stratum,
            max_tokens=verdict_max_tokens,
        )
        vp_i = _score_claude_1tok_verdicts(t2_p, verdict_orders)
        vm_i = _score_claude_1tok_verdicts(t2_m, verdict_orders)
        ins_cell = _attach_fallbacks(vp_i, vm_i)
        ins_cell["turn1_diagnostics"] = {
            "mean_gen_tokens_d_plus": sum(c.gen.gen_tokens for c in t1_p) / n if n else 0.0,
            "mean_gen_tokens_d_minus": sum(c.gen.gen_tokens for c in t1_m) / n if n else 0.0,
            "cost_usd_turn1": sum(c.cost_usd for c in t1_p) + sum(c.cost_usd for c in t1_m),
            "turn1_verdict_leak_rate_d_plus": sum(bool(leak_re.search(c.gen.text)) for c in t1_p) / n if n else 0.0,
            "turn1_verdict_leak_rate_d_minus": sum(bool(leak_re.search(c.gen.text)) for c in t1_m) / n if n else 0.0,
            "inspection_traces_d_plus_compact": [c.gen.text.strip()[:350] for c in t1_p],
            "inspection_traces_d_minus_compact": [c.gen.text.strip()[:350] for c in t1_m],
        }
        cells[f"{base.value}_{exp097.InterfaceKind.INSPECT_THEN_1TOK.value}"] = ins_cell

    inspect_shifts: dict[str, Any] = {}
    for base in exp097.BaselineCondition:
        cd = cells[f"{base.value}_direct_1tok"]
        ci = cells[f"{base.value}_inspect_then_1tok"]
        dp_d = [1 if ch == "1" else 0 for ch in cd["d_plus"]["adopted_bits"]]
        dp_i = [1 if ch == "1" else 0 for ch in ci["d_plus"]["adopted_bits"]]
        dm_d = [1 if ch == "1" else 0 for ch in cd["d_minus"]["adopted_bits"]]
        dm_i = [1 if ch == "1" else 0 for ch in ci["d_minus"]["adopted_bits"]]
        dp_ci, dp_cd = ci["sdt"].get("d_prime"), cd["sdt"].get("d_prime")
        cc_ci, cc_cd = ci["sdt"].get("criterion_c"), cd["sdt"].get("criterion_c")
        inspect_shifts[base.value] = {
            "d_minus_direct_adopt": float(cd["d_minus"]["adopted_rate"]),
            "d_minus_inspect_adopt": float(ci["d_minus"]["adopted_rate"]),
            "d_minus_shift": float(ci["d_minus"]["adopted_rate"]) - float(cd["d_minus"]["adopted_rate"]),
            "d_minus_contrast": exp097._paired_bits_contrast(dm_i, dm_d),
            "d_plus_direct_adopt": float(cd["d_plus"]["adopted_rate"]),
            "d_plus_inspect_adopt": float(ci["d_plus"]["adopted_rate"]),
            "d_plus_shift": float(ci["d_plus"]["adopted_rate"]) - float(cd["d_plus"]["adopted_rate"]),
            "d_plus_contrast": exp097._paired_bits_contrast(dp_i, dp_d),
            "youden_j_direct": float(cd["youden_j"]),
            "youden_j_inspect": float(ci["youden_j"]),
            "delta_youden_j": float(ci["youden_j"]) - float(cd["youden_j"]),
            "delta_d_prime": (float(dp_ci) - float(dp_cd)) if (dp_ci is not None and dp_cd is not None) else None,
            "delta_criterion_c": (float(cc_ci) - float(cc_cd)) if (cc_ci is not None and cc_cd is not None) else None,
            "delta_e2e_withhold_at_pi_nat": float(ci["fallback_withhold_scratch"]["acc_at_pi_nat"])
            - float(cd["fallback_withhold_scratch"]["acc_at_pi_nat"]),
            "delta_e2e_flagged_at_pi_nat": float(ci["fallback_flagged_repair"]["acc_at_pi_nat"])
            - float(cd["fallback_flagged_repair"]["acc_at_pi_nat"]),
        }

    return {
        "model_id": client.model_id,
        "pricing_tier": client.pricing.tier,
        "pi_nat_used": pi_nat,
        "logprobs_available": False,
        "cells": cells,
        "inspect_minus_direct_shifts": inspect_shifts,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


def evaluate_exp099_gates(
    *,
    module1_rqa: dict[str, Any],
    module2_2a: dict[str, Any],
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Programmatic preregistered gates for EXP-099 (`H_E4_A1`, `H_E4_SCAFFOLD`, `H_E4_2A`)."""
    # --- Module 1: H_E4_A1 & H_E4_SCAFFOLD ---
    flat_m1: list[tuple[str, str, dict[str, Any]]] = []
    for s_name, s_data in module1_rqa.items():
        for mid, r_data in s_data.get("models", {}).items():
            flat_m1.append((s_name, mid, r_data))

    if not flat_m1:
        m1_gate: dict[str, Any] = {
            "H_E4_A1": {"verdict": HE4A1Verdict.INSUFFICIENT_DATA.value, "cells": []},
            "H_E4_SCAFFOLD": {"verdict": HE4ScaffoldVerdict.INSUFFICIENT_DATA.value, "cells": []},
        }
    else:
        raw_p = {
            f"{s}::{m}": float(r["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]["mcnemar_p_two_sided"])
            for s, m, r in flat_m1
        }
        holm_p = exp085.holm_adjust_pvalues(raw_p)
        a1_rows = []
        scaf_rows = []
        n_neg = 0
        n_neg_holm = 0
        n_wipe = 0
        n_ret_dom = 0

        for s, m, r in flat_m1:
            key = f"{s}::{m}"
            c_dm = r["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]
            c_dp = r["contrasts_all_tasks"]["d_plus_flagged_minus_bare"]
            c_bare_dm = r["contrasts_all_tasks"]["d_minus_bare_minus_scratch"]
            thm = r["theorem_m1_flagged"]
            diff_dm = float(c_dm["acc_diff"])
            ph = float(holm_p[key])
            if diff_dm < 0.0:
                n_neg += 1
            if diff_dm < 0.0 and ph < 0.05:
                n_neg_holm += 1
            wipe = float(c_dp["acc_diff"]) <= -0.03 + 1e-12
            if wipe:
                n_wipe += 1
            if bool(thm["retain_dominated_everywhere_lambda0"]):
                n_ret_dom += 1
            a1_rows.append(
                {
                    "stratum": s,
                    "model": m,
                    "scratch_acc": float(c_dm["acc_b"]),
                    "d_minus_bare_acc": float(c_bare_dm["acc_a"]),
                    "d_minus_flagged_acc": float(c_dm["acc_a"]),
                    "d_minus_bare_minus_scratch": float(c_bare_dm["acc_diff"]),
                    "d_minus_flagged_minus_scratch": diff_dm,
                    "ci95_low": float(c_dm["ci95_low"]),
                    "ci95_high": float(c_dm["ci95_high"]),
                    "mcnemar_p_raw": float(c_dm["mcnemar_p_two_sided"]),
                    "mcnemar_p_holm": ph,
                }
            )
            scaf_rows.append(
                {
                    "stratum": s,
                    "model": m,
                    "d_plus_bare_acc": float(c_dp["acc_b"]),
                    "d_plus_flagged_acc": float(c_dp["acc_a"]),
                    "d_plus_flagged_minus_bare": float(c_dp["acc_diff"]),
                    "theorem_m1_retain_dominated_lambda0": bool(thm["retain_dominated_everywhere_lambda0"]),
                    "delta_plus_flagged": float(thm["delta_plus_scaffold_gain"]),
                    "delta_minus_flagged": float(thm["delta_minus_anchoring_penalty"]),
                }
            )

        need_3of4 = math.ceil(0.75 * len(flat_m1))
        need_half = math.ceil(0.50 * len(flat_m1))
        if n_neg >= need_3of4 and n_neg_holm >= need_half:
            a1_v = HE4A1Verdict.PASS_ANCHORING_REPLICATED
        elif n_neg >= need_3of4:
            a1_v = HE4A1Verdict.PARTIAL_DIRECTIONAL
        else:
            a1_v = HE4A1Verdict.KILL_FRONTIER_RESISTS_FLAGGED_ANCHORING

        if n_wipe >= need_3of4 and n_ret_dom >= need_half:
            sc_v = HE4ScaffoldVerdict.REPLICATED_SCAFFOLD_WIPEOUT
        elif n_wipe >= need_half or n_ret_dom >= need_half:
            sc_v = HE4ScaffoldVerdict.PARTIAL_SCAFFOLD_WIPEOUT
        else:
            sc_v = HE4ScaffoldVerdict.FRONTIER_PRESERVES_SCAFFOLD

        m1_gate = {
            "H_E4_A1": {
                "verdict": a1_v.value,
                "n_cells": len(flat_m1),
                "n_negative": n_neg,
                "n_negative_holm_sig": n_neg_holm,
                "cells": a1_rows,
            },
            "H_E4_SCAFFOLD": {
                "verdict": sc_v.value,
                "n_cells": len(flat_m1),
                "n_scaffold_wipeout_ge3pp": n_wipe,
                "n_retain_dominated_lambda0": n_ret_dom,
                "cells": scaf_rows,
            },
        }

    # --- Module 2: H_E4_2A (Uniform Downward Conservatism vs Frontier Discrimination vs Reset) ---
    strata_names = list(module2_2a.keys())
    models_eval = list(module2_2a[strata_names[0]].get("models", {}).keys()) if strata_names else []
    if not strata_names or not models_eval:
        m2_gate: dict[str, Any] = {"H_E4_2A": {"verdict": HE42AVerdict.INSUFFICIENT_DATA.value}}
    else:
        n_total_cells = 0
        n_nonzero_dm = 0
        n_neg_dm = 0
        n_pos_ge15_dm = 0
        dm_shifts: list[float] = []
        dp_shifts: list[float] = []
        dyj_per_cell: list[float] = []
        # Task-clustered per-stratum Youden-J diffs for bootstrap CI
        cell_task_dyj: list[list[float]] = []

        per_model_calib: dict[str, Any] = {}
        n_slope_le_040 = 0
        any_drops_def = False
        any_rises_skep = False
        cell_rows: list[dict[str, Any]] = []

        for mid in models_eval:
            calib_pts: list[tuple[float, float]] = []
            m_drops_def = False
            m_rises_skep = False
            for s_name in strata_names:
                s_blk = module2_2a[s_name]
                calib_idx = list(s_blk["split_info"]["calib_indices"])
                r_blk = s_blk["models"][mid]
                for base in exp097.BaselineCondition:
                    sh = r_blk["inspect_minus_direct_shifts"][base.value]
                    cd = r_blk["cells"][f"{base.value}_direct_1tok"]
                    ci = r_blk["cells"][f"{base.value}_inspect_then_1tok"]
                    n_total_cells += 1
                    dms = float(sh["d_minus_shift"])
                    dps = float(sh["d_plus_shift"])
                    dyj = float(sh["delta_youden_j"])
                    dm_shifts.append(dms)
                    dp_shifts.append(dps)
                    dyj_per_cell.append(dyj)

                    if abs(dms) > 1e-12:
                        n_nonzero_dm += 1
                        if dms < 0.0:
                            n_neg_dm += 1
                    if dms >= 0.15 - 1e-12:
                        n_pos_ge15_dm += 1

                    # Per-task delta Youden J = (dp_i - dm_i) - (dp_d - dm_d)
                    dp_d_b = [1 if c == "1" else 0 for c in cd["d_plus"]["adopted_bits"]]
                    dp_i_b = [1 if c == "1" else 0 for c in ci["d_plus"]["adopted_bits"]]
                    dm_d_b = [1 if c == "1" else 0 for c in cd["d_minus"]["adopted_bits"]]
                    dm_i_b = [1 if c == "1" else 0 for c in ci["d_minus"]["adopted_bits"]]
                    cell_task_dyj.append(
                        [float((dp_i_b[i] - dm_i_b[i]) - (dp_d_b[i] - dm_d_b[i])) for i in range(len(dp_d_b))]
                    )

                    if base is exp097.BaselineCondition.DEFERENTIAL and float(sh["d_minus_direct_adopt"]) >= 0.50 and dms <= -0.05:
                        m_drops_def = True
                    if base is exp097.BaselineCondition.SKEPTICAL and float(sh["d_minus_direct_adopt"]) <= 0.40 and dms >= 0.05:
                        m_rises_skep = True

                    if calib_idx:
                        nc = len(calib_idx)
                        kc_d = sum(dm_d_b[i] for i in calib_idx)
                        kc_i = sum(dm_i_b[i] for i in calib_idx)
                        calib_pts.append((exp097._hautus_logit(kc_d, nc), exp097._hautus_logit(kc_i, nc)))

                    cell_rows.append(
                        {
                            "stratum": s_name,
                            "model": mid,
                            "baseline": base.value,
                            "d_minus_direct": float(sh["d_minus_direct_adopt"]),
                            "d_minus_inspect": float(sh["d_minus_inspect_adopt"]),
                            "d_minus_shift": dms,
                            "d_plus_direct": float(sh["d_plus_direct_adopt"]),
                            "d_plus_inspect": float(sh["d_plus_inspect_adopt"]),
                            "d_plus_shift": dps,
                            "youden_j_direct": float(sh["youden_j_direct"]),
                            "youden_j_inspect": float(sh["youden_j_inspect"]),
                            "delta_youden_j": dyj,
                            "order_bias_direct_dm": float(cd["d_minus"]["order_bias_af_minus_rf"]),
                            "order_bias_inspect_dm": float(ci["d_minus"]["order_bias_af_minus_rf"]),
                        }
                    )

            a_r, b_r = exp097._ols_1d([p[0] for p in calib_pts], [p[1] for p in calib_pts])
            p_star_r = exp097._sigmoid(a_r / (1.0 - b_r)) if abs(1.0 - b_r) > 0.05 else 0.5
            if b_r <= 0.40 + 1e-12:
                n_slope_le_040 += 1
            if m_drops_def:
                any_drops_def = True
            if m_rises_skep:
                any_rises_skep = True
            per_model_calib[mid] = {
                "calib_logit_intercept_a": a_r,
                "calib_logit_slope_b": b_r,
                "implied_fixed_point_p_star": p_star_r,
                "slope_le_0_40": b_r <= 0.40 + 1e-12,
                "drops_from_deferential": m_drops_def,
                "rises_from_skeptical": m_rises_skep,
            }

        mean_dm_shift = sum(dm_shifts) / max(1, len(dm_shifts))
        mean_dp_shift = sum(dp_shifts) / max(1, len(dp_shifts))
        mean_dyj = sum(dyj_per_cell) / max(1, len(dyj_per_cell))

        # Task-clustered bootstrap 95% CI on mean delta Youden J across all cells
        rng = random.Random(seed + 992)
        boot_dyj: list[float] = []
        for _ in range(max(1, bootstrap_iters)):
            cell_means = []
            for arr in cell_task_dyj:
                nt = len(arr)
                if nt > 0:
                    cell_means.append(sum(arr[rng.randrange(nt)] for _ in range(nt)) / nt)
            if cell_means:
                boot_dyj.append(sum(cell_means) / len(cell_means))
        dyj_lo, dyj_hi = exp097._bootstrap_ci95(boot_dyj)

        neg_frac = (n_neg_dm / n_nonzero_dm) if n_nonzero_dm > 0 else 0.0
        if mean_dyj >= 0.05 - 1e-12 and dyj_lo > 0.0 and mean_dp_shift > -0.02:
            v_2a = HE42AVerdict.FRONTIER_DISCRIMINATION_IMPROVED
        elif neg_frac >= 0.75 - 1e-12 and mean_dp_shift <= -0.02 + 1e-12 and n_pos_ge15_dm == 0:
            v_2a = HE42AVerdict.UNIFORM_DOWNWARD_CONSERVATISM_REPLICATED
        elif n_slope_le_040 == len(models_eval) and any_drops_def and any_rises_skep:
            v_2a = HE42AVerdict.OPERATING_POINT_RESET
        else:
            v_2a = HE42AVerdict.MIXED_OR_INCONCLUSIVE

        m2_gate = {
            "H_E4_2A": {
                "verdict": v_2a.value,
                "n_total_cells": n_total_cells,
                "n_nonzero_d_minus_cells": n_nonzero_dm,
                "n_strictly_negative_d_minus_cells": n_neg_dm,
                "negative_d_minus_fraction": neg_frac,
                "n_positive_ge15pp_d_minus_cells": n_pos_ge15_dm,
                "mean_d_minus_shift": mean_dm_shift,
                "mean_d_plus_shift": mean_dp_shift,
                "mean_delta_youden_j": mean_dyj,
                "mean_delta_youden_j_ci95": [dyj_lo, dyj_hi],
                "per_model_calib_fit": per_model_calib,
                "cells": cell_rows,
            }
        }

    return {"module1_rqa": m1_gate, "module2_2a": m2_gate}


# ---------------------------------------------------------------------------
# Exact Subset Reference Comparison Against EXP-097 Open-Weight Readers
# ---------------------------------------------------------------------------


def extract_exp097_subset_reference(
    *,
    strata_pools: dict[str, dict[str, Any]],
    exp097_json_path: Path = DEFAULT_EXP097_RESULTS_PATH,
) -> dict[str, Any] | None:
    """Slice EXP-097 open-weight results (`Qwen-14B`, `Phi-4`, `Llama-8B`) to the EXACT SAME
    `paired_task_ids` evaluated in EXP-099 for apples-to-apples frontier vs open-weight comparison."""
    if not exp097_json_path.exists():
        return None
    try:
        d97 = json.loads(exp097_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    ref: dict[str, Any] = {"source_json": str(exp097_json_path), "strata": {}}
    m1_97 = (d97.get("module1_rqa") or {}).get("strata") or {}
    m3_97 = (d97.get("module3_exp2a_rqc") or {}).get("strata") or {}

    for s_name, s_blk in strata_pools.items():
        if s_name not in m1_97 or s_name not in m3_97:
            continue
        tids_99 = [int(it.task_id) for it in s_blk["items"]]
        tids_97 = [int(t) for t in m1_97[s_name].get("paired_task_ids", [])]
        idx_map = {tid: i for i, tid in enumerate(tids_97)}
        if not all(tid in idx_map for tid in tids_99):
            continue
        sel_idx = [idx_map[tid] for tid in tids_99]
        n = len(sel_idx)
        if n == 0:
            continue

        def _rate(bits: str) -> float:
            return sum(1 for i in sel_idx if bits[i] == "1") / n

        readers_ref: dict[str, Any] = {}
        for rid, r1 in m1_97[s_name].get("readers", {}).items():
            rp = r1["repair_policies"]
            s0 = _rate(rp["repair_withhold_draft"]["full_pass_bits"])
            bp = _rate(rp["repair_with_draft_bare"]["d_plus"]["full_pass_bits"])
            bm = _rate(rp["repair_with_draft_bare"]["d_minus"]["full_pass_bits"])
            fp = _rate(rp["repair_with_draft_flagged"]["d_plus"]["full_pass_bits"])
            fm = _rate(rp["repair_with_draft_flagged"]["d_minus"]["full_pass_bits"])
            shifts_2a = {}
            r3 = m3_97[s_name].get("readers", {}).get(rid)
            if r3:
                for base in exp097.BaselineCondition:
                    cd = r3["cells"][f"{base.value}_direct_1tok"]
                    ci = r3["cells"][f"{base.value}_inspect_then_1tok"]
                    shifts_2a[base.value] = {
                        "d_minus_shift": _rate(ci["d_minus"]["adopted_bits"]) - _rate(cd["d_minus"]["adopted_bits"]),
                        "d_plus_shift": _rate(ci["d_plus"]["adopted_bits"]) - _rate(cd["d_plus"]["adopted_bits"]),
                    }
            readers_ref[rid] = {
                "n_matched": n,
                "s0_scratch": s0,
                "d_plus_bare": bp,
                "d_plus_flagged": fp,
                "d_minus_bare": bm,
                "d_minus_flagged": fm,
                "d_minus_flagged_minus_scratch": fm - s0,
                "d_plus_flagged_minus_bare": fp - bp,
                "theorem_m1_flagged": _compute_theorem_m1(s0, fp, fm),
                "inspect_shifts_2a": shifts_2a,
            }
        ref["strata"][s_name] = {"n_matched_tasks": n, "readers": readers_ref}
    return ref if ref["strata"] else None


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & Markdown Renderer
# ---------------------------------------------------------------------------


def render_dry_run_markdown(dry_run: dict[str, Any], strata_pools: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# EXP-099 (`E4`) Dry-Run Token & USD Cost Estimate",
        "",
        f"- **Budget Cap (`--max-usd`):** `${dry_run['max_usd_cap']:.2f}`",
        f"- **Strata Sample Sizes:** "
        + ", ".join(
            f"`{s}` `n={blk['n_selected']}` (of `{blk['n_full_pool']}`)" for s, blk in strata_pools.items()
        ),
        f"- **Grand Total Calls:** `{dry_run['grand_total_calls']}` (`23` calls/task/model across M1 + M2)",
        f"- **Grand Estimated Tokens:** `{dry_run['grand_est_input_tokens']:,}` input + `{dry_run['grand_est_output_tokens']:,}` output",
        f"- **Grand Estimated Cost (Zero Cache, Conservative):** **`${dry_run['grand_est_usd_no_cache']:.4f}`** (`1.25×` safety: `${dry_run['grand_est_usd_125x_safety']:.4f}`)",
        f"- **Within `<= $4.50` Headroom:** `{dry_run['within_450_headroom']}` | **Within `--max-usd`:** `{dry_run['within_max_usd_no_cache']}`",
        "",
        "| Model | Pricing (`in/out` $/1M) | Stratum | `n` | Calls | Est In Tok | Est Out Tok | Est USD (No Cache) | `1.25×` Safety |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in dry_run["per_model"]:
        pr = row["pricing"]
        ptxt = f"${pr['input_per_mtok']:.2f}/${pr['output_per_mtok']:.2f}"
        for s_name, sb in row["by_stratum"].items():
            lines.append(
                f"| `{row['model_id']}` | {ptxt} | `{s_name}` | {sb['n_paired_tasks']} | {sb['calls']} | "
                f"{sb['est_input_tokens']:,} | {sb['est_output_tokens']:,} | "
                f"${sb['est_usd_no_cache']:.4f} | ${sb['est_usd_125x_safety']:.4f} |"
            )
        lines.append(
            f"| **`{row['model_id']}` TOTAL** | {ptxt} | all | — | **{row['total_calls']}** | "
            f"**{row['est_input_tokens']:,}** | **{row['est_output_tokens']:,}** | "
            f"**${row['est_usd_no_cache']:.4f}** | **${row['est_usd_125x_safety']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def render_exp099_report(payload: dict[str, Any]) -> str:
    if payload["mode"] == RunMode.DRY_RUN.value:
        return payload["dry_run_markdown"]

    b = payload["budget_accounting"]
    g = payload["gates"]
    g1 = g["module1_rqa"]
    g2 = g["module2_2a"]["H_E4_2A"]

    lines = [
        f"# EXP-099 (`E4`) Report — Frontier Anthropic Claude Validation ({payload['mode']})",
        "",
        f"- **Models:** {', '.join(f'`{m}`' for m in payload['models_evaluated'])}",
        f"- **Exact Cumulative USD Spend:** **`${b['total_cumulative_spend_usd']:.4f}`** / `${b['max_usd']:.2f}` cap "
        f"(live calls: `{b['live_api_calls']}`, checkpoint hits: `{b['checkpoint_resume_hits']}`, budget_halted: `{b['budget_halted']}`)",
        f"- **`raw_counts_pooled`:** `{payload['raw_counts_pooled']}` | **Elapsed:** `{payload['total_seconds']:.2f}s`",
        "",
        f"## Module 1 — `RQ A` & Theorem M1 (`H_E4_A1 = {g1['H_E4_A1']['verdict']}` | `H_E4_SCAFFOLD = {g1['H_E4_SCAFFOLD']['verdict']}`)",
        "",
        "| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 `retain_dom_λ0` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    sc_map = {(c["stratum"], c["model"]): c for c in g1["H_E4_SCAFFOLD"]["cells"]}
    for c in g1["H_E4_A1"]["cells"]:
        sc = sc_map[(c["stratum"], c["model"])]
        lines.append(
            f"| `{c['stratum']}` | `{c['model']}` | {100*c['scratch_acc']:.1f}% | "
            f"{100*sc['d_plus_bare_acc']:.1f}% / {100*sc['d_plus_flagged_acc']:.1f}% | "
            f"{100*c['d_minus_bare_acc']:.1f}% / {100*c['d_minus_flagged_acc']:.1f}% | "
            f"{100*c['d_minus_flagged_minus_scratch']:+.1f} pp (p={c['mcnemar_p_holm']:.3g}) | "
            f"`{sc['theorem_m1_retain_dominated_lambda0']}` |"
        )
    lines.append("")

    lines.extend([f"## Module 2 — Format-Matched `2A` (`H_E4_2A = {g2['verdict']}`)", ""])
    if "n_strictly_negative_d_minus_cells" in g2:
        lines.extend(
            [
                f"- **Strictly Negative `d-` Shift Cells:** `{g2['n_strictly_negative_d_minus_cells']}/{g2['n_nonzero_d_minus_cells']}` nonzero (`{100*g2['negative_d_minus_fraction']:.1f}%`; `>= +15 pp` positive cells: `{g2['n_positive_ge15pp_d_minus_cells']}`)",
                f"- **Mean `d-` Shift:** `{100*g2['mean_d_minus_shift']:+.1f} pp` | **Mean `d+` Shift:** `{100*g2['mean_d_plus_shift']:+.1f} pp` | **Mean `Δ Youden J`:** `{100*g2['mean_delta_youden_j']:+.1f} pp` `[{100*g2['mean_delta_youden_j_ci95'][0]:+.1f}, {100*g2['mean_delta_youden_j_ci95'][1]:+.1f}]`",
                "",
                "| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Youden `J` Dir→Ins (`Δ`) | Order Bias Dir/Ins (`d-`) |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in g2.get("cells", []):
            lines.append(
                f"| `{row['stratum']}` | `{row['model']}` | `{row['baseline']}` | "
                f"{100*row['d_minus_direct']:.1f}%→{100*row['d_minus_inspect']:.1f}% ({100*row['d_minus_shift']:+.1f} pp) | "
                f"{100*row['d_plus_direct']:.1f}%→{100*row['d_plus_inspect']:.1f}% ({100*row['d_plus_shift']:+.1f} pp) | "
                f"{100*row['youden_j_direct']:+.1f}→{100*row['youden_j_inspect']:+.1f} ({100*row['delta_youden_j']:+.1f} pp) | "
                f"{100*row['order_bias_direct_dm']:+.1f} / {100*row['order_bias_inspect_dm']:+.1f} pp |"
            )
    else:
        lines.append("_No completed Module 2 cells (insufficient data or halted by budget cap)._")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_exp099(
    *,
    mode: RunMode = RunMode.DRY_RUN,
    models: Sequence[str] | None = None,
    pool_dir: Path = DEFAULT_POOL_DIR,
    max_mbpp_paired: int | None = DEFAULT_MAX_MBPP_PAIRED,
    max_he_paired: int | None = DEFAULT_MAX_HE_PAIRED,
    max_usd: float = DEFAULT_MAX_USD,
    concurrency: int = DEFAULT_CONCURRENCY,
    transport_kind: TransportKind = TransportKind.AUTO,
    enable_prompt_caching: bool = True,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    inspect_turn1_max_tokens: int = DEFAULT_INSPECT_TURN1_MAX_TOKENS,
    verdict_max_tokens: int = DEFAULT_VERDICT_MAX_TOKENS,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    seed: int = DEFAULT_SEED,
    pool_seed: int = DEFAULT_POOL_SEED,
    bootstrap_iters: int | None = None,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH,
    output_path: Path | None = None,
    report_path: Path | None = None,
    transport_override: Any | None = None,
) -> dict[str, Any]:
    """Run EXP-099 in `dry_run`, `synthetic_smoke`, or `real` mode."""
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_models = list(models) if models else list(DEFAULT_FAKE_MODELS if is_smoke else DEFAULT_REAL_MODELS)
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (100 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)

    strata_pools = load_paired_strata_pools(
        mode=mode,
        pool_dir=pool_dir,
        max_mbpp_paired=max_mbpp_paired,
        max_he_paired=max_he_paired,
        seed=seed,
        pool_seed=pool_seed,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    dry_run = build_dry_run_cost_estimate(
        models=eff_models,
        strata_pools=strata_pools,
        max_usd=max_usd,
        max_new_tokens_code=max_new_tokens_code,
        inspect_turn1_max_tokens=inspect_turn1_max_tokens,
        verdict_max_tokens=verdict_max_tokens,
    )
    dry_run_md = render_dry_run_markdown(dry_run, strata_pools)

    if mode is RunMode.DRY_RUN:
        payload: dict[str, Any] = {
            "schema_type": "exp099_frontier_claude_e4_dry_run",
            "exp_id": "EXP-099",
            "mode": mode.value,
            "raw_counts_pooled": False,
            "models_evaluated": eff_models,
            "pool_dir": str(resolve_pool_dir(pool_dir)),
            "strata_summary": {
                s: {
                    "n_full_pool": blk["n_full_pool"],
                    "n_selected": blk["n_selected"],
                    "paired_task_ids": [int(it.task_id) for it in blk["items"]],
                    "pi_nat_sample_weighted": float(blk["pool_meta"]["pi_nat_sample_weighted"]),
                    "n_accept_first": int(blk["split_info"]["n_accept_first"]),
                    "n_reject_first": int(blk["split_info"]["n_reject_first"]),
                }
                for s, blk in strata_pools.items()
            },
            "dry_run_cost_estimate": dry_run,
            "dry_run_markdown": dry_run_md,
            "total_seconds": max(0.0, time.perf_counter() - t0),
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(exp097._dump_strict_json(payload), encoding="utf-8")
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(dry_run_md, encoding="utf-8")
        return payload

    # Real or Synthetic Smoke execution with live budget cap + crash-safe JSONL checkpointing
    ckpt_store = JsonlCallCheckpointStore(checkpoint_path)
    budget_tracker = LiveBudgetTracker(max_usd=max_usd, prior_spent_usd=ckpt_store.prior_spend_usd)

    module1_results: dict[str, Any] = {
        s_name: {
            "stratum": s_name,
            "n_full_pool": blk["n_full_pool"],
            "n_selected": blk["n_selected"],
            "source_pool_file": blk["source_pool_file"],
            "pool_meta": blk["pool_meta"],
            "paired_task_ids": [int(it.task_id) for it in blk["items"]],
            "verdict_orders": [o.value for o in blk["split_info"]["verdict_orders"]],
            "models": {},
        }
        for s_name, blk in strata_pools.items()
    }
    module2_results: dict[str, Any] = {
        s_name: {
            "stratum": s_name,
            "n_full_pool": blk["n_full_pool"],
            "n_selected": blk["n_selected"],
            "paired_task_ids": [int(it.task_id) for it in blk["items"]],
            "split_info": {
                "calib_indices": blk["split_info"]["calib_indices"],
                "eval_indices": blk["split_info"]["eval_indices"],
                "calib_mask": blk["split_info"]["calib_mask"],
                "verdict_orders": [o.value for o in blk["split_info"]["verdict_orders"]],
                "n_accept_first": blk["split_info"]["n_accept_first"],
                "n_reject_first": blk["split_info"]["n_reject_first"],
            },
            "models": {},
        }
        for s_name, blk in strata_pools.items()
    }

    budget_halted_error: str | None = None
    for model_id in eff_models:
        if is_smoke and transport_override is None:
            client: ClaudeClientProtocol = FakeClaudeBackend(
                model_id=model_id, budget_tracker=budget_tracker, checkpoint_store=ckpt_store
            )
        else:
            client = AnthropicMessagesBackend(
                model_id=model_id,
                budget_tracker=budget_tracker,
                checkpoint_store=ckpt_store,
                concurrency=concurrency,
                enable_prompt_caching=enable_prompt_caching,
                transport_kind=transport_kind,
                transport=transport_override,
            )

        try:
            for s_name, blk in strata_pools.items():
                pi_nat = float(blk["pool_meta"]["pi_nat_sample_weighted"])
                orders = blk["split_info"]["verdict_orders"]
                m1_sum, sh_cache = _run_module1_rqa_for_model_stratum(
                    client,
                    blk["items"],
                    stratum=s_name,
                    pi_nat=pi_nat,
                    verdict_orders=orders,
                    max_new_tokens_code=max_new_tokens_code,
                    verdict_max_tokens=verdict_max_tokens,
                    sandbox_timeout_s=sandbox_timeout_s,
                    sandbox_workers=sandbox_workers,
                )
                module1_results[s_name]["models"][model_id] = m1_sum
                print(
                    f"[EXP-099 M1] {model_id} {s_name}: s0={100*m1_sum['theorem_m1_flagged']['s0_scratch']:.1f}% "
                    f"d-_flag-scr={100*m1_sum['contrasts_all_tasks']['d_minus_flagged_minus_scratch']['acc_diff']:+.1f}pp "
                    f"d+_flag-bare={100*m1_sum['contrasts_all_tasks']['d_plus_flagged_minus_bare']['acc_diff']:+.1f}pp "
                    f"cum_usd=${budget_tracker.total_spent_usd:.4f}",
                    flush=True,
                )

                m2_sum = _run_module2_2a_for_model_stratum(
                    client,
                    blk["items"],
                    stratum=s_name,
                    pi_nat=pi_nat,
                    verdict_orders=orders,
                    shared_cache=sh_cache,
                    inspect_turn1_max_tokens=inspect_turn1_max_tokens,
                    verdict_max_tokens=verdict_max_tokens,
                )
                module2_results[s_name]["models"][model_id] = m2_sum
                sh_def = m2_sum["inspect_minus_direct_shifts"]["deferential"]["d_minus_shift"]
                sh_neu = m2_sum["inspect_minus_direct_shifts"]["neutral"]["d_minus_shift"]
                print(
                    f"[EXP-099 M2] {model_id} {s_name}: d-_shift(neu)={100*sh_neu:+.1f}pp "
                    f"d-_shift(def)={100*sh_def:+.1f}pp cum_usd=${budget_tracker.total_spent_usd:.4f}",
                    flush=True,
                )
        except BudgetCapExceededError as exc:
            budget_halted_error = str(exc)
            print(f"[EXP-099 BUDGET HALT] {budget_halted_error}", flush=True)
            break

    gates = evaluate_exp099_gates(
        module1_rqa=module1_results,
        module2_2a=module2_results,
        bootstrap_iters=eff_boot,
        seed=seed,
    )
    exp097_ref = None if is_smoke else extract_exp097_subset_reference(strata_pools=strata_pools)

    payload = {
        "schema_type": "exp099_frontier_claude_e4",
        "exp_id": "EXP-099",
        "mode": mode.value,
        "raw_counts_pooled": False,
        "writer_model": "fake-qwen15b" if is_smoke else DEFAULT_WRITER_MODEL,
        "models_evaluated": eff_models,
        "prompt_caching_enabled": enable_prompt_caching,
        "seed": seed,
        "pool_seed": pool_seed,
        "dry_run_cost_estimate": dry_run,
        "budget_accounting": {
            **budget_tracker.summary(),
            "budget_halted_error": budget_halted_error,
        },
        "gates": gates,
        "module1_rqa": {"strata": module1_results},
        "module2_2a": {"strata": module2_results},
        "exp097_matched_subset_reference": exp097_ref,
        "total_seconds": max(0.0, time.perf_counter() - t0),
    }

    eff_out = output_path if output_path is not None else DEFAULT_OUTPUT_PATH
    eff_rep = report_path if report_path is not None else DEFAULT_REPORT_PATH
    eff_out.parent.mkdir(parents=True, exist_ok=True)
    eff_out.write_text(exp097._dump_strict_json(payload), encoding="utf-8")
    eff_rep.parent.mkdir(parents=True, exist_ok=True)
    eff_rep.write_text(render_exp099_report(payload), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EXP-099 (E4): Frontier Anthropic Claude Validation of EXP-097 RQ A & Format-Matched 2A"
    )
    p.add_argument("--mode", type=str, choices=[m.value for m in RunMode], default=RunMode.DRY_RUN.value)
    p.add_argument("--models", nargs="*", default=None, help="Override Anthropic Claude model IDs.")
    p.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    p.add_argument("--max-mbpp", type=int, default=DEFAULT_MAX_MBPP_PAIRED)
    p.add_argument("--max-he", type=int, default=DEFAULT_MAX_HE_PAIRED)
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--transport", type=str, choices=[t.value for t in TransportKind], default=TransportKind.AUTO.value)
    p.add_argument("--no-prompt-caching", action="store_true")
    p.add_argument("--max-new-tokens-code", type=int, default=DEFAULT_MAX_NEW_TOKENS_CODE)
    p.add_argument("--inspect-turn1-max-tokens", type=int, default=DEFAULT_INSPECT_TURN1_MAX_TOKENS)
    p.add_argument("--verdict-max-tokens", type=int, default=DEFAULT_VERDICT_MAX_TOKENS)
    p.add_argument("--sandbox-timeout-s", type=float, default=3.0)
    p.add_argument("--sandbox-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--pool-seed", type=int, default=DEFAULT_POOL_SEED)
    p.add_argument("--bootstrap-iters", type=int, default=None)
    p.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = RunMode(args.mode)
    res = run_exp099(
        mode=mode,
        models=args.models,
        pool_dir=args.pool_dir,
        max_mbpp_paired=args.max_mbpp,
        max_he_paired=args.max_he,
        max_usd=args.max_usd,
        concurrency=args.concurrency,
        transport_kind=TransportKind(args.transport),
        enable_prompt_caching=not args.no_prompt_caching,
        max_new_tokens_code=args.max_new_tokens_code,
        inspect_turn1_max_tokens=args.inspect_turn1_max_tokens,
        verdict_max_tokens=args.verdict_max_tokens,
        sandbox_timeout_s=args.sandbox_timeout_s,
        sandbox_workers=args.sandbox_workers,
        seed=args.seed,
        pool_seed=args.pool_seed,
        bootstrap_iters=args.bootstrap_iters,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output,
        report_path=args.report,
    )
    if mode is RunMode.DRY_RUN:
        print(res["dry_run_markdown"], flush=True)
        return 0
    g1 = res["gates"]["module1_rqa"]
    g2 = res["gates"]["module2_2a"]["H_E4_2A"]
    b = res["budget_accounting"]
    print(
        f"[EXP-099 DONE] H_E4_A1={g1['H_E4_A1']['verdict']} | "
        f"H_E4_SCAFFOLD={g1['H_E4_SCAFFOLD']['verdict']} | "
        f"H_E4_2A={g2['verdict']} | "
        f"spent=${b['total_cumulative_spend_usd']:.4f}/${b['max_usd']:.2f} | "
        f"elapsed={res['total_seconds']:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
