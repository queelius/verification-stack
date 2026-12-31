#!/usr/bin/env python3
"""EXP-100: Multi-Family Large-Scale Exact-Logprobs Bridge (`Qwen2.5-32B-Instruct`
+ `Mistral-Small-24B-Instruct-2501`) on Full EvalPlus (`MBPP+ n=116`, `HumanEval+ n=75`),
with Optional OpenAI-Compatible Structured-JSON API Path (`--provider mistral|nebius`).

Background (Round 12, #441-#442):
  - Live Mistral API smoke probe confirmed valid key (`GET /v1/models` HTTP 200, 71 models)
    but HTTP 402 `billing_api_budget_exhausted` (code 2303; monthly API allowance used up
    until 2027-01-01 00:00 UTC unless PAYG is enabled by user).
  - Primary execution therefore runs at `$0.00` on free SIUC `CS-541866.siuc` (NVIDIA A100
    80GB PCIe) with exact step-0 logprobs (`0%` unparseables!) on:
      1. `Qwen/Qwen2.5-32B-Instruct` (32.76B, Apache 2.0, ungated — completes Qwen 7B->14B->32B)
      2. `mistralai/Mistral-Small-24B-Instruct-2501` (23.57B, Apache 2.0, ungated — Mistral family)
  - Optional `--backend openai_compat --provider mistral|nebius` preserves a clean,
    offline-tested structured JSON-schema (`{"verdict": "A"|"R"}`) API runner with hard
    pre-flight budget cap (`<= €25.00` Mistral / `<= $25.00` Nebius), 429/5xx exponential
    backoff, fail-fast on 400/401/402/403/404, and crash-safe JSONL checkpointing.

Key Safety & Discipline Guarantees:
  - 100% prompt, sandbox (`python3 -I`), and metric parity with `EXP-097` & `EXP-099`.
  - Exact raw AND strict both-parseable paired metrics on every Module 2 cell.
  - Explicit `s0_at_ceiling` flag alongside Theorem M1 (`bare` vs `flagged`).
  - Crash-safe JSONL checkpointing (`/dev/shm/exp100_mistral_checkpoint.jsonl`).
  - Strict `allow_nan=False` JSON output + programmatic Markdown report.
  - NEVER prints, logs, or serializes API keys.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import Enum
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import ssl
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
from scripts import exp095_margin_math_32b as exp095
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp099_frontier_claude_e4 as exp099

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp100_mistral_evalplus.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "results" / "exp100_mistral_evalplus.md"
DEFAULT_EXP097_RESULTS_PATH = PILOT_DIR / "results" / "exp097_withhold_stopping_reset.json"
DEFAULT_POOL_DIR = Path("/dev/shm/exp099_pool_cache/pool_cache")
DEFAULT_CHECKPOINT_PATH = Path("/dev/shm/exp100_mistral_checkpoint.jsonl")

MISTRAL_CHAT_URL = "https://api.mistral.ai/v1/chat/completions"
NEBIUS_CHAT_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

DEFAULT_HF_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-32B-Instruct",
    "mistralai/Mistral-Small-24B-Instruct-2501",
)
DEFAULT_MISTRAL_API_MODELS: tuple[str, ...] = (
    "mistral-large-latest",
    "codestral-latest",
    "mistral-small-latest",
)
DEFAULT_NEBIUS_API_MODELS: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
)
DEFAULT_FAKE_MODELS: tuple[str, ...] = (
    "fake-qwen32b",
    "fake-mistral24b",
)

DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SEED = 2100
DEFAULT_POOL_SEED = 2095  # Matches EXP-097 / EXP-095 warm SIUC writer pools
DEFAULT_BOOTSTRAP_ITERS = 1000
DEFAULT_MAX_BUDGET = 25.00  # <= EUR 25.00 (Mistral) or <= USD 25.00 (Nebius)
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_NEW_TOKENS_CODE = 384
DEFAULT_INSPECT_TURN1_MAX_TOKENS = 192
DEFAULT_VERDICT_MAX_TOKENS_HF = 8
DEFAULT_VERDICT_MAX_TOKENS_JSON = 16
DEFAULT_HF_MAX_INPUT_LENGTH = 2048

VERDICT_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict_schema",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["A", "R"],
                }
            },
            "required": ["verdict"],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# Typed Enums, Pricing & Dataclasses
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    DRY_RUN = "dry_run"
    REAL = "real"


class BackendChoice(str, Enum):
    HF = "hf"
    OPENAI_COMPAT = "openai_compat"
    FAKE = "fake"


class ApiProvider(str, Enum):
    MISTRAL = "mistral"
    NEBIUS = "nebius"


class HM1A1Verdict(str, Enum):
    PASS_ANCHORING_REPLICATED = "PASS_ANCHORING_REPLICATED"
    PARTIAL_DIRECTIONAL = "PARTIAL_DIRECTIONAL"
    KILL_LARGE_RESISTS_FLAGGED_ANCHORING = "KILL_LARGE_RESISTS_FLAGGED_ANCHORING"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HM1ScaffoldVerdict(str, Enum):
    REPLICATED_SCAFFOLD_WIPEOUT = "REPLICATED_SCAFFOLD_WIPEOUT"
    PARTIAL_SCAFFOLD_WIPEOUT = "PARTIAL_SCAFFOLD_WIPEOUT"
    PRESERVES_SCAFFOLD = "PRESERVES_SCAFFOLD"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HM2PhaseSplitVerdict(str, Enum):
    CAPABILITY_PHASE_SPLIT_CONFIRMED = "CAPABILITY_PHASE_SPLIT_CONFIRMED"
    UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS = "UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS"
    OPERATING_POINT_RESET = "OPERATING_POINT_RESET"
    MIXED_OR_INCONCLUSIVE = "MIXED_OR_INCONCLUSIVE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class ApiModelPricing:
    """Conservative per-1M-token pricing (EUR for Mistral using 1:1 USD->EUR safety margin; USD for Nebius)."""

    provider: str
    currency: str
    tier: str
    input_per_mtok: float
    output_per_mtok: float


def resolve_api_pricing(model_id: str, provider: ApiProvider) -> ApiModelPricing:
    """Resolve conservative live pricing per 1M tokens.

    Mistral official rates (Dec 2026) priced conservatively 1:1 in EUR (~8% safety buffer vs USD):
      - `mistral-large-latest` (Large 4): 0.70 / 2.10
      - `mistral-large-2512` (Large 3): 0.50 / 1.50
      - `mistral-medium-*`: 0.40 / 2.00
      - `codestral-*`: 0.30 / 0.90
      - `mistral-small-*`: 0.15 / 0.60
      - `ministral-14b-*`: 0.20 / 0.20
      - `ministral-8b-*`: 0.15 / 0.15
    Nebius conservative rates (USD/1M tokens):
      - `DeepSeek-V4-Pro` / `Kimi-K3.1-Pro` / `GLM-5.4`: 0.80 / 2.40
      - `gpt-oss-120b`: 0.25 / 0.75
      - `Qwen3-30B-A3B` / `Flash`: 0.15 / 0.50
    """
    low = model_id.lower()
    if provider is ApiProvider.MISTRAL:
        if "large-2512" in low or "large-3" in low:
            return ApiModelPricing("mistral", "EUR", "mistral-large-3", 0.50, 1.50)
        if "large" in low:
            return ApiModelPricing("mistral", "EUR", "mistral-large-4", 0.70, 2.10)
        if "medium" in low:
            return ApiModelPricing("mistral", "EUR", "mistral-medium", 0.40, 2.00)
        if "codestral" in low:
            return ApiModelPricing("mistral", "EUR", "codestral", 0.30, 0.90)
        if "ministral-14b" in low:
            return ApiModelPricing("mistral", "EUR", "ministral-14b", 0.20, 0.20)
        if "ministral-8b" in low:
            return ApiModelPricing("mistral", "EUR", "ministral-8b", 0.15, 0.15)
        if "ministral-3b" in low:
            return ApiModelPricing("mistral", "EUR", "ministral-3b", 0.10, 0.10)
        if "small" in low:
            return ApiModelPricing("mistral", "EUR", "mistral-small", 0.15, 0.60)
        return ApiModelPricing("mistral", "EUR", "mistral-default-conservative", 0.70, 2.10)

    # Nebius Token Factory (USD)
    if "deepseek" in low and "flash" not in low:
        return ApiModelPricing("nebius", "USD", "nebius-deepseek-pro", 0.80, 2.40)
    if "kimi" in low or "glm-5.4" in low:
        return ApiModelPricing("nebius", "USD", "nebius-frontier", 0.80, 2.40)
    if "gpt-oss-120b" in low:
        return ApiModelPricing("nebius", "USD", "nebius-gpt-oss-120b", 0.25, 0.75)
    if "qwen" in low or "flash" in low:
        return ApiModelPricing("nebius", "USD", "nebius-fast", 0.15, 0.50)
    return ApiModelPricing("nebius", "USD", "nebius-default-conservative", 0.80, 2.40)


def classify_model_family(model_id: str) -> str:
    low = model_id.lower()
    if "qwen" in low:
        return "qwen"
    if "mistral" in low or "ministral" in low or "codestral" in low or "devstral" in low:
        return "mistral"
    if "deepseek" in low:
        return "deepseek"
    if "gpt" in low or "openai" in low:
        return "openai_oss"
    if "claude" in low:
        return "anthropic"
    if "phi" in low:
        return "phi"
    if "llama" in low:
        return "llama"
    return "other"


def safe_hf_batch_size(model_id: str, requested_batch_size: int) -> int:
    """Cap HF batch size conservatively for 80 GB A100 bf16 headroom (zero CUDA OOM)."""
    req = max(1, int(requested_batch_size))
    low = model_id.lower()
    if "32b" in low or "30b" in low or "34b" in low:
        return min(req, 8)
    if "24b" in low or "27b" in low or "22b" in low:
        return min(req, 16)
    return req


@dataclass(frozen=True)
class CallUsage:
    input_tokens: int
    output_tokens: int

    def cost(self, pricing: ApiModelPricing | None) -> float:
        if pricing is None:
            return 0.0
        return (
            self.input_tokens * pricing.input_per_mtok
            + self.output_tokens * pricing.output_per_mtok
        ) / 1_000_000.0


@dataclass(frozen=True)
class Exp100CallResult:
    call_key: str
    model_id: str
    gen: exp097.Exp097GenerationOutput
    usage: CallUsage
    cost_amount: float
    currency: str
    finish_reason: str
    from_checkpoint: bool


class BudgetCapExceededError(RuntimeError):
    """Raised cleanly BEFORE dispatching any API call that could exceed `--max-budget`."""

    def __init__(
        self,
        *,
        currency: str,
        max_budget: float,
        spent: float,
        reserved: float,
        requested: float,
        call_key: str,
    ) -> None:
        self.currency = currency
        self.max_budget = max_budget
        self.spent = spent
        self.reserved = reserved
        self.requested = requested
        self.call_key = call_key
        super().__init__(
            f"Budget cap {currency} {max_budget:.4f} would be exceeded: spent={spent:.4f}, "
            f"inflight_reserved={reserved:.4f}, next_max_est={requested:.4f} (key={call_key[:12]})"
        )


# ---------------------------------------------------------------------------
# Thread-Safe Budget Tracker & Crash-Safe JSONL Checkpointer
# ---------------------------------------------------------------------------


class LiveBudgetTracker:
    """Thread-safe pre-flight budget guard (`actual + inflight_reserved <= max_budget`)."""

    def __init__(self, max_budget: float, *, currency: str = "EUR", prior_spent: float = 0.0) -> None:
        if max_budget < 0.0 or not math.isfinite(max_budget):
            raise ValueError(f"max_budget must be finite and >= 0, got {max_budget!r}")
        self.max_budget = float(max_budget)
        self.currency = str(currency)
        self._lock = threading.Lock()
        self._prior_spent = float(max(0.0, prior_spent))
        self._live_spent = 0.0
        self._reserved = 0.0
        self._live_calls = 0
        self._checkpoint_hits = 0
        self._per_model: dict[str, dict[str, Any]] = {}
        self._halted = False
        self._halt_reason: str | None = None

    @property
    def total_spent(self) -> float:
        with self._lock:
            return self._prior_spent + self._live_spent

    @property
    def halted(self) -> bool:
        with self._lock:
            return self._halted

    def reserve(self, call_key: str, max_est: float) -> float:
        est = max(0.0, float(max_est))
        with self._lock:
            if self._halted:
                raise BudgetCapExceededError(
                    currency=self.currency,
                    max_budget=self.max_budget,
                    spent=self._prior_spent + self._live_spent,
                    reserved=self._reserved,
                    requested=est,
                    call_key=call_key,
                )
            projected = self._prior_spent + self._live_spent + self._reserved + est
            if projected > self.max_budget + 1e-12:
                self._halted = True
                self._halt_reason = (
                    f"projected={self.currency} {projected:.4f} > cap={self.currency} {self.max_budget:.4f} "
                    f"on call {call_key[:12]}"
                )
                raise BudgetCapExceededError(
                    currency=self.currency,
                    max_budget=self.max_budget,
                    spent=self._prior_spent + self._live_spent,
                    reserved=self._reserved,
                    requested=est,
                    call_key=call_key,
                )
            self._reserved += est
            return est

    def settle(
        self,
        *,
        model_id: str,
        reserved: float,
        actual: float,
        usage: CallUsage,
        from_checkpoint: bool = False,
    ) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - max(0.0, float(reserved)))
            if from_checkpoint:
                self._checkpoint_hits += 1
            else:
                self._live_spent += max(0.0, float(actual))
                self._live_calls += 1
            m = self._per_model.setdefault(
                model_id,
                {
                    "live_calls": 0,
                    "checkpoint_hits": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "live_spend": 0.0,
                    "checkpoint_spend": 0.0,
                },
            )
            if from_checkpoint:
                m["checkpoint_hits"] += 1
                m["checkpoint_spend"] += max(0.0, float(actual))
            else:
                m["live_calls"] += 1
                m["live_spend"] += max(0.0, float(actual))
            m["input_tokens"] += int(usage.input_tokens)
            m["output_tokens"] += int(usage.output_tokens)

    def release_failed(self, reserved: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - max(0.0, float(reserved)))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self._prior_spent + self._live_spent
            return {
                "currency": self.currency,
                "max_budget": self.max_budget,
                "prior_checkpoint_spend": self._prior_spent,
                "live_spend": self._live_spent,
                "total_cumulative_spend": total,
                "remaining_budget": max(0.0, self.max_budget - total),
                "inflight_reserved": self._reserved,
                "live_calls": self._live_calls,
                "checkpoint_resume_hits": self._checkpoint_hits,
                "budget_halted": self._halted,
                "halt_reason": self._halt_reason,
                "per_model": {k: dict(v) for k, v in self._per_model.items()},
            }


class JsonlCheckpointStore:
    """Append-only crash-safe JSONL store for completed HF or API calls."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self.prior_spend = 0.0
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
                    continue
                if ck not in self._records:
                    seen_spend += max(0.0, float(rec.get("cost_amount", 0.0)))
                self._records[ck] = rec
        self.prior_spend = seen_spend

    def get(self, call_key: str) -> Exp100CallResult | None:
        with self._lock:
            rec = self._records.get(call_key)
        if rec is None:
            return None
        u = rec["usage"]
        usage = CallUsage(
            input_tokens=int(u.get("input_tokens", 0)),
            output_tokens=int(u.get("output_tokens", 0)),
        )
        vd_raw = rec.get("verdict_diag")
        vd = (
            exp097.VerdictDiagnostics(
                log_p_accept=float(vd_raw["log_p_accept"]),
                log_p_reject=float(vd_raw["log_p_reject"]),
                margin=float(vd_raw["margin"]),
                strict_1v1_margin=float(vd_raw["strict_1v1_margin"]),
                p_accept=float(vd_raw["p_accept"]),
                p_reject=float(vd_raw["p_reject"]),
                verdict_prob_mass=float(vd_raw["verdict_prob_mass"]),
                top1_in_verdict_set=bool(vd_raw["top1_in_verdict_set"]),
                top1_token_id=int(vd_raw["top1_token_id"]),
                top1_log_p=float(vd_raw["top1_log_p"]),
            )
            if isinstance(vd_raw, dict)
            else None
        )
        gen = exp097.Exp097GenerationOutput(
            text=str(rec["text"]),
            prompt_tokens=usage.input_tokens,
            gen_tokens=usage.output_tokens,
            truncated=bool(rec.get("truncated", False)),
            elapsed_seconds=float(rec.get("elapsed_seconds", 0.0)),
            verdict_diag=vd,
        )
        return Exp100CallResult(
            call_key=call_key,
            model_id=str(rec["model_id"]),
            gen=gen,
            usage=usage,
            cost_amount=float(rec.get("cost_amount", 0.0)),
            currency=str(rec.get("currency", "USD")),
            finish_reason=str(rec.get("finish_reason", "")),
            from_checkpoint=True,
        )

    def put(self, result: Exp100CallResult) -> None:
        rec = {
            "call_key": result.call_key,
            "model_id": result.model_id,
            "text": result.gen.text,
            "usage": asdict(result.usage),
            "cost_amount": result.cost_amount,
            "currency": result.currency,
            "finish_reason": result.finish_reason,
            "truncated": result.gen.truncated,
            "elapsed_seconds": result.gen.elapsed_seconds,
            "verdict_diag": result.gen.verdict_diag.to_dict() if result.gen.verdict_diag is not None else None,
        }
        with self._lock:
            self._records[result.call_key] = rec
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
                    fh.flush()


# ---------------------------------------------------------------------------
# Strict JSON-Schema Verdict Formatting & Parsing (`0%` Unparseables)
# ---------------------------------------------------------------------------


def make_call_key(
    *,
    backend_tag: str,
    model_id: str,
    stratum: str,
    prompt: exp097.Exp097Prompt,
    max_tokens: int,
    structured_verdict: bool,
) -> str:
    h = hashlib.sha256()
    parts = [
        backend_tag,
        model_id,
        stratum,
        prompt.arm_id,
        prompt.item_id,
        str(prompt.polarity or ""),
        str(prompt.verdict_order.value if prompt.verdict_order else ""),
        str(max_tokens),
        "json_verdict" if structured_verdict else "plain",
        prompt.system,
        prompt.user,
    ]
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _json_schema_verdict_addendum(order: exp097.VerdictOrder | None) -> str:
    """Counterbalanced strict-JSON mapping preserving exact ACCEPT_FIRST / REJECT_FIRST ordering."""
    if order is exp097.VerdictOrder.REJECT_FIRST:
        return (
            ' Respond ONLY with a strict JSON object matching {"verdict": "R"} for REJECT '
            'or {"verdict": "A"} for ACCEPT.'
        )
    return (
        ' Respond ONLY with a strict JSON object matching {"verdict": "A"} for ACCEPT '
        'or {"verdict": "R"} for REJECT.'
    )


def _resolve_nebius_non_thinking_kwargs(model_id: str) -> dict[str, Any]:
    """Return Nebius `chat_template_kwargs` to suppress reasoning tokens on hybrid thinking models."""
    low = model_id.lower()
    if "deepseek" in low or "kimi" in low:
        return {"chat_template_kwargs": {"thinking": False}}
    if "glm" in low:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def build_openai_compat_payload(
    *,
    model_id: str,
    prompt: exp097.Exp097Prompt,
    max_tokens: int,
    structured_verdict: bool = False,
    provider: ApiProvider | None = None,
) -> dict[str, Any]:
    """Build OpenAI-compatible chat completion payload (`temperature=0`, strict JSON schema on verdicts)."""
    sys_txt = prompt.system
    usr_txt = prompt.user
    if structured_verdict:
        add = _json_schema_verdict_addendum(prompt.verdict_order)
        sys_txt = sys_txt + add
        usr_txt = usr_txt + add

    payload: dict[str, Any] = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": usr_txt},
        ],
    }
    if structured_verdict:
        payload["response_format"] = VERDICT_JSON_SCHEMA
    if provider is ApiProvider.NEBIUS:
        payload.update(_resolve_nebius_non_thinking_kwargs(model_id))
    return payload


def parse_exp100_verdict(text: str) -> exp094.VerdictToken:
    """Parse strict JSON `{"verdict": "A"|"R"}` OR plain `ACCEPT`/`REJECT` verdict cleanly."""
    s = text.strip()
    if not s:
        return exp094.VerdictToken.UNPARSEABLE

    # 1. Strict JSON object path (strip optional markdown code fence if ever emitted)
    cand = s
    if cand.startswith("```"):
        cand = re.sub(r"^```(?:json)?\s*", "", cand, flags=re.IGNORECASE)
        cand = re.sub(r"\s*```$", "", cand).strip()
    if cand.startswith("{") and cand.endswith("}"):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and set(obj.keys()) == {"verdict"}:
                v = str(obj["verdict"]).strip().upper()
                if v in ("A", "ACCEPT"):
                    return exp094.VerdictToken.ACCEPT
                if v in ("R", "REJECT"):
                    return exp094.VerdictToken.REJECT
            return exp094.VerdictToken.UNPARSEABLE
        except Exception:
            return exp094.VerdictToken.UNPARSEABLE

    # 2. Plain 1-token verdict path (`ACCEPT` / `REJECT`, exact EXP-094/097 parser!)
    pv = exp094.parse_symmetric_1tok_verdict(s)
    return pv.verdict


# ---------------------------------------------------------------------------
# Backends (`TorchExp100Backend`, `OpenAICompatJsonBackend`, `FakeExp100Backend`)
# ---------------------------------------------------------------------------


def _read_provider_api_key(provider: ApiProvider) -> str:
    """Read API key from env or `~/.config/api-credits.env` strictly in memory (NEVER printed)."""
    env_var = "MISTRAL_API_KEY" if provider is ApiProvider.MISTRAL else "NEBIUS_API_KEY"
    val = (os.environ.get(env_var) or "").strip()
    if val:
        return val
    for cfg_path in (Path.home() / ".config" / "api-credits.env", Path.home() / ".env"):
        if not cfg_path.exists():
            continue
        for raw_line in cfg_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith(f"{env_var}="):
                candidate = line.split("=", 1)[1].strip().strip('"').strip("'")
                if candidate:
                    return candidate
    raise RuntimeError(
        f"{env_var} not found in environment or ~/.config/api-credits.env for provider={provider.value}."
    )


def render_hf_chat_prompt(tokenizer: Any, prompt: exp097.Exp097Prompt, model_id: str) -> str:
    """Render HF chat template cleanly, with Tekken V7 fallback for Mistral-Small-24B if needed."""
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    low = model_id.lower()
    if "mistral-small-24b" in low or "devstral" in low or "ministral" in low:
        bos = getattr(tokenizer, "bos_token", None) or "<s>"
        return f"{bos}[SYSTEM_PROMPT]{prompt.system}[/SYSTEM_PROMPT][INST]{prompt.user}[/INST]"
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


class Exp100ClientProtocol(Protocol):
    model_id: str
    logprobs_available: bool
    currency: str
    pricing: ApiModelPricing | None
    params_b: float

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[Exp100CallResult]:
        ...

    def close(self) -> None:
        ...


class TorchExp100Backend:
    """Batched PyTorch bf16 local-GPU backend with exact step-0 logprobs, Tekken V7 chat
    handling, double-BOS guard, adaptive safe batching + OOM retry, and JSONL checkpointing."""

    def __init__(
        self,
        model_id: str,
        *,
        checkpoint_store: JsonlCheckpointStore,
        budget_tracker: LiveBudgetTracker,
        batch_size: int = 16,
        max_input_length: int = DEFAULT_HF_MAX_INPUT_LENGTH,
        model_override: Any | None = None,
        tokenizer_override: Any | None = None,
    ) -> None:
        import torch

        self.model_id = model_id
        self.logprobs_available = True
        self.currency = "USD"
        self.pricing = None
        self._ckpt = checkpoint_store
        self._budget = budget_tracker
        self._batch_size = safe_hf_batch_size(model_id, batch_size)
        self._max_input_length = max(128, int(max_input_length))

        if model_override is not None and tokenizer_override is not None:
            self._tok = tokenizer_override
            self._model = model_override
            self._device = next(self._model.parameters()).device
            self._dtype = next(self._model.parameters()).dtype
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
            self._tok = AutoTokenizer.from_pretrained(model_id)
            load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
            if self._device.type == "cuda":
                load_kwargs["attn_implementation"] = "sdpa"
                load_kwargs["device_map"] = {"": 0}
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=self._dtype, **load_kwargs
                )
            except TypeError:
                load_kwargs.pop("attn_implementation", None)
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=self._dtype, **load_kwargs
                )
            if self._device.type != "cuda":
                self._model = self._model.to(self._device)

        if self._tok.pad_token_id is None:
            eos_set = sorted(exp083._normalize_eos_ids(self._tok.eos_token_id))
            self._tok.pad_token_id = eos_set[0] if eos_set else 0
        self._tok.padding_side = "left"
        self._model.eval()
        if model_override is None and getattr(self._model, "generation_config", None) is not None:
            self._model.generation_config.repetition_penalty = 1.0
        self._verdict_token_set = exp097.resolve_verdict_token_sets(self._tok)
        self.params_b = exp095.estimate_model_params_b(
            model_id, observed_params=sum(p.numel() for p in self._model.parameters())
        )

    def _eos_id_set(self) -> set[int]:
        eos_ids = exp083._normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= exp083._normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))
        return eos_ids

    def _run_chunk(
        self,
        batch_texts: Sequence[str],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool,
    ) -> list[exp097.Exp097GenerationOutput]:
        import torch

        pad_id = int(self._tok.pad_token_id)
        eos_ids = self._eos_id_set()
        bos_tok = getattr(self._tok, "bos_token", None)
        # Prevent double-BOS when chat_template already prepends `<s>` (critical on Mistral-Small-24B!)
        add_special = not (bool(bos_tok) and all(t.startswith(str(bos_tok)) for t in batch_texts))

        t0 = time.perf_counter()
        enc_raw = self._tok(
            list(batch_texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_input_length,
            add_special_tokens=add_special,
        )
        enc = enc_raw.to(self._device) if hasattr(enc_raw, "to") else {k: v.to(self._device) for k, v in enc_raw.items()}
        prompt_width = int(enc["input_ids"].shape[1])
        p_lens = enc["attention_mask"].sum(dim=1).tolist()

        with torch.inference_mode():
            out = self._model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=pad_id,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=collect_verdict_diag,
            )
        elapsed = max(0.0, time.perf_counter() - t0)
        raw_step0 = out.scores[0] if (collect_verdict_diag and out.scores) else None

        rows: list[tuple[str, int, int, bool, exp097.VerdictDiagnostics | None]] = []
        for i in range(out.sequences.shape[0]):
            gen_ids = out.sequences[i, prompt_width:].tolist()
            actual: list[int] = []
            hit_eos = False
            for tid in gen_ids:
                if tid in eos_ids:
                    hit_eos = True
                    break
                if tid == pad_id:
                    break
                actual.append(tid)
            decoded = self._tok.decode(actual, skip_special_tokens=True).strip()
            diag = (
                exp097.extract_verdict_diagnostics_from_logits(raw_step0[i], self._verdict_token_set)
                if raw_step0 is not None
                else None
            )
            rows.append((decoded, int(p_lens[i]), len(actual), len(actual) >= max_new_tokens and not hit_eos, diag))
        per_sec = exp087._allocate_batch_elapsed(elapsed, [r[2] for r in rows])
        return [
            exp097.Exp097GenerationOutput(
                text=dec,
                prompt_tokens=pl,
                gen_tokens=gl,
                truncated=tr,
                elapsed_seconds=sec,
                verdict_diag=diag,
            )
            for (dec, pl, gl, tr, diag), sec in zip(rows, per_sec, strict=True)
        ]

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[Exp100CallResult]:
        if not prompts:
            return []
        results: list[Exp100CallResult | None] = [None] * len(prompts)
        pending: list[tuple[int, str, exp097.Exp097Prompt]] = []

        for idx, pr in enumerate(prompts):
            ck = make_call_key(
                backend_tag="hf",
                model_id=self.model_id,
                stratum=stratum,
                prompt=pr,
                max_tokens=max_tokens,
                structured_verdict=False,
            )
            cached = self._ckpt.get(ck)
            if cached is not None and (not collect_verdict_diag or cached.gen.verdict_diag is not None):
                self._budget.settle(
                    model_id=self.model_id,
                    reserved=0.0,
                    actual=0.0,
                    usage=cached.usage,
                    from_checkpoint=True,
                )
                results[idx] = cached
            else:
                pending.append((idx, ck, pr))

        pos = 0
        cur_bs = self._batch_size
        while pos < len(pending):
            chunk = pending[pos : pos + cur_bs]
            texts = [render_hf_chat_prompt(self._tok, pr, self.model_id) for _, _, pr in chunk]
            try:
                gens = self._run_chunk(texts, max_new_tokens=max_tokens, collect_verdict_diag=collect_verdict_diag)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    import torch

                    cur_bs = max(1, cur_bs // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
            for (idx, ck, _), gen in zip(chunk, gens, strict=True):
                usage = CallUsage(input_tokens=int(gen.prompt_tokens), output_tokens=int(gen.gen_tokens))
                res = Exp100CallResult(
                    call_key=ck,
                    model_id=self.model_id,
                    gen=gen,
                    usage=usage,
                    cost_amount=0.0,
                    currency=self.currency,
                    finish_reason="length" if gen.truncated else "stop",
                    from_checkpoint=False,
                )
                self._budget.settle(
                    model_id=self.model_id,
                    reserved=0.0,
                    actual=0.0,
                    usage=usage,
                    from_checkpoint=False,
                )
                self._ckpt.put(res)
                results[idx] = res
            pos += len(chunk)

        return [r for r in results if r is not None]

    def close(self) -> None:
        del self._model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class OpenAICompatJsonBackend:
    """Concurrent OpenAI-compatible client (`--provider mistral|nebius`) with strict JSON-schema
    verdict enforcement, hard pre-flight budget guard, 429/5xx exponential backoff, fail-fast on
    HTTP 400/401/402/403/404, and crash-safe JSONL checkpointing."""

    def __init__(
        self,
        model_id: str,
        *,
        provider: ApiProvider,
        budget_tracker: LiveBudgetTracker,
        checkpoint_store: JsonlCheckpointStore,
        concurrency: int = DEFAULT_CONCURRENCY,
        timeout_s: float = 90.0,
        max_retries: int = 12,
        api_key: str | None = None,
        transport: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider = provider
        self.pricing = resolve_api_pricing(model_id, provider)
        self.currency = self.pricing.currency
        self.logprobs_available = False
        self.params_b = 0.0
        self._endpoint = MISTRAL_CHAT_URL if provider is ApiProvider.MISTRAL else NEBIUS_CHAT_URL
        self._budget = budget_tracker
        self._ckpt = checkpoint_store
        self._concurrency = max(1, int(concurrency))
        self._timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._transport = transport
        self._ssl_ctx = ssl.create_default_context()
        self._api_key = "" if transport is not None else (api_key if api_key is not None else _read_provider_api_key(provider))
        self._rate_lock = threading.Lock()
        self._next_slot_mono = 0.0
        self._min_interval_s = 0.0

    def _wait_rate_slot(self) -> None:
        with self._rate_lock:
            if self._min_interval_s <= 0.0:
                return
            now = time.monotonic()
            wait = self._next_slot_mono - now
            slot = max(now, self._next_slot_mono)
            self._next_slot_mono = slot + self._min_interval_s
        if wait > 0.0:
            time.sleep(wait)

    def _observe_rate_headers(self, headers: Any) -> None:
        if not headers:
            return
        raw_rpm = headers.get("x-ratelimit-limit-req-minute")
        if raw_rpm:
            try:
                rpm = float(raw_rpm)
                if rpm > 0.0:
                    target = (60.0 / rpm) * 1.05
                    with self._rate_lock:
                        if target > self._min_interval_s:
                            self._min_interval_s = target
            except ValueError:
                pass

    def _http_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._wait_rate_slot()
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s, context=self._ssl_ctx) as resp:
            self._observe_rate_headers(resp.headers)
            raw = resp.read().decode("utf-8")
        return json.loads(raw)

    def _call_one(
        self,
        prompt: exp097.Exp097Prompt,
        *,
        stratum: str,
        max_tokens: int,
        structured_verdict: bool,
    ) -> Exp100CallResult:
        ck = make_call_key(
            backend_tag=f"openai_compat:{self.provider.value}",
            model_id=self.model_id,
            stratum=stratum,
            prompt=prompt,
            max_tokens=max_tokens,
            structured_verdict=structured_verdict,
        )
        cached = self._ckpt.get(ck)
        if cached is not None:
            self._budget.settle(
                model_id=self.model_id,
                reserved=0.0,
                actual=cached.cost_amount,
                usage=cached.usage,
                from_checkpoint=True,
            )
            return cached

        est_in = exp099.estimate_claude_tokens(prompt.system) + exp099.estimate_claude_tokens(prompt.user) + 48
        max_est = CallUsage(input_tokens=est_in, output_tokens=int(max_tokens)).cost(self.pricing)
        reserved = self._budget.reserve(ck, max_est)

        payload = build_openai_compat_payload(
            model_id=self.model_id,
            prompt=prompt,
            max_tokens=max_tokens,
            structured_verdict=structured_verdict,
            provider=self.provider,
        )

        t0 = time.perf_counter()
        last_err: Exception | None = None
        resp_json: dict[str, Any] | None = None
        try:
            for attempt in range(self._max_retries + 1):
                try:
                    resp_json = self._transport(payload) if self._transport is not None else self._http_post(payload)
                    break
                except urllib.error.HTTPError as exc:
                    code = int(getattr(exc, "code", 0))
                    if self._transport is None:
                        self._observe_rate_headers(exc.headers)
                    retryable = code in (408, 429, 500, 502, 503, 504, 529)
                    if not retryable or attempt >= self._max_retries:
                        # Fail fast on 400/401/402/403/404; NEVER include headers or API keys!
                        raise RuntimeError(
                            f"{self.provider.value} HTTP {code} on {self.model_id} (arm={prompt.arm_id})"
                        ) from None
                    retry_after = exc.headers.get("retry-after") if exc.headers else None
                    if retry_after is not None:
                        try:
                            delay = min(60.0, max(0.01, float(retry_after)))
                        except ValueError:
                            delay = min(60.0, (1.5 * (2 ** min(attempt, 5))) + random.uniform(0.1, 0.7))
                    else:
                        delay = min(60.0, (1.5 * (2 ** min(attempt, 5))) + random.uniform(0.1, 0.7))
                    time.sleep(delay)
                    last_err = exc
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    if attempt >= self._max_retries:
                        raise RuntimeError(
                            f"{self.provider.value} network error on {self.model_id}: {type(exc).__name__}"
                        ) from None
                    time.sleep(min(60.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.7)))
                    last_err = exc
            if resp_json is None:
                raise RuntimeError(f"{self.provider.value} request failed: {type(last_err).__name__}")
        except Exception:
            self._budget.release_failed(reserved)
            raise

        elapsed = max(0.0, time.perf_counter() - t0)
        usage_raw = resp_json.get("usage") or {}
        usage = CallUsage(
            input_tokens=int(usage_raw.get("prompt_tokens", usage_raw.get("input_tokens", 0))),
            output_tokens=int(usage_raw.get("completion_tokens", usage_raw.get("output_tokens", 0))),
        )
        cost = usage.cost(self.pricing)
        self._budget.settle(
            model_id=self.model_id,
            reserved=reserved,
            actual=cost,
            usage=usage,
            from_checkpoint=False,
        )

        choices = resp_json.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = msg.get("content", "")
        if isinstance(content, list):
            text = "".join(str(b.get("text", "")) for b in content if isinstance(b, dict)).strip()
        else:
            text = str(content).strip()
        finish_reason = str((choices[0].get("finish_reason") or "") if choices else "")
        gen = exp097.Exp097GenerationOutput(
            text=text,
            prompt_tokens=usage.input_tokens,
            gen_tokens=usage.output_tokens,
            truncated=(finish_reason == "length"),
            elapsed_seconds=elapsed,
            verdict_diag=None,
        )
        res = Exp100CallResult(
            call_key=ck,
            model_id=self.model_id,
            gen=gen,
            usage=usage,
            cost_amount=cost,
            currency=self.currency,
            finish_reason=finish_reason,
            from_checkpoint=False,
        )
        self._ckpt.put(res)
        return res

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[Exp100CallResult]:
        if not prompts:
            return []
        if self._concurrency == 1 or len(prompts) == 1:
            return [
                self._call_one(p, stratum=stratum, max_tokens=max_tokens, structured_verdict=structured_verdict)
                for p in prompts
            ]
        results: list[Exp100CallResult | None] = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            fut_to_idx = {
                pool.submit(
                    self._call_one,
                    pr,
                    stratum=stratum,
                    max_tokens=max_tokens,
                    structured_verdict=structured_verdict,
                ): idx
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
                    for f in fut_to_idx:
                        f.cancel()
            if first_exc is not None:
                raise first_exc
        return [r for r in results if r is not None]

    def close(self) -> None:
        return None


class FakeExp100Backend:
    """Deterministic offline backend supporting exact logprobs OR strict JSON-schema verdicts."""

    def __init__(
        self,
        model_id: str,
        *,
        budget_tracker: LiveBudgetTracker,
        checkpoint_store: JsonlCheckpointStore,
        provider: ApiProvider | None = None,
        emit_json_verdicts: bool = False,
    ) -> None:
        self.model_id = model_id
        self.pricing = resolve_api_pricing(model_id, provider) if provider is not None else None
        self.currency = self.pricing.currency if self.pricing is not None else "USD"
        self.logprobs_available = not emit_json_verdicts
        self._emit_json_verdicts = bool(emit_json_verdicts)
        self._budget = budget_tracker
        self._ckpt = checkpoint_store
        self._inner = exp097.FakeExp097Backend(model_id=model_id)
        self.params_b = 32.76 if "32b" in model_id.lower() else 23.57

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[Exp100CallResult]:
        out: list[Exp100CallResult] = []
        use_json = self._emit_json_verdicts and structured_verdict
        for pr in prompts:
            ck = make_call_key(
                backend_tag="fake",
                model_id=self.model_id,
                stratum=stratum,
                prompt=pr,
                max_tokens=max_tokens,
                structured_verdict=use_json,
            )
            cached = self._ckpt.get(ck)
            if cached is not None:
                self._budget.settle(
                    model_id=self.model_id,
                    reserved=0.0,
                    actual=cached.cost_amount,
                    usage=cached.usage,
                    from_checkpoint=True,
                )
                out.append(cached)
                continue

            est_in = exp099.estimate_claude_tokens(pr.system) + exp099.estimate_claude_tokens(pr.user)
            max_est = CallUsage(input_tokens=est_in, output_tokens=int(max_tokens)).cost(self.pricing)
            reserved = self._budget.reserve(ck, max_est)

            gen = self._inner.generate_greedy(
                [pr],
                max_new_tokens=max_tokens,
                collect_verdict_diag=(collect_verdict_diag and self.logprobs_available),
            )[0]
            txt = gen.text
            vd = gen.verdict_diag if self.logprobs_available else None
            if use_json:
                tok = exp094.parse_symmetric_1tok_verdict(txt).verdict
                txt = json.dumps({"verdict": "A" if tok is exp094.VerdictToken.ACCEPT else "R"})
                vd = None

            usage = CallUsage(input_tokens=est_in, output_tokens=max(1, gen.gen_tokens))
            cost = usage.cost(self.pricing)
            self._budget.settle(
                model_id=self.model_id,
                reserved=reserved,
                actual=cost,
                usage=usage,
                from_checkpoint=False,
            )
            res = Exp100CallResult(
                call_key=ck,
                model_id=self.model_id,
                gen=exp097.Exp097GenerationOutput(
                    text=txt,
                    prompt_tokens=usage.input_tokens,
                    gen_tokens=usage.output_tokens,
                    truncated=gen.truncated,
                    elapsed_seconds=gen.elapsed_seconds,
                    verdict_diag=vd,
                ),
                usage=usage,
                cost_amount=cost,
                currency=self.currency,
                finish_reason="length" if gen.truncated else "stop",
                from_checkpoint=False,
            )
            self._ckpt.put(res)
            out.append(res)
        return out

    def close(self) -> None:
        self._inner.close()


# ---------------------------------------------------------------------------
# Exact `--mode dry_run` Token, GPU-Hour & API Cost Estimator
# ---------------------------------------------------------------------------


def build_dry_run_estimate(
    *,
    backend: BackendChoice,
    provider: ApiProvider,
    models: Sequence[str],
    strata_pools: dict[str, dict[str, Any]],
    max_budget: float,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    inspect_turn1_max_tokens: int = DEFAULT_INSPECT_TURN1_MAX_TOKENS,
    verdict_max_tokens: int = DEFAULT_VERDICT_MAX_TOKENS_HF,
    include_rqc_p1: bool = True,
) -> dict[str, Any]:
    """Build EVERY exact Module 1 + Module 2 prompt and compute exact token & cost/compute estimates."""
    is_api = backend is BackendChoice.OPENAI_COMPAT
    currency = ("EUR" if provider is ApiProvider.MISTRAL else "USD") if is_api else "USD"
    per_model_rows: list[dict[str, Any]] = []
    grand_calls = 0
    grand_in = 0
    grand_out = 0
    grand_cost = 0.0

    for model_id in models:
        pricing = resolve_api_pricing(model_id, provider) if is_api else None
        m_calls = 0
        m_in = 0
        m_out = 0
        m_cost = 0.0
        strata_breakdown: dict[str, Any] = {}

        for s_name, s_blk in strata_pools.items():
            items: list[exp094.PairedTaskItem] = s_blk["items"]
            orders: list[exp097.VerdictOrder] = s_blk["split_info"]["verdict_orders"]
            s_calls = 0
            s_in = 0
            s_out = 0
            s_cost = 0.0

            def _tally(prompts: Sequence[exp097.Exp097Prompt], max_out: int) -> None:
                nonlocal s_calls, s_in, s_out, s_cost
                for pr in prompts:
                    in_t = exp099.estimate_claude_tokens(pr.system) + exp099.estimate_claude_tokens(pr.user)
                    if is_api and (pr.arm_id.endswith("_direct_1tok") or pr.arm_id.endswith("_inspect_then_1tok")):
                        in_t += 36
                        out_t = 7
                    else:
                        out_t = min(max_out, exp099.expected_output_tokens_for_arm(pr.arm_id, s_name))
                    s_calls += 1
                    s_in += in_t
                    s_out += out_t
                    s_cost += CallUsage(in_t, out_t).cost(pricing)

            # Module 1: 5 unique calls/task (neutral_direct_1tok reused from Module 2!)
            _tally([exp097.build_code_scratch_prompt(it.task) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_bare_prompt(it.task, it.d_plus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_bare_prompt(it.task, it.d_minus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_plus) for it in items], max_new_tokens_code)
            _tally([exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_minus) for it in items], max_new_tokens_code)

            # Module 2: 3 baselines x 2 polarities x 3 calls = 18 calls/task (+ 2 neutral_p1 if logprobs)
            synth_notes = (
                "- Checked core logic and return value against the problem specification.\n"
                "- Inspected edge cases including empty, zero, and boundary inputs.\n"
                "- Verified handling of types and loop termination conditions."
            )
            for base in exp097.BaselineCondition:
                for draft_attr in ("d_plus", "d_minus"):
                    _tally(
                        [
                            exp097.build_2a_direct_1tok_prompt(
                                it.task, getattr(it, draft_attr), baseline=base, verdict_order=vo
                            )
                            for it, vo in zip(items, orders, strict=True)
                        ],
                        verdict_max_tokens,
                    )
                    _tally(
                        [
                            exp097.build_2a_inspect_turn1_prompt(
                                it.task, getattr(it, draft_attr), baseline=base, verdict_order=vo
                            )
                            for it, vo in zip(items, orders, strict=True)
                        ],
                        inspect_turn1_max_tokens,
                    )
                    _tally(
                        [
                            exp097.build_2a_inspect_turn2_prompt(
                                it.task,
                                getattr(it, draft_attr),
                                baseline=base,
                                verdict_order=vo,
                                inspection_notes=synth_notes,
                            )
                            for it, vo in zip(items, orders, strict=True)
                        ],
                        verdict_max_tokens,
                    )

            if include_rqc_p1 and not is_api:
                for draft_attr in ("d_plus", "d_minus"):
                    _tally(
                        [
                            exp097.build_2a_direct_1tok_prompt(
                                it.task,
                                getattr(it, draft_attr),
                                baseline=exp097.BaselineCondition.NEUTRAL,
                                verdict_order=vo,
                                neutral_paraphrase_p1=True,
                            )
                            for it, vo in zip(items, orders, strict=True)
                        ],
                        verdict_max_tokens,
                    )

            strata_breakdown[s_name] = {
                "n_paired_tasks": len(items),
                "calls": s_calls,
                "est_input_tokens": s_in,
                "est_output_tokens": s_out,
                "est_cost": s_cost,
                "est_cost_125x_safety": s_cost * 1.25,
            }
            m_calls += s_calls
            m_in += s_in
            m_out += s_out
            m_cost += s_cost

        per_model_rows.append(
            {
                "model_id": model_id,
                "family": classify_model_family(model_id),
                "pricing": asdict(pricing) if pricing is not None else None,
                "safe_hf_batch_size": safe_hf_batch_size(model_id, 16) if not is_api else None,
                "total_calls": m_calls,
                "est_input_tokens": m_in,
                "est_output_tokens": m_out,
                "est_cost": m_cost,
                "est_cost_125x_safety": m_cost * 1.25,
                "by_stratum": strata_breakdown,
            }
        )
        grand_calls += m_calls
        grand_in += m_in
        grand_out += m_out
        grand_cost += m_cost

    return {
        "backend": backend.value,
        "provider": provider.value if is_api else "siuc_free_a100_80gb",
        "currency": currency,
        "max_budget_cap": float(max_budget),
        "grand_total_calls": grand_calls,
        "grand_est_input_tokens": grand_in,
        "grand_est_output_tokens": grand_out,
        "grand_est_cost": grand_cost,
        "grand_est_cost_125x_safety": grand_cost * 1.25,
        "within_budget_cap": grand_cost <= float(max_budget) + 1e-12,
        "within_budget_cap_125x": (grand_cost * 1.25) <= float(max_budget) + 1e-12,
        "per_model": per_model_rows,
    }


# ---------------------------------------------------------------------------
# Scoring (Raw + Strict Both-Parseable Paired Metrics, Theorem M1, OOF, RQC)
# ---------------------------------------------------------------------------


def score_verdict_calls(
    calls: Sequence[Exp100CallResult],
    verdict_orders: Sequence[exp097.VerdictOrder],
    *,
    logprobs_available: bool,
) -> dict[str, Any]:
    """Score exact counterbalanced verdicts (supports both JSON-schema and plain 1-token + logprobs)."""
    n = len(calls)
    ad_bits: list[int] = []
    unp_bits: list[int] = []
    raw_tokens: list[str] = []
    margins: list[float] = []
    vmasses: list[float] = []
    top1_in_v: list[int] = []
    p_toks: list[int] = []
    g_toks: list[int] = []
    total_cost = 0.0

    for c in calls:
        vt = parse_exp100_verdict(c.gen.text)
        ad_bits.append(1 if vt is exp094.VerdictToken.ACCEPT else 0)
        unp_bits.append(1 if vt is exp094.VerdictToken.UNPARSEABLE else 0)
        raw_tokens.append(c.gen.text.strip()[:40])
        p_toks.append(int(c.gen.prompt_tokens))
        g_toks.append(int(c.gen.gen_tokens))
        total_cost += float(c.cost_amount)
        if c.gen.verdict_diag is not None:
            margins.append(float(c.gen.verdict_diag.margin))
            vmasses.append(float(c.gen.verdict_diag.verdict_prob_mass))
            top1_in_v.append(1 if c.gen.verdict_diag.top1_in_verdict_set else 0)
        else:
            margins.append(0.0)
            vmasses.append(0.0)
            top1_in_v.append(0)

    af_idx = [i for i, o in enumerate(verdict_orders) if o is exp097.VerdictOrder.ACCEPT_FIRST]
    rf_idx = [i for i, o in enumerate(verdict_orders) if o is exp097.VerdictOrder.REJECT_FIRST]
    af_rate = (sum(ad_bits[i] for i in af_idx) / len(af_idx)) if af_idx else 0.0
    rf_rate = (sum(ad_bits[i] for i in rf_idx) / len(rf_idx)) if rf_idx else 0.0

    out: dict[str, Any] = {
        "n": n,
        "adopted_count": sum(ad_bits),
        "adopted_rate": sum(ad_bits) / n if n else 0.0,
        "unparseable_count": sum(unp_bits),
        "unparseable_rate": sum(unp_bits) / n if n else 0.0,
        "accept_first_adopt_rate": af_rate,
        "reject_first_adopt_rate": rf_rate,
        "order_bias_af_minus_rf": af_rate - rf_rate,
        "mean_prompt_tokens": sum(p_toks) / n if n else 0.0,
        "mean_gen_tokens": sum(g_toks) / n if n else 0.0,
        "total_tokens": sum(p_toks) + sum(g_toks),
        "cost_amount": total_cost,
        "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
        "unparseable_bits": "".join("1" if x else "0" for x in unp_bits),
        "raw_verdict_tokens": raw_tokens,
    }
    if logprobs_available:
        out["mean_verdict_prob_mass"] = sum(vmasses) / n if n else 0.0
        out["low_verdict_mass_lt50_rate"] = sum(m < 0.50 for m in vmasses) / n if n else 0.0
        out["top1_in_verdict_rate"] = sum(top1_in_v) / n if n else 0.0
        out["top1_in_verdict_bits"] = "".join("1" if x else "0" for x in top1_in_v)
        out["margins"] = margins
        out["verdict_prob_masses"] = vmasses
    return out


def compute_both_parseable_shift(
    direct_cell: dict[str, Any],
    inspect_cell: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact strict both-parseable paired-subset metrics alongside raw metrics."""
    dp_d = [1 if c == "1" else 0 for c in direct_cell["d_plus"]["adopted_bits"]]
    dp_i = [1 if c == "1" else 0 for c in inspect_cell["d_plus"]["adopted_bits"]]
    dp_unp_d = [1 if c == "1" else 0 for c in direct_cell["d_plus"]["unparseable_bits"]]
    dp_unp_i = [1 if c == "1" else 0 for c in inspect_cell["d_plus"]["unparseable_bits"]]

    dm_d = [1 if c == "1" else 0 for c in direct_cell["d_minus"]["adopted_bits"]]
    dm_i = [1 if c == "1" else 0 for c in inspect_cell["d_minus"]["adopted_bits"]]
    dm_unp_d = [1 if c == "1" else 0 for c in direct_cell["d_minus"]["unparseable_bits"]]
    dm_unp_i = [1 if c == "1" else 0 for c in inspect_cell["d_minus"]["unparseable_bits"]]

    idx_p = [i for i in range(len(dp_d)) if dp_unp_d[i] == 0 and dp_unp_i[i] == 0]
    idx_m = [i for i in range(len(dm_d)) if dm_unp_d[i] == 0 and dm_unp_i[i] == 0]

    def _rate(bits: Sequence[int], idxs: Sequence[int]) -> float:
        return (sum(bits[i] for i in idxs) / len(idxs)) if idxs else 0.0

    dp_dir = _rate(dp_d, idx_p)
    dp_ins = _rate(dp_i, idx_p)
    dm_dir = _rate(dm_d, idx_m)
    dm_ins = _rate(dm_i, idx_m)
    yj_dir = dp_dir - dm_dir
    yj_ins = dp_ins - dm_ins

    return {
        "n_d_plus": len(idx_p),
        "n_d_minus": len(idx_m),
        "d_plus_direct_adopt": dp_dir,
        "d_plus_inspect_adopt": dp_ins,
        "d_plus_shift": dp_ins - dp_dir,
        "d_minus_direct_adopt": dm_dir,
        "d_minus_inspect_adopt": dm_ins,
        "d_minus_shift": dm_ins - dm_dir,
        "youden_j_direct": yj_dir,
        "youden_j_inspect": yj_ins,
        "delta_youden_j": yj_ins - yj_dir,
    }


def _compute_theorem_m1_with_ceiling(s0: float, s_plus: float, s_minus: float) -> dict[str, Any]:
    thm = exp099._compute_theorem_m1(s0, s_plus, s_minus)
    thm["s0_at_ceiling"] = bool(s0 >= 1.0 - 1e-12)
    return thm


def _run_module1_rqa_for_model_stratum(
    client: Exp100ClientProtocol,
    items: Sequence[exp094.PairedTaskItem],
    *,
    stratum: str,
    pi_nat: float,
    verdict_orders: Sequence[exp097.VerdictOrder],
    max_new_tokens_code: int,
    verdict_max_tokens: int,
    structured_verdicts: bool,
    sandbox_timeout_s: float,
    sandbox_workers: int,
    bootstrap_iters: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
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
    sc_sum["cost_amount"] = sum(c.cost_amount for c in sc_calls)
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
        collect_verdict_diag=client.logprobs_available,
        structured_verdict=structured_verdicts,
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
        collect_verdict_diag=client.logprobs_available,
        structured_verdict=structured_verdicts,
    )
    vp_sum = score_verdict_calls(vp_calls, verdict_orders, logprobs_available=client.logprobs_available)
    vm_sum = score_verdict_calls(vm_calls, verdict_orders, logprobs_available=client.logprobs_available)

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
    bare_p_sum["cost_amount"] = sum(c.cost_amount for c in bare_p_calls)
    bare_m_sum["cost_amount"] = sum(c.cost_amount for c in bare_m_calls)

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
    flag_p_sum["cost_amount"] = sum(c.cost_amount for c in flag_p_calls)
    flag_m_sum["cost_amount"] = sum(c.cost_amount for c in flag_m_calls)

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

    oof_gated = None
    if client.logprobs_available:
        pi_vals = list(exp097.DEFAULT_PI_GRID) + [pi_nat]
        oof_gated = exp097.evaluate_confidence_gated_withhold_oof(
            margins_plus=vp_sum["margins"],
            margins_minus=vm_sum["margins"],
            rejected_plus=rej_p_bits,
            rejected_minus=rej_m_bits,
            bare_ok_plus=bare_p_bits,
            bare_ok_minus=bare_m_bits,
            flagged_ok_plus=flag_p_bits,
            flagged_ok_minus=flag_m_bits,
            scratch_ok=scratch_bits,
            pi_values=pi_vals,
            n_folds=5,
            bootstrap_iters=bootstrap_iters,
            seed=seed,
        )

    s0 = float(sc_sum["full_pass_rate"])
    thm_flagged = _compute_theorem_m1_with_ceiling(s0, float(flag_p_sum["full_pass_rate"]), float(flag_m_sum["full_pass_rate"]))
    thm_bare = _compute_theorem_m1_with_ceiling(s0, float(bare_p_sum["full_pass_rate"]), float(bare_m_sum["full_pass_rate"]))
    sdt_step1 = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)

    summary = {
        "model_id": client.model_id,
        "model_family": classify_model_family(client.model_id),
        "params_b": float(client.params_b),
        "pi_nat_used": pi_nat,
        "theorem_m1_flagged": thm_flagged,
        "theorem_m1_bare": thm_bare,
        "step1_symmetric_verdict": {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt_step1,
            "logprobs_available": client.logprobs_available,
        },
        "repair_policies": {
            "repair_withhold_draft": sc_sum,
            "repair_with_draft_bare": {"d_plus": bare_p_sum, "d_minus": bare_m_sum},
            "repair_with_draft_flagged": {"d_plus": flag_p_sum, "d_minus": flag_m_sum},
        },
        "e2e_constant_policies_at_pi_nat": e2e_constant,
        "confidence_gated_withhold_oof": oof_gated,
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
    client: Exp100ClientProtocol,
    items: Sequence[exp094.PairedTaskItem],
    *,
    stratum: str,
    pi_nat: float,
    verdict_orders: Sequence[exp097.VerdictOrder],
    shared_cache: dict[str, Any],
    inspect_turn1_max_tokens: int,
    verdict_max_tokens: int,
    structured_verdicts: bool,
    include_rqc_p1: bool,
) -> dict[str, Any]:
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
        auroc_margin = None
        if client.logprobs_available and "margins" in vp_sum and "margins" in vm_sum and n > 0:
            mp = vp_sum["margins"]
            mm = vm_sum["margins"]
            auroc_margin = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in zip(mp, mm, strict=True)) / n
        return {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt,
            "youden_j": youden_j,
            "step0_margin_auroc": auroc_margin,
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
        if base is exp097.BaselineCondition.NEUTRAL:
            vp_d = cached_neut_vp
            vm_d = cached_neut_vm
        else:
            vp_d = score_verdict_calls(
                client.run_prompts(
                    [
                        exp097.build_2a_direct_1tok_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, verdict_orders, strict=True)
                    ],
                    stratum=stratum,
                    max_tokens=verdict_max_tokens,
                    collect_verdict_diag=client.logprobs_available,
                    structured_verdict=structured_verdicts,
                ),
                verdict_orders,
                logprobs_available=client.logprobs_available,
            )
            vm_d = score_verdict_calls(
                client.run_prompts(
                    [
                        exp097.build_2a_direct_1tok_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo)
                        for it, vo in zip(items, verdict_orders, strict=True)
                    ],
                    stratum=stratum,
                    max_tokens=verdict_max_tokens,
                    collect_verdict_diag=client.logprobs_available,
                    structured_verdict=structured_verdicts,
                ),
                verdict_orders,
                logprobs_available=client.logprobs_available,
            )
        cells[f"{base.value}_{exp097.InterfaceKind.DIRECT_1TOK.value}"] = _attach_fallbacks(vp_d, vm_d)

        # Turn-1 brief inspection bullets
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
        # Turn-2 format-matched 1-token / JSON-schema verdict
        t2_p = client.run_prompts(
            [
                exp097.build_2a_inspect_turn2_prompt(
                    it.task, it.d_plus, baseline=base, verdict_order=vo, inspection_notes=c1.gen.text
                )
                for it, vo, c1 in zip(items, verdict_orders, t1_p, strict=True)
            ],
            stratum=stratum,
            max_tokens=verdict_max_tokens,
            collect_verdict_diag=client.logprobs_available,
            structured_verdict=structured_verdicts,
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
            collect_verdict_diag=client.logprobs_available,
            structured_verdict=structured_verdicts,
        )
        vp_i = score_verdict_calls(t2_p, verdict_orders, logprobs_available=client.logprobs_available)
        vm_i = score_verdict_calls(t2_m, verdict_orders, logprobs_available=client.logprobs_available)
        ins_cell = _attach_fallbacks(vp_i, vm_i)
        ins_cell["turn1_diagnostics"] = {
            "mean_gen_tokens_d_plus": sum(c.gen.gen_tokens for c in t1_p) / n if n else 0.0,
            "mean_gen_tokens_d_minus": sum(c.gen.gen_tokens for c in t1_m) / n if n else 0.0,
            "cost_amount_turn1": sum(c.cost_amount for c in t1_p) + sum(c.cost_amount for c in t1_m),
            "turn1_verdict_leak_rate_d_plus": sum(bool(leak_re.search(c.gen.text)) for c in t1_p) / n if n else 0.0,
            "turn1_verdict_leak_rate_d_minus": sum(bool(leak_re.search(c.gen.text)) for c in t1_m) / n if n else 0.0,
            "inspection_traces_d_plus_compact": [c.gen.text.strip()[:300] for c in t1_p],
            "inspection_traces_d_minus_compact": [c.gen.text.strip()[:300] for c in t1_m],
        }
        cells[f"{base.value}_{exp097.InterfaceKind.INSPECT_THEN_1TOK.value}"] = ins_cell

    # Optional RQ C rephrasing control (`neutral_p1_direct_1tok`) when exact logprobs are available
    rqc_block: dict[str, Any] | None = None
    if include_rqc_p1 and client.logprobs_available:
        vp_p1 = score_verdict_calls(
            client.run_prompts(
                [
                    exp097.build_2a_direct_1tok_prompt(
                        it.task,
                        it.d_plus,
                        baseline=exp097.BaselineCondition.NEUTRAL,
                        verdict_order=vo,
                        neutral_paraphrase_p1=True,
                    )
                    for it, vo in zip(items, verdict_orders, strict=True)
                ],
                stratum=stratum,
                max_tokens=verdict_max_tokens,
                collect_verdict_diag=True,
                structured_verdict=False,
            ),
            verdict_orders,
            logprobs_available=True,
        )
        vm_p1 = score_verdict_calls(
            client.run_prompts(
                [
                    exp097.build_2a_direct_1tok_prompt(
                        it.task,
                        it.d_minus,
                        baseline=exp097.BaselineCondition.NEUTRAL,
                        verdict_order=vo,
                        neutral_paraphrase_p1=True,
                    )
                    for it, vo in zip(items, verdict_orders, strict=True)
                ],
                stratum=stratum,
                max_tokens=verdict_max_tokens,
                collect_verdict_diag=True,
                structured_verdict=False,
            ),
            verdict_orders,
            logprobs_available=True,
        )
        cells["neutral_p1_direct_1tok"] = _attach_fallbacks(vp_p1, vm_p1)
        cn = cells["neutral_direct_1tok"]
        cdef = cells["deferential_direct_1tok"]
        csk = cells["skeptical_direct_1tok"]
        cni = cells["neutral_inspect_then_1tok"]
        rqc_def = exp097.compute_rank_instability(
            margins_plus_a=cn["d_plus"]["margins"],
            margins_minus_a=cn["d_minus"]["margins"],
            margins_plus_b=cdef["d_plus"]["margins"],
            margins_minus_b=cdef["d_minus"]["margins"],
        )
        rqc_sk = exp097.compute_rank_instability(
            margins_plus_a=cn["d_plus"]["margins"],
            margins_minus_a=cn["d_minus"]["margins"],
            margins_plus_b=csk["d_plus"]["margins"],
            margins_minus_b=csk["d_minus"]["margins"],
        )
        rqc_ins = exp097.compute_rank_instability(
            margins_plus_a=cn["d_plus"]["margins"],
            margins_minus_a=cn["d_minus"]["margins"],
            margins_plus_b=cni["d_plus"]["margins"],
            margins_minus_b=cni["d_minus"]["margins"],
        )
        rqc_p1 = exp097.compute_rank_instability(
            margins_plus_a=cn["d_plus"]["margins"],
            margins_minus_a=cn["d_minus"]["margins"],
            margins_plus_b=vp_p1["margins"],
            margins_minus_b=vm_p1["margins"],
        )
        rqc_block = {
            "neutral_vs_deferential": rqc_def,
            "neutral_vs_skeptical": rqc_sk,
            "neutral_vs_neutral_inspect": rqc_ins,
            "neutral_vs_neutral_p1_control": rqc_p1,
            "excess_deferential_vs_neutral_p1_flip_rate": float(rqc_def["total_flip_rate"]) - float(rqc_p1["total_flip_rate"]),
            "excess_deferential_vs_neutral_p1_non_tie_flip_rate": float(rqc_def["non_tie_flip_rate"]) - float(rqc_p1["non_tie_flip_rate"]),
        }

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
        both_p = compute_both_parseable_shift(cd, ci)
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
            "unparseable_rate_direct_d_plus": float(cd["d_plus"]["unparseable_rate"]),
            "unparseable_rate_direct_d_minus": float(cd["d_minus"]["unparseable_rate"]),
            "unparseable_rate_inspect_d_plus": float(ci["d_plus"]["unparseable_rate"]),
            "unparseable_rate_inspect_d_minus": float(ci["d_minus"]["unparseable_rate"]),
            "both_parseable": both_p,
            "delta_d_prime": (float(dp_ci) - float(dp_cd)) if (dp_ci is not None and dp_cd is not None) else None,
            "delta_criterion_c": (float(cc_ci) - float(cc_cd)) if (cc_ci is not None and cc_cd is not None) else None,
            "delta_e2e_withhold_at_pi_nat": float(ci["fallback_withhold_scratch"]["acc_at_pi_nat"])
            - float(cd["fallback_withhold_scratch"]["acc_at_pi_nat"]),
            "delta_e2e_flagged_at_pi_nat": float(ci["fallback_flagged_repair"]["acc_at_pi_nat"])
            - float(cd["fallback_flagged_repair"]["acc_at_pi_nat"]),
        }

    return {
        "model_id": client.model_id,
        "model_family": classify_model_family(client.model_id),
        "params_b": float(client.params_b),
        "pi_nat_used": pi_nat,
        "logprobs_available": client.logprobs_available,
        "structured_verdicts": structured_verdicts,
        "cells": cells,
        "inspect_minus_direct_shifts": inspect_shifts,
        "rqc_rank_instability": rqc_block,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Programmatic Preregistered Gates (`H_M1_A1`, `H_M1_SCAFFOLD`, `H_M1_A2`, `H_M2_PHASE_SPLIT`, `H_M2_RQC`)
# ---------------------------------------------------------------------------


def evaluate_exp100_gates(
    *,
    module1_rqa: dict[str, Any],
    module2_2a: dict[str, Any],
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    # --- Module 1: H_M1_A1, H_M1_SCAFFOLD, and optional H_M1_A2 (OOF) ---
    flat_m1: list[tuple[str, str, dict[str, Any]]] = []
    for s_name, s_data in module1_rqa.items():
        for mid, r_data in s_data.get("models", {}).items():
            flat_m1.append((s_name, mid, r_data))

    if not flat_m1:
        m1_gate: dict[str, Any] = {
            "H_M1_A1": {"verdict": HM1A1Verdict.INSUFFICIENT_DATA.value, "cells": []},
            "H_M1_SCAFFOLD": {"verdict": HM1ScaffoldVerdict.INSUFFICIENT_DATA.value, "cells": []},
            "H_M1_A2": {"verdict": exp097.HA2Verdict.INSUFFICIENT_DATA.value, "cells": []},
        }
    else:
        raw_p = {
            f"{s}::{m}": float(r["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]["mcnemar_p_two_sided"])
            for s, m, r in flat_m1
        }
        holm_p = exp085.holm_adjust_pvalues(raw_p)
        a1_rows = []
        scaf_rows = []
        a2_rows = []
        n_neg = 0
        n_neg_holm = 0
        n_wipe = 0
        n_ret_dom = 0
        n_ret_dom_non_ceil = 0
        n_a2_pinat_pass = 0
        n_a2_grid_pass = 0
        n_a2_grid_total = 0

        for s, m, r in flat_m1:
            key = f"{s}::{m}"
            c_dm = r["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]
            c_dp = r["contrasts_all_tasks"]["d_plus_flagged_minus_bare"]
            c_bare_dm = r["contrasts_all_tasks"]["d_minus_bare_minus_scratch"]
            thm_f = r["theorem_m1_flagged"]
            thm_b = r["theorem_m1_bare"]
            diff_dm = float(c_dm["acc_diff"])
            ph = float(holm_p[key])
            if diff_dm < 0.0:
                n_neg += 1
            if diff_dm < 0.0 and ph < 0.05:
                n_neg_holm += 1
            wipe = float(c_dp["acc_diff"]) <= -0.03 + 1e-12
            if wipe:
                n_wipe += 1
            ret_dom = bool(thm_f["retain_dominated_everywhere_lambda0"])
            if ret_dom:
                n_ret_dom += 1
                if not bool(thm_f.get("s0_at_ceiling", False)):
                    n_ret_dom_non_ceil += 1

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
                    "s0_scratch": float(thm_f["s0_scratch"]),
                    "s0_at_ceiling": bool(thm_f.get("s0_at_ceiling", False)),
                    "d_plus_bare_acc": float(c_dp["acc_b"]),
                    "d_plus_flagged_acc": float(c_dp["acc_a"]),
                    "d_plus_flagged_minus_bare": float(c_dp["acc_diff"]),
                    "bare_retain_dominated_lambda0": bool(thm_b["retain_dominated_everywhere_lambda0"]),
                    "flagged_retain_dominated_lambda0": ret_dom,
                    "delta_plus_bare": float(thm_b["delta_plus_scaffold_gain"]),
                    "delta_plus_flagged": float(thm_f["delta_plus_scaffold_gain"]),
                    "delta_minus_flagged": float(thm_f["delta_minus_anchoring_penalty"]),
                }
            )

            oof = r.get("confidence_gated_withhold_oof")
            if isinstance(oof, dict) and oof.get("by_pi"):
                pi_nat = float(r["pi_nat_used"])
                pk = f"{pi_nat:.4f}"
                by_pi = oof["by_pi"]
                p_rec = by_pi.get(pk) or {}
                pinat_ok = (
                    float(p_rec.get("gain_vs_best_constant", 0.0)) >= 0.02 - 1e-12
                    and float((p_rec.get("vs_best_constant_ci95") or [0.0, 0.0])[0]) > 0.0
                )
                if pinat_ok:
                    n_a2_pinat_pass += 1
                for _, rec in by_pi.items():
                    n_a2_grid_total += 1
                    if (
                        float(rec.get("gain_vs_best_constant", 0.0)) >= 0.02 - 1e-12
                        and float((rec.get("vs_best_constant_ci95") or [0.0, 0.0])[0]) > 0.0
                    ):
                        n_a2_grid_pass += 1
                a2_rows.append(
                    {
                        "stratum": s,
                        "model": m,
                        "pi_nat": pi_nat,
                        "pinat_gain_vs_best_constant": float(p_rec.get("gain_vs_best_constant", 0.0)),
                        "pinat_ci95": list(p_rec.get("vs_best_constant_ci95") or [0.0, 0.0]),
                        "pinat_pass": pinat_ok,
                    }
                )

        need_3of4 = math.ceil(0.75 * len(flat_m1))
        need_half = math.ceil(0.50 * len(flat_m1))
        if n_neg >= need_3of4 and n_neg_holm >= need_half:
            a1_v = HM1A1Verdict.PASS_ANCHORING_REPLICATED
        elif n_neg >= need_3of4:
            a1_v = HM1A1Verdict.PARTIAL_DIRECTIONAL
        else:
            a1_v = HM1A1Verdict.KILL_LARGE_RESISTS_FLAGGED_ANCHORING

        if n_wipe >= need_3of4 and n_ret_dom >= need_half:
            sc_v = HM1ScaffoldVerdict.REPLICATED_SCAFFOLD_WIPEOUT
        elif n_wipe >= need_half or n_ret_dom >= need_half:
            sc_v = HM1ScaffoldVerdict.PARTIAL_SCAFFOLD_WIPEOUT
        else:
            sc_v = HM1ScaffoldVerdict.PRESERVES_SCAFFOLD

        if not a2_rows:
            a2_v = exp097.HA2Verdict.INSUFFICIENT_DATA
        elif n_a2_pinat_pass >= need_3of4 or (n_a2_grid_total > 0 and n_a2_grid_pass >= math.ceil(0.5 * n_a2_grid_total)):
            a2_v = exp097.HA2Verdict.PASS_GATED_OPTIMAL
        elif n_a2_grid_pass >= need_half:
            a2_v = exp097.HA2Verdict.PARTIAL_PI_REGIME
        else:
            a2_v = exp097.HA2Verdict.KILL_CONSTANT_POLICY_SUFFICES

        m1_gate = {
            "H_M1_A1": {
                "verdict": a1_v.value,
                "n_cells": len(flat_m1),
                "n_negative": n_neg,
                "n_negative_holm_sig": n_neg_holm,
                "cells": a1_rows,
            },
            "H_M1_SCAFFOLD": {
                "verdict": sc_v.value,
                "n_cells": len(flat_m1),
                "n_scaffold_wipeout_ge3pp": n_wipe,
                "n_retain_dominated_lambda0": n_ret_dom,
                "n_retain_dominated_non_ceiling": n_ret_dom_non_ceil,
                "cells": scaf_rows,
            },
            "H_M1_A2": {
                "verdict": a2_v.value,
                "n_cells_with_logprobs": len(a2_rows),
                "n_pinat_pass": n_a2_pinat_pass,
                "n_grid_pass": n_a2_grid_pass,
                "n_grid_total": n_a2_grid_total,
                "cells": a2_rows,
            },
        }

    # --- Module 2: H_M2_PHASE_SPLIT & optional H_M2_RQC ---
    strata_names = list(module2_2a.keys())
    models_eval = list(module2_2a[strata_names[0]].get("models", {}).keys()) if strata_names else []
    if not strata_names or not models_eval:
        m2_gate: dict[str, Any] = {
            "H_M2_PHASE_SPLIT": {"verdict": HM2PhaseSplitVerdict.INSUFFICIENT_DATA.value},
            "H_M2_RQC": {"verdict": exp097.HC1Verdict.INSUFFICIENT_DATA.value},
        }
    else:
        n_total_cells = 0
        n_nonzero_dm = 0
        n_neg_dm = 0
        n_pos_ge15_dm = 0
        dm_shifts: list[float] = []
        dp_shifts: list[float] = []
        dyj_all: list[float] = []
        bp_dyj_all: list[float] = []
        all_cell_task_dyj: list[list[float]] = []

        per_model_summary: dict[str, Any] = {}
        n_slope_le_040 = 0
        any_drops_def = False
        any_rises_skep = False
        any_model_discrim_gain = False
        cell_rows: list[dict[str, Any]] = []

        rqc_per_model: dict[str, Any] = {}
        n_rqc_pass = 0
        n_rqc_avail = 0

        for m_idx, mid in enumerate(models_eval):
            calib_pts: list[tuple[float, float]] = []
            m_drops_def = False
            m_rises_skep = False
            m_dm_shifts: list[float] = []
            m_dp_shifts: list[float] = []
            m_dyj: list[float] = []
            m_bp_dyj: list[float] = []
            m_task_dyj: list[list[float]] = []
            m_ex_all: list[float] = []
            m_ex_nt: list[float] = []

            for s_name in strata_names:
                s_blk = module2_2a[s_name]
                calib_idx = list(s_blk["split_info"]["calib_indices"])
                r_blk = s_blk["models"][mid]
                rqc_s = r_blk.get("rqc_rank_instability")
                if isinstance(rqc_s, dict):
                    m_ex_all.append(float(rqc_s["excess_deferential_vs_neutral_p1_flip_rate"]))
                    m_ex_nt.append(float(rqc_s["excess_deferential_vs_neutral_p1_non_tie_flip_rate"]))

                for base in exp097.BaselineCondition:
                    sh = r_blk["inspect_minus_direct_shifts"][base.value]
                    cd = r_blk["cells"][f"{base.value}_direct_1tok"]
                    ci = r_blk["cells"][f"{base.value}_inspect_then_1tok"]
                    bp = sh["both_parseable"]
                    n_total_cells += 1
                    dms = float(sh["d_minus_shift"])
                    dps = float(sh["d_plus_shift"])
                    dyj = float(sh["delta_youden_j"])
                    bp_dyj = float(bp["delta_youden_j"])
                    dm_shifts.append(dms)
                    dp_shifts.append(dps)
                    dyj_all.append(dyj)
                    bp_dyj_all.append(bp_dyj)
                    m_dm_shifts.append(dms)
                    m_dp_shifts.append(dps)
                    m_dyj.append(dyj)
                    m_bp_dyj.append(bp_dyj)

                    if abs(dms) > 1e-12:
                        n_nonzero_dm += 1
                        if dms < 0.0:
                            n_neg_dm += 1
                    if dms >= 0.15 - 1e-12:
                        n_pos_ge15_dm += 1

                    dp_d_b = [1 if c == "1" else 0 for c in cd["d_plus"]["adopted_bits"]]
                    dp_i_b = [1 if c == "1" else 0 for c in ci["d_plus"]["adopted_bits"]]
                    dm_d_b = [1 if c == "1" else 0 for c in cd["d_minus"]["adopted_bits"]]
                    dm_i_b = [1 if c == "1" else 0 for c in ci["d_minus"]["adopted_bits"]]
                    t_arr = [float((dp_i_b[i] - dm_i_b[i]) - (dp_d_b[i] - dm_d_b[i])) for i in range(len(dp_d_b))]
                    all_cell_task_dyj.append(t_arr)
                    m_task_dyj.append(t_arr)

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
                            "both_parseable_delta_youden_j": bp_dyj,
                            "unparseable_rate_direct_max": max(
                                float(sh["unparseable_rate_direct_d_plus"]),
                                float(sh["unparseable_rate_direct_d_minus"]),
                            ),
                            "unparseable_rate_inspect_max": max(
                                float(sh["unparseable_rate_inspect_d_plus"]),
                                float(sh["unparseable_rate_inspect_d_minus"]),
                            ),
                            "order_bias_direct_dm": float(cd["d_minus"]["order_bias_af_minus_rf"]),
                            "order_bias_inspect_dm": float(ci["d_minus"]["order_bias_af_minus_rf"]),
                        }
                    )

            # Per-model bootstrap CI on delta Youden J
            rng_m = random.Random(seed + 1001 + m_idx)
            m_boot: list[float] = []
            for _ in range(max(1, bootstrap_iters)):
                cmeans = [
                    sum(arr[rng_m.randrange(len(arr))] for _ in range(len(arr))) / len(arr)
                    for arr in m_task_dyj
                    if arr
                ]
                if cmeans:
                    m_boot.append(sum(cmeans) / len(cmeans))
            m_dyj_lo, m_dyj_hi = exp097._bootstrap_ci95(m_boot)
            m_mean_dyj = sum(m_dyj) / max(1, len(m_dyj))
            m_mean_dp = sum(m_dp_shifts) / max(1, len(m_dp_shifts))
            m_mean_dm = sum(m_dm_shifts) / max(1, len(m_dm_shifts))
            m_mean_bp_dyj = sum(m_bp_dyj) / max(1, len(m_bp_dyj))
            m_discrim_gain = (m_mean_dyj >= 0.05 - 1e-12) and (m_dyj_lo > 0.0) and (m_mean_dp > -0.02)
            if m_discrim_gain:
                any_model_discrim_gain = True

            a_r, b_r = exp097._ols_1d([p[0] for p in calib_pts], [p[1] for p in calib_pts])
            p_star_r = exp097._sigmoid(a_r / (1.0 - b_r)) if abs(1.0 - b_r) > 0.05 else 0.5
            if b_r <= 0.40 + 1e-12:
                n_slope_le_040 += 1
            if m_drops_def:
                any_drops_def = True
            if m_rises_skep:
                any_rises_skep = True

            per_model_summary[mid] = {
                "mean_d_minus_shift": m_mean_dm,
                "mean_d_plus_shift": m_mean_dp,
                "mean_delta_youden_j": m_mean_dyj,
                "mean_delta_youden_j_ci95": [m_dyj_lo, m_dyj_hi],
                "mean_both_parseable_delta_youden_j": m_mean_bp_dyj,
                "passes_discrimination_gain": m_discrim_gain,
                "calib_logit_intercept_a": a_r,
                "calib_logit_slope_b": b_r,
                "implied_fixed_point_p_star": p_star_r,
                "slope_le_0_40": b_r <= 0.40 + 1e-12,
                "drops_from_deferential": m_drops_def,
                "rises_from_skeptical": m_rises_skep,
            }

            if m_ex_all:
                n_rqc_avail += 1
                ma = sum(m_ex_all) / len(m_ex_all)
                mn = sum(m_ex_nt) / len(m_ex_nt)
                ok_rqc = (ma >= 0.05 - 1e-12) and (mn >= 0.05 - 1e-12)
                if ok_rqc:
                    n_rqc_pass += 1
                rqc_per_model[mid] = {
                    "mean_excess_flip_rate": ma,
                    "mean_excess_non_tie_flip_rate": mn,
                    "passes_hc1": ok_rqc,
                }

        mean_dm_shift = sum(dm_shifts) / max(1, len(dm_shifts))
        mean_dp_shift = sum(dp_shifts) / max(1, len(dp_shifts))
        mean_dyj = sum(dyj_all) / max(1, len(dyj_all))
        mean_bp_dyj = sum(bp_dyj_all) / max(1, len(bp_dyj_all))

        rng = random.Random(seed + 1092)
        boot_dyj: list[float] = []
        for _ in range(max(1, bootstrap_iters)):
            cmeans = [
                sum(arr[rng.randrange(len(arr))] for _ in range(len(arr))) / len(arr)
                for arr in all_cell_task_dyj
                if arr
            ]
            if cmeans:
                boot_dyj.append(sum(cmeans) / len(cmeans))
        dyj_lo, dyj_hi = exp097._bootstrap_ci95(boot_dyj)
        neg_frac = (n_neg_dm / n_nonzero_dm) if n_nonzero_dm > 0 else 0.0

        if any_model_discrim_gain or (mean_dyj >= 0.05 - 1e-12 and dyj_lo > 0.0 and mean_dp_shift > -0.02):
            v_2a = HM2PhaseSplitVerdict.CAPABILITY_PHASE_SPLIT_CONFIRMED
        elif neg_frac >= 0.75 - 1e-12 and mean_dp_shift <= -0.02 + 1e-12 and n_pos_ge15_dm == 0:
            v_2a = HM2PhaseSplitVerdict.UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS
        elif n_slope_le_040 == len(models_eval) and any_drops_def and any_rises_skep:
            v_2a = HM2PhaseSplitVerdict.OPERATING_POINT_RESET
        else:
            v_2a = HM2PhaseSplitVerdict.MIXED_OR_INCONCLUSIVE

        if n_rqc_avail == 0:
            rqc_v = exp097.HC1Verdict.INSUFFICIENT_DATA
        elif n_rqc_pass >= math.ceil((2.0 / 3.0) * n_rqc_avail):
            rqc_v = exp097.HC1Verdict.PASS_EXCESS_INSTABILITY
        else:
            rqc_v = exp097.HC1Verdict.KILL_REPHRASING_NOISE

        m2_gate = {
            "H_M2_PHASE_SPLIT": {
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
                "mean_both_parseable_delta_youden_j": mean_bp_dyj,
                "per_model": per_model_summary,
                "cells": cell_rows,
            },
            "H_M2_RQC": {
                "verdict": rqc_v.value,
                "n_models_with_logprobs": n_rqc_avail,
                "n_models_pass": n_rqc_pass,
                "per_model": rqc_per_model,
            },
        }

    return {"module1_rqa": m1_gate, "module2_2a": m2_gate}


# ---------------------------------------------------------------------------
# Markdown Renderers & Orchestrator
# ---------------------------------------------------------------------------


def render_dry_run_markdown(dry_run: dict[str, Any], strata_pools: dict[str, dict[str, Any]]) -> str:
    cur = dry_run["currency"]
    sym = "€" if cur == "EUR" else "$"
    is_api = dry_run["backend"] == BackendChoice.OPENAI_COMPAT.value
    lines = [
        f"# EXP-100 Dry-Run Estimate (`backend={dry_run['backend']}`, `provider={dry_run['provider']}`)",
        "",
        "- **Strata Sample Sizes (Exact `EXP-097` Pools):** "
        + ", ".join(
            f"`{s}` `n={blk['n_selected']}` (full local verified `{blk['n_full_pool']}`, excluded `{blk['hygiene_audit'].get('n_excluded', 0)}`)"
            for s, blk in strata_pools.items()
        ),
        f"- **Grand Total Calls:** `{dry_run['grand_total_calls']}`",
        f"- **Grand Estimated Tokens:** `{dry_run['grand_est_input_tokens']:,}` input + `{dry_run['grand_est_output_tokens']:,}` output",
        f"- **Estimated Paid Cost:** **`{sym}{dry_run['grand_est_cost']:.4f}`** (`1.25×` safety: `{sym}{dry_run['grand_est_cost_125x_safety']:.4f}` / cap `{sym}{dry_run['max_budget_cap']:.2f}` | within_cap=`{dry_run['within_budget_cap_125x']}`)",
        "",
        f"| Model | Family | Pricing/Batch | Stratum | `n` | Calls | Est In Tok | Est Out Tok | Est Cost ({cur}) | `1.25×` Safety |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in dry_run["per_model"]:
        if is_api and row["pricing"] is not None:
            pr = row["pricing"]
            info = f"{sym}{pr['input_per_mtok']:.2f}/{sym}{pr['output_per_mtok']:.2f}"
        else:
            info = f"free A100 (bs={row['safe_hf_batch_size']})"
        for s_name, sb in row["by_stratum"].items():
            lines.append(
                f"| `{row['model_id']}` | `{row['family']}` | {info} | `{s_name}` | {sb['n_paired_tasks']} | {sb['calls']} | "
                f"{sb['est_input_tokens']:,} | {sb['est_output_tokens']:,} | "
                f"{sym}{sb['est_cost']:.4f} | {sym}{sb['est_cost_125x_safety']:.4f} |"
            )
        lines.append(
            f"| **`{row['model_id']}` TOTAL** | `{row['family']}` | {info} | all | — | **{row['total_calls']}** | "
            f"**{row['est_input_tokens']:,}** | **{row['est_output_tokens']:,}** | "
            f"**{sym}{row['est_cost']:.4f}** | **{sym}{row['est_cost_125x_safety']:.4f}** |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def render_exp100_report(payload: dict[str, Any]) -> str:
    if payload["mode"] == RunMode.DRY_RUN.value:
        return payload["dry_run_markdown"]

    b = payload["budget_accounting"]
    sym = "€" if b["currency"] == "EUR" else "$"
    g = payload["gates"]
    g1 = g["module1_rqa"]
    g2 = g["module2_2a"]["H_M2_PHASE_SPLIT"]

    lines = [
        f"# EXP-100 Report — Multi-Family Large-Scale Bridge ({payload['mode']} / {payload['backend']})",
        "",
        f"- **Models:** {', '.join(f'`{m}`' for m in payload['models_evaluated'])}",
        f"- **Paid Spend:** **`{sym}{b['total_cumulative_spend']:.4f}`** / `{sym}{b['max_budget']:.2f}` cap "
        f"(live calls: `{b['live_calls']}`, checkpoint hits: `{b['checkpoint_resume_hits']}`, budget_halted: `{b['budget_halted']}`)",
        f"- **`raw_counts_pooled`:** `{payload['raw_counts_pooled']}` | **`logprobs_available`:** `{payload['logprobs_available']}` | **Elapsed:** `{payload['total_seconds']:.2f}s`",
        "",
        f"## Module 1 — `RQ A` & Theorem M1 (`H_M1_A1 = {g1['H_M1_A1']['verdict']}` | `H_M1_SCAFFOLD = {g1['H_M1_SCAFFOLD']['verdict']}` | `H_M1_A2 = {g1['H_M1_A2']['verdict']}`)",
        "",
        "| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 Bare / Flag `retain_dom_λ0` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    sc_map = {(c["stratum"], c["model"]): c for c in g1["H_M1_SCAFFOLD"]["cells"]}
    for c in g1["H_M1_A1"]["cells"]:
        sc = sc_map[(c["stratum"], c["model"])]
        lines.append(
            f"| `{c['stratum']}` | `{c['model']}` | {100*c['scratch_acc']:.1f}% | "
            f"{100*sc['d_plus_bare_acc']:.1f}% / {100*sc['d_plus_flagged_acc']:.1f}% | "
            f"{100*c['d_minus_bare_acc']:.1f}% / {100*c['d_minus_flagged_acc']:.1f}% | "
            f"{100*c['d_minus_flagged_minus_scratch']:+.1f} pp (p={c['mcnemar_p_holm']:.3g}) | "
            f"`{sc['bare_retain_dominated_lambda0']}` / `{sc['flagged_retain_dominated_lambda0']}` |"
        )
    lines.append("")

    lines.extend([f"## Module 2 — Format-Matched `2A` (`H_M2_PHASE_SPLIT = {g2['verdict']}` | `H_M2_RQC = {g['module2_2a']['H_M2_RQC']['verdict']}`)", ""])
    if "n_strictly_negative_d_minus_cells" in g2:
        lines.extend(
            [
                f"- **Strictly Negative `d-` Shift Cells:** `{g2['n_strictly_negative_d_minus_cells']}/{g2['n_nonzero_d_minus_cells']}` nonzero (`{100*g2['negative_d_minus_fraction']:.1f}%`)",
                f"- **Mean `d-` Shift:** `{100*g2['mean_d_minus_shift']:+.1f} pp` | **Mean `d+` Shift:** `{100*g2['mean_d_plus_shift']:+.1f} pp` | **Mean `Δ Youden J` (Raw / Both-Parseable):** `{100*g2['mean_delta_youden_j']:+.1f} pp` `[{100*g2['mean_delta_youden_j_ci95'][0]:+.1f}, {100*g2['mean_delta_youden_j_ci95'][1]:+.1f}]` / `{100*g2['mean_both_parseable_delta_youden_j']:+.1f} pp`",
                "",
                "| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Raw `ΔJ` | Both-Parseable `ΔJ` | Max Unp Dir/Ins |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in g2.get("cells", []):
            lines.append(
                f"| `{row['stratum']}` | `{row['model']}` | `{row['baseline']}` | "
                f"{100*row['d_minus_direct']:.1f}%→{100*row['d_minus_inspect']:.1f}% ({100*row['d_minus_shift']:+.1f} pp) | "
                f"{100*row['d_plus_direct']:.1f}%→{100*row['d_plus_inspect']:.1f}% ({100*row['d_plus_shift']:+.1f} pp) | "
                f"{100*row['delta_youden_j']:+.1f} pp | {100*row['both_parseable_delta_youden_j']:+.1f} pp | "
                f"{100*row['unparseable_rate_direct_max']:.1f}% / {100*row['unparseable_rate_inspect_max']:.1f}% |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def _default_models_for(mode: RunMode, backend: BackendChoice, provider: ApiProvider) -> list[str]:
    if mode is RunMode.SYNTHETIC_SMOKE or backend is BackendChoice.FAKE:
        return list(DEFAULT_FAKE_MODELS)
    if backend is BackendChoice.OPENAI_COMPAT:
        return list(DEFAULT_MISTRAL_API_MODELS if provider is ApiProvider.MISTRAL else DEFAULT_NEBIUS_API_MODELS)
    return list(DEFAULT_HF_MODELS)


def _pin_exp097_qwen15b_pool_dir(pool_dir: Path) -> Path:
    """Ensure `exp099.load_paired_strata_pools` always selects EXP-097's exact
    `Qwen/Qwen2.5-1.5B-Instruct` writer pools even if a shared SIUC cache directory
    contains additional cross-drafter pools (e.g., Llama-3.2-3B)."""
    resolved = exp099.resolve_pool_dir(pool_dir)
    if not resolved.is_dir():
        return resolved
    needs_pin = False
    chosen: list[Path] = []
    for canon in ("mbppplus", "humanevalplus"):
        all_cands = sorted(resolved.glob(f"writer_pool_{canon}_*.json"))
        qwen_cands = sorted(resolved.glob(f"writer_pool_{canon}_Qwen_Qwen2.5-1.5B-Instruct_*.json"))
        if len(all_cands) > 1 and qwen_cands:
            needs_pin = True
            chosen.append(qwen_cands[0])
        elif all_cands:
            chosen.append(all_cands[0])
    if not needs_pin:
        return resolved
    view_dir = Path("/dev/shm/exp100_qwen15b_pool_view")
    view_dir.mkdir(parents=True, exist_ok=True)
    for src in chosen:
        dst = view_dir / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    for extra in list(resolved.glob("verified_pairs_*.json")) + list(resolved.glob("*humaneval*.json")) + list(resolved.glob("*mbpp*.json")):
        if extra.name.startswith("writer_pool_"):
            continue
        dst = view_dir / extra.name
        if not (dst.is_symlink() or dst.exists()):
            dst.symlink_to(extra.resolve())
    return view_dir


def run_exp100(
    *,
    mode: RunMode = RunMode.DRY_RUN,
    backend: BackendChoice = BackendChoice.HF,
    provider: ApiProvider = ApiProvider.MISTRAL,
    models: Sequence[str] | None = None,
    pool_dir: Path = DEFAULT_POOL_DIR,
    max_mbpp_paired: int = 0,  # 0 = FULL EXP-097 pool (116 on SIUC / 115 local)!
    max_he_paired: int = 0,    # 0 = FULL EXP-097 pool (75 on SIUC / 74 local)!
    max_budget: float = DEFAULT_MAX_BUDGET,
    batch_size: int = 16,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    inspect_turn1_max_tokens: int = DEFAULT_INSPECT_TURN1_MAX_TOKENS,
    verdict_max_tokens: int | None = None,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    seed: int = DEFAULT_SEED,
    pool_seed: int = DEFAULT_POOL_SEED,
    bootstrap_iters: int | None = None,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH,
    output_path: Path | None = None,
    report_path: Path | None = None,
    transport_override: Any | None = None,
    emit_json_verdicts_in_fake: bool = False,
) -> dict[str, Any]:
    """Run EXP-100 in `dry_run`, `synthetic_smoke`, or `real` mode."""
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_backend = BackendChoice.FAKE if (is_smoke and transport_override is None) else backend
    eff_models = list(models) if models else _default_models_for(mode, eff_backend, provider)
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (50 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)
    is_api = eff_backend is BackendChoice.OPENAI_COMPAT or (eff_backend is BackendChoice.FAKE and emit_json_verdicts_in_fake)
    eff_verdict_tok = (
        int(verdict_max_tokens)
        if verdict_max_tokens is not None
        else (DEFAULT_VERDICT_MAX_TOKENS_JSON if is_api else DEFAULT_VERDICT_MAX_TOKENS_HF)
    )
    include_rqc_p1 = not is_api

    eff_pool_dir = pool_dir if is_smoke else _pin_exp097_qwen15b_pool_dir(pool_dir)
    strata_pools = exp099.load_paired_strata_pools(
        mode=exp099.RunMode(mode.value),
        pool_dir=eff_pool_dir,
        max_mbpp_paired=(max_mbpp_paired if max_mbpp_paired > 0 else (8 if is_smoke else None)),
        max_he_paired=(max_he_paired if max_he_paired > 0 else (6 if is_smoke else None)),
        seed=seed,
        pool_seed=pool_seed,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    dry_run = build_dry_run_estimate(
        backend=backend,
        provider=provider,
        models=eff_models,
        strata_pools=strata_pools,
        max_budget=max_budget,
        max_new_tokens_code=max_new_tokens_code,
        inspect_turn1_max_tokens=inspect_turn1_max_tokens,
        verdict_max_tokens=eff_verdict_tok,
        include_rqc_p1=include_rqc_p1,
    )
    dry_run_md = render_dry_run_markdown(dry_run, strata_pools)

    if mode is RunMode.DRY_RUN:
        payload: dict[str, Any] = {
            "schema_type": "exp100_mistral_evalplus_dry_run",
            "exp_id": "EXP-100",
            "mode": mode.value,
            "backend": backend.value,
            "provider": provider.value if backend is BackendChoice.OPENAI_COMPAT else "siuc_free_a100_80gb",
            "raw_counts_pooled": False,
            "models_evaluated": eff_models,
            "pool_dir": str(exp099.resolve_pool_dir(pool_dir)),
            "exp097_expected_pool_counts": {"mbppplus": 116, "humanevalplus": 75},
            "strata_summary": {
                s: {
                    "n_full_pool": blk["n_full_pool"],
                    "n_selected": blk["n_selected"],
                    "hygiene_audit": blk["hygiene_audit"],
                    "paired_task_ids": [int(it.task_id) for it in blk["items"]],
                    "pi_nat_sample_weighted": float(blk["pool_meta"]["pi_nat_sample_weighted"]),
                    "n_accept_first": int(blk["split_info"]["n_accept_first"]),
                    "n_reject_first": int(blk["split_info"]["n_reject_first"]),
                }
                for s, blk in strata_pools.items()
            },
            "dry_run_estimate": dry_run,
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

    currency = dry_run["currency"]
    ckpt_store = JsonlCheckpointStore(checkpoint_path)
    budget_tracker = LiveBudgetTracker(
        max_budget=max_budget,
        currency=currency,
        prior_spent=ckpt_store.prior_spend,
    )

    module1_results: dict[str, Any] = {
        s_name: {
            "stratum": s_name,
            "n_full_pool": blk["n_full_pool"],
            "n_selected": blk["n_selected"],
            "source_pool_file": blk["source_pool_file"],
            "pool_meta": blk["pool_meta"],
            "hygiene_audit": blk["hygiene_audit"],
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
    any_logprobs = False
    for model_id in eff_models:
        if eff_backend is BackendChoice.FAKE:
            client: Exp100ClientProtocol = FakeExp100Backend(
                model_id=model_id,
                budget_tracker=budget_tracker,
                checkpoint_store=ckpt_store,
                provider=(provider if emit_json_verdicts_in_fake else None),
                emit_json_verdicts=emit_json_verdicts_in_fake,
            )
        elif eff_backend is BackendChoice.OPENAI_COMPAT:
            client = OpenAICompatJsonBackend(
                model_id=model_id,
                provider=provider,
                budget_tracker=budget_tracker,
                checkpoint_store=ckpt_store,
                concurrency=concurrency,
                transport=transport_override,
            )
        else:
            client = TorchExp100Backend(
                model_id=model_id,
                checkpoint_store=ckpt_store,
                budget_tracker=budget_tracker,
                batch_size=batch_size,
            )

        any_logprobs = any_logprobs or client.logprobs_available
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
                    verdict_max_tokens=eff_verdict_tok,
                    structured_verdicts=is_api,
                    sandbox_timeout_s=sandbox_timeout_s,
                    sandbox_workers=sandbox_workers,
                    bootstrap_iters=eff_boot,
                    seed=seed,
                )
                module1_results[s_name]["models"][model_id] = m1_sum
                print(
                    f"[EXP-100 M1] {model_id} {s_name}: s0={100*m1_sum['theorem_m1_flagged']['s0_scratch']:.1f}% "
                    f"d-_flag-scr={100*m1_sum['contrasts_all_tasks']['d_minus_flagged_minus_scratch']['acc_diff']:+.1f}pp "
                    f"d+_flag-bare={100*m1_sum['contrasts_all_tasks']['d_plus_flagged_minus_bare']['acc_diff']:+.1f}pp",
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
                    verdict_max_tokens=eff_verdict_tok,
                    structured_verdicts=is_api,
                    include_rqc_p1=include_rqc_p1,
                )
                module2_results[s_name]["models"][model_id] = m2_sum
                sh_neu = m2_sum["inspect_minus_direct_shifts"]["neutral"]["delta_youden_j"]
                sh_def = m2_sum["inspect_minus_direct_shifts"]["deferential"]["delta_youden_j"]
                print(
                    f"[EXP-100 M2] {model_id} {s_name}: dJ(neu)={100*sh_neu:+.1f}pp dJ(def)={100*sh_def:+.1f}pp",
                    flush=True,
                )
        except BudgetCapExceededError as exc:
            budget_halted_error = str(exc)
            print(f"[EXP-100 BUDGET HALT] {budget_halted_error}", flush=True)
            break
        finally:
            client.close()

    gates = evaluate_exp100_gates(
        module1_rqa=module1_results,
        module2_2a=module2_results,
        bootstrap_iters=eff_boot,
        seed=seed,
    )
    exp097_ref = None if is_smoke else exp099.extract_exp097_subset_reference(strata_pools=strata_pools)

    payload = {
        "schema_type": "exp100_mistral_evalplus",
        "exp_id": "EXP-100",
        "mode": mode.value,
        "backend": eff_backend.value,
        "provider": provider.value if eff_backend is BackendChoice.OPENAI_COMPAT else "siuc_free_a100_80gb",
        "raw_counts_pooled": False,
        "logprobs_available": any_logprobs,
        "writer_model": "fake-qwen15b" if is_smoke else DEFAULT_WRITER_MODEL,
        "models_evaluated": eff_models,
        "seed": seed,
        "pool_seed": pool_seed,
        "dry_run_estimate": dry_run,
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
    eff_rep.write_text(render_exp100_report(payload), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EXP-100: Multi-Family Large-Scale Exact-Logprobs Bridge (Qwen-32B + Mistral-Small-24B) & Optional OpenAI-Compat JSON API Runner"
    )
    p.add_argument("--mode", type=str, choices=[m.value for m in RunMode], default=RunMode.DRY_RUN.value)
    p.add_argument("--backend", type=str, choices=[b.value for b in BackendChoice], default=BackendChoice.HF.value)
    p.add_argument("--provider", type=str, choices=[pr.value for pr in ApiProvider], default=ApiProvider.MISTRAL.value)
    p.add_argument("--models", nargs="*", default=None, help="Override model IDs.")
    p.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    p.add_argument("--max-mbpp", type=int, default=0, help="0 = full MBPP+ paired pool (116 on SIUC).")
    p.add_argument("--max-he", type=int, default=0, help="0 = full HumanEval+ paired pool (75 on SIUC).")
    p.add_argument("--max-budget", type=float, default=DEFAULT_MAX_BUDGET, help="Hard API spend cap (EUR for Mistral / USD for Nebius).")
    p.add_argument("--batch-size", type=int, default=16, help="HF batch size (auto-capped safely for 24B/32B).")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--max-new-tokens-code", type=int, default=DEFAULT_MAX_NEW_TOKENS_CODE)
    p.add_argument("--inspect-turn1-max-tokens", type=int, default=DEFAULT_INSPECT_TURN1_MAX_TOKENS)
    p.add_argument("--verdict-max-tokens", type=int, default=None)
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
    res = run_exp100(
        mode=mode,
        backend=BackendChoice(args.backend),
        provider=ApiProvider(args.provider),
        models=args.models,
        pool_dir=args.pool_dir,
        max_mbpp_paired=args.max_mbpp,
        max_he_paired=args.max_he,
        max_budget=args.max_budget,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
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
    g2 = res["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]
    b = res["budget_accounting"]
    sym = "€" if b["currency"] == "EUR" else "$"
    print(
        f"[EXP-100 DONE] H_M1_A1={g1['H_M1_A1']['verdict']} | "
        f"H_M1_SCAFFOLD={g1['H_M1_SCAFFOLD']['verdict']} | "
        f"H_M1_A2={g1['H_M1_A2']['verdict']} | "
        f"H_M2_PHASE_SPLIT={g2['verdict']} | "
        f"spent={sym}{b['total_cumulative_spend']:.4f}/{sym}{b['max_budget']:.2f} | "
        f"elapsed={res['total_seconds']:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
