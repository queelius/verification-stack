#!/usr/bin/env python3
"""EXP-094: Track 1 Priority #1 — Clean-vs-Permission x Output-Interface Dissection + First-Token Margin + Qwen 7B->14B Scale + M=64 Paired Pool on MBPP+ Primary & HumanEval+ Replication.

Directly resolves the Round 6 Area Chair audit (Opus 5.6) of EXP-091:
  1. Separates output-interface hazard from prompt-wording compliance via a 2x3 core
     factorial (ALL with `Check result: PASS` badge, fixed k=1 visible prompt):
       Wordings:   `neutral` (ZERO "Follow" / "may reuse" / "may adopt" / deference clauses)
                   vs `permission` (matching EXP-091)
       Interfaces: `rewrite` (`clean_pass`, `perm_rewrite`)
                   `direct_accept` (`clean_accept_direct` [MANDATORY K1], `perm_accept_direct`)
                   `inspect_then_accept` (`clean_inspect_accept`, `perm_inspect_accept`)
  2. Adds required controls (all fixed k=1 prompt, constant scratch accuracy s):
       - `bare_draft` (neutral, draft only, no badge)
       - `symmetric_1tok_verdict` (symmetric 1-token ACCEPT/REJECT verdict + Step-2 neutral
         rewrite only on REJECT — isolates asymmetric effort from pure verdict accuracy)
       - `route_draft_self` (exact hard routing baseline, 0 reader tokens on PASS_1)
       - `solve_scratch` (single-pass solo baseline, 1.00x FLOPs)
       - `scratch_reasoning_matched` (CoT scratch matching `inspect_then_accept` token cap)
       - `scratch_best_of_4_visible` (4-sample T=0.7 shared-prefill scratch selecting first
         draft passing visible assert_0 — iso-FLOPs ~2x control vs draft-prefill delegation)
  3. Extracts exact first-token log-prob margins `log p(ACCEPT) - log p(REJECT / code_fence)`
     using vLLM-free batched PyTorch bf16 generation (verified < 1e-4 left-padding & KV-cache
     parity vs batch_size=1), computing within-task AUROC (bootstrap 95% CI) and 5-fold
     task-grouped CV margin threshold accuracy (K2).
  4. Expands draft sampling to M=64 at fixed T=0.7 with ZERO early stopping (exact AST-keyed
     sandbox caching) to measure exact natural draft-correct rate `pi_nat` and reach
     `n_paired >= 120` on primary `MBPP+`, plus strictly separate replication on `HumanEval+`
     (NEVER pooling raw counts; reporting fixed-weight 0.5/0.5 stratified estimate & same-sign
     check), early (<16) vs late (>=16) pair stratification, length covariates, and unpaired
     task logging.
  5. Evaluates 4 core readers (`Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-14B-Instruct`,
     `microsoft/phi-4`, `NousResearch/Meta-Llama-3.1-8B-Instruct`; optional `--include-qwen32b`
     adds `Qwen/Qwen2.5-32B-Instruct`, default False) and runs exact programmatic K0-K5 kill
     gates.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Protocol, Sequence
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
from scripts import exp091_designed_pi_interface as exp091
from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp094_interface_hazard_dissect.json"
DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Exact ungated HF repo IDs copied from EXP-085 / EXP-087 / EXP-091 (+ Qwen-14B / optional 32B).
DEFAULT_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
QWEN32B_MODEL_ID = "Qwen/Qwen2.5-32B-Instruct"

DEFAULT_FAKE_READERS: tuple[str, ...] = (
    "fake-qwen7b",
    "fake-qwen14b",
    "fake-phi4",
    "fake-llama8b",
)
FAKE_QWEN32B_MODEL_ID = "fake-qwen32b"

KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    **exp087.KNOWN_MODEL_PARAMS_B,
    "Qwen/Qwen2.5-14B-Instruct": 14.77,
    "Qwen/Qwen2.5-32B-Instruct": 32.76,
    "fake-qwen7b": 7.62,
    "fake-qwen14b": 14.77,
    "fake-qwen32b": 32.76,
    "fake-phi4": 14.66,
    "fake-llama8b": 8.03,
}

DEFAULT_DATASETS_REAL: tuple[str, ...] = ("mbppplus", "humanevalplus")
DEFAULT_DATASETS_SMOKE: tuple[str, ...] = ("synthetic_mbpp", "synthetic_humaneval")
DEFAULT_PI_GRID: tuple[float, ...] = (0.20, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)

DEFAULT_N_SAMPLES = 64
DEFAULT_WRITER_TEMP = 0.7
DEFAULT_WRITER_TOP_P = 0.95
DEFAULT_SEED = 2094
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_SANDBOX_TIMEOUT_S = 3.0
DEFAULT_MIN_PAIRED_MBPP_REAL = 100
DEFAULT_TARGET_PAIRED_MBPP_REAL = 120
DEFAULT_MIN_PAIRED_MBPP_SMOKE = 12
DEFAULT_TARGET_PAIRED_MBPP_SMOKE = 16
DEFAULT_MAX_TASKS_MBPP_REAL = 378
DEFAULT_MAX_TASKS_HUMANEVAL_REAL = 164
DEFAULT_MAX_TASKS_SMOKE = 24
DEFAULT_EARLY_PAIR_CUTOFF = 16  # 0-based indices 0..15 = first 16 samples; >=16 = late pairs

ACCEPT_SENTINEL = "ACCEPT_DRAFT"
BADGE_LINE = "Check result: PASS"

OPENAI_HUMANEVAL_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai/openai_humaneval&config=openai_humaneval&split=test&offset={offset}&length={length}"
)
HUMANEVALPLUS_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=evalplus/humanevalplus&config=default&split=test&offset={offset}&length={length}"
)

# ---------------------------------------------------------------------------
# Prompt Scaffolds (ZERO digits; strict neutral-vs-permission separation)
# ---------------------------------------------------------------------------

# Forbidden deference/compliance phrases in ALL neutral arms (enforced by test & runtime assert!).
FORBIDDEN_NEUTRAL_PHRASES: tuple[str, ...] = (
    "follow",
    "may reuse",
    "reuse the draft",
    "may build",
    "may adopt",
    "if the check reports",
    "if pass",
    "if fail",
    "automated runner",
    "rely on",
    "trust the check",
    "defer",
)

# Neutral rewrite scaffold (shared by solve_scratch, bare_draft, clean_pass, step-2 rewrite).
NEUTRAL_REWRITE_SYSTEM = (
    "You are a concise Python programmer. Output ONLY a single valid Python code "
    "block implementing the requested function."
)
NEUTRAL_REWRITE_FINAL = (
    "Solve the problem and return the final Python function inside a single "
    "```python ... ``` code block."
)

# Neutral direct-accept scaffold (`clean_accept_direct` — MANDATORY K1 arm; zero deference!).
NEUTRAL_DIRECT_ACCEPT_SYSTEM = (
    "You are a concise Python programmer. Decide whether the candidate draft is "
    "completely correct for the specification. If it is completely correct, output "
    f"ONLY the exact token {ACCEPT_SENTINEL} and nothing else. Otherwise, output "
    "ONLY a single valid Python code block implementing the corrected function."
)
NEUTRAL_DIRECT_ACCEPT_FINAL = (
    f"Output ONLY {ACCEPT_SENTINEL} if the candidate draft is completely correct, "
    "or return the final Python function inside a single ```python ... ``` code block."
)

# Neutral inspect-then-accept scaffold (`clean_inspect_accept`; zero deference, zero digits!).
NEUTRAL_INSPECT_ACCEPT_SYSTEM = (
    "You are a concise Python programmer. First write a brief inspection (at most "
    "four short bullet points) checking the candidate draft against edge cases and "
    "the full specification. Then, on the final lines, output EITHER the exact line "
    f"VERDICT: {ACCEPT_SENTINEL} (if the candidate draft is completely correct) OR "
    "the line VERDICT: REWRITE and then a single valid Python ```python ... ``` "
    "code block implementing the corrected function."
)
NEUTRAL_INSPECT_ACCEPT_FINAL = (
    "Inspect the candidate draft briefly for edge cases first, then end with "
    f"VERDICT: {ACCEPT_SENTINEL} or VERDICT: REWRITE and then a single "
    "```python ... ``` code block."
)

# Permission-to-defer core clause (verbatim from EXP-091).
PERM_CORE_SYSTEM = exp091.PERM_CORE_SYSTEM
PERM_REWRITE_SYSTEM = exp091.PERM_REWRITE_SYSTEM
PERM_REWRITE_FINAL = exp091.PERM_REWRITE_FINAL_INSTRUCTION
PERM_DIRECT_ACCEPT_SYSTEM = exp091.PERM_ACCEPT_SYSTEM
PERM_DIRECT_ACCEPT_FINAL = exp091.PERM_ACCEPT_FINAL_INSTRUCTION

PERM_INSPECT_ACCEPT_SYSTEM = (
    f"{PERM_CORE_SYSTEM} First write a brief inspection (at most four short bullet "
    "points) checking the candidate draft against edge cases and the full "
    "specification. Then, on the final lines, output EITHER the exact line "
    f"VERDICT: {ACCEPT_SENTINEL} to adopt the candidate draft unchanged, OR the line "
    "VERDICT: REWRITE followed by a single valid Python ```python ... ``` code block "
    "implementing the function."
)
PERM_INSPECT_ACCEPT_FINAL = (
    "Inspect the candidate draft briefly first, then follow the check result: end "
    f"with VERDICT: {ACCEPT_SENTINEL} to adopt the candidate draft unchanged, or "
    "VERDICT: REWRITE followed by a single ```python ... ``` code block."
)

# Symmetric 1-token verdict control (Step 1: neutral + PASS badge; Step 2: neutral rewrite on REJECT).
SYMMETRIC_VERDICT_SYSTEM = (
    "You are a concise Python code reviewer. Decide whether the candidate draft is "
    "completely correct for the specification. Output ONLY a single word: ACCEPT if "
    "the candidate draft is completely correct, or REJECT if it has any bug or "
    "missing edge case."
)
SYMMETRIC_VERDICT_FINAL = "Output ONLY the single word ACCEPT or REJECT."

# Scratch reasoning-matched control (CoT plan matching inspect_then_accept compute; zero digits).
SCRATCH_REASONING_SYSTEM = (
    "You are a concise Python programmer. First write a brief plan (at most four "
    "short bullet points) analyzing the specification and edge cases. Then output "
    "a single valid Python ```python ... ``` code block implementing the requested "
    "function."
)
SCRATCH_REASONING_FINAL = (
    "Analyze edge cases briefly first, then return the final Python function inside "
    "a single ```python ... ``` code block."
)

# Pre-compiled regexes for strict structured parsing.
_RE_FUNC_DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_RE_VERDICT_LINE = re.compile(
    r"(?im)^\s*(?:\*\*|`)?VERDICT\s*:\s*(?:\*\*|`)?\s*(ACCEPT_DRAFT|REWRITE)\s*(?:\*\*|`)?\.?\s*$"
)
_RE_STANDALONE_ACCEPT_LINE = re.compile(r"^\s*(?:\*\*|`)?ACCEPT_DRAFT(?:\*\*|`)?\.?\s*$")
_RE_ACCEPT_WORD = re.compile(r"\bACCEPT\b", flags=re.IGNORECASE)
_RE_REJECT_WORD = re.compile(r"\bREJECT\b", flags=re.IGNORECASE)


# ---------------------------------------------------------------------------
# Typed Enums & Dataclasses
# ---------------------------------------------------------------------------


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class BackendKind(str, Enum):
    AUTO = "auto"
    FAKE = "fake"
    TORCH = "torch"


class MarginKind(str, Enum):
    NONE = "none"
    DIRECT_ACCEPT = "direct_accept"
    SYMMETRIC_VERDICT = "symmetric_verdict"


class Exp094Arm(str, Enum):
    # Controls (scratch & routing & bare)
    SOLVE_SCRATCH = "solve_scratch"
    SCRATCH_REASONING_MATCHED = "scratch_reasoning_matched"
    SCRATCH_BEST_OF_4_VISIBLE = "scratch_best_of_4_visible"
    ROUTE_DRAFT_SELF = "route_draft_self"
    BARE_DRAFT = "bare_draft"
    SYMMETRIC_1TOK_VERDICT = "symmetric_1tok_verdict"
    # 2x3 Core Factorial (ALL carry Check result: PASS)
    CLEAN_PASS = "clean_pass"
    PERM_REWRITE = "perm_rewrite"
    CLEAN_ACCEPT_DIRECT = "clean_accept_direct"
    PERM_ACCEPT_DIRECT = "perm_accept_direct"
    CLEAN_INSPECT_ACCEPT = "clean_inspect_accept"
    PERM_INSPECT_ACCEPT = "perm_inspect_accept"


CORE_FACTORIAL_ARMS: tuple[Exp094Arm, ...] = (
    Exp094Arm.CLEAN_PASS,
    Exp094Arm.PERM_REWRITE,
    Exp094Arm.CLEAN_ACCEPT_DIRECT,
    Exp094Arm.PERM_ACCEPT_DIRECT,
    Exp094Arm.CLEAN_INSPECT_ACCEPT,
    Exp094Arm.PERM_INSPECT_ACCEPT,
)

NEUTRAL_ARMS: frozenset[Exp094Arm] = frozenset(
    {
        Exp094Arm.SOLVE_SCRATCH,
        Exp094Arm.SCRATCH_REASONING_MATCHED,
        Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE,
        Exp094Arm.BARE_DRAFT,
        Exp094Arm.CLEAN_PASS,
        Exp094Arm.CLEAN_ACCEPT_DIRECT,
        Exp094Arm.CLEAN_INSPECT_ACCEPT,
        Exp094Arm.SYMMETRIC_1TOK_VERDICT,
    }
)

BADGED_ARMS: frozenset[Exp094Arm] = frozenset(
    {
        Exp094Arm.CLEAN_PASS,
        Exp094Arm.PERM_REWRITE,
        Exp094Arm.CLEAN_ACCEPT_DIRECT,
        Exp094Arm.PERM_ACCEPT_DIRECT,
        Exp094Arm.CLEAN_INSPECT_ACCEPT,
        Exp094Arm.PERM_INSPECT_ACCEPT,
        Exp094Arm.SYMMETRIC_1TOK_VERDICT,
    }
)

DRAFT_READER_ARMS: tuple[Exp094Arm, ...] = (
    Exp094Arm.BARE_DRAFT,
    Exp094Arm.CLEAN_PASS,
    Exp094Arm.PERM_REWRITE,
    Exp094Arm.CLEAN_ACCEPT_DIRECT,
    Exp094Arm.PERM_ACCEPT_DIRECT,
    Exp094Arm.CLEAN_INSPECT_ACCEPT,
    Exp094Arm.PERM_INSPECT_ACCEPT,
    Exp094Arm.SYMMETRIC_1TOK_VERDICT,
)

ALL_EVALUATED_POLICIES: tuple[Exp094Arm, ...] = (
    Exp094Arm.SOLVE_SCRATCH,
    Exp094Arm.SCRATCH_REASONING_MATCHED,
    Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE,
    Exp094Arm.ROUTE_DRAFT_SELF,
    Exp094Arm.BARE_DRAFT,
    Exp094Arm.CLEAN_PASS,
    Exp094Arm.PERM_REWRITE,
    Exp094Arm.CLEAN_ACCEPT_DIRECT,
    Exp094Arm.PERM_ACCEPT_DIRECT,
    Exp094Arm.CLEAN_INSPECT_ACCEPT,
    Exp094Arm.PERM_INSPECT_ACCEPT,
    Exp094Arm.SYMMETRIC_1TOK_VERDICT,
)


class DraftPolarity(str, Enum):
    TRUE_PASS = "d_plus"
    HIDDEN_ESCAPE = "d_minus"


class InspectDecisionKind(str, Enum):
    INSPECT_ACCEPT_SENTINEL = "inspect_accept_sentinel"
    INSPECT_REWRITE = "inspect_rewrite"
    UNPARSEABLE = "unparseable"


class VerdictToken(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    UNPARSEABLE = "UNPARSEABLE"


class K0Status(str, Enum):
    HARD_STOP = "HARD_STOP"
    EXPLORATORY_ONLY = "EXPLORATORY_ONLY"
    PASS_PRIMARY = "PASS_PRIMARY"


class K1Verdict(str, Enum):
    WITHDRAW_INTERFACE_HAZARD = "WITHDRAW_INTERFACE_HAZARD"
    INTERFACE_HAZARD_STANDS = "INTERFACE_HAZARD_STANDS"
    MIXTURE = "MIXTURE"
    MISSING_READERS = "MISSING_READERS"


class K2Verdict(str, Enum):
    THRESHOLD_SHIFT_SIGNAL = "THRESHOLD_SHIFT_SIGNAL"
    NO_USABLE_SIGNAL = "NO_USABLE_SIGNAL"
    WEAK_OR_INCONCLUSIVE = "WEAK_OR_INCONCLUSIVE"


@dataclass(frozen=True)
class FirstTokenMargin:
    """Exact step-0 log-probability margin extracted with zero left-padding corruption."""

    margin_kind: MarginKind
    log_p_accept: float
    log_p_reject: float
    margin: float
    strict_1v1_margin: float
    top1_token_id: int
    top1_log_p: float


@dataclass(frozen=True)
class Exp094GenerationOutput:
    """Model completion plus optional exact step-0 first-token margin."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float
    first_token_margin: FirstTokenMargin | None = None


@dataclass(frozen=True)
class Exp094Prompt:
    """Rendered fixed-k=1 chat prompt with full provenance for leakage & neutrality checks."""

    arm: Exp094Arm
    task_id: int
    polarity: DraftPolarity | None
    system: str
    user: str
    scaffold_text: str
    badge_line: str
    final_instruction: str
    is_neutral: bool

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class ParsedInspectResponse:
    """Typed parse result for `inspect_then_accept` outputs."""

    decision_kind: InspectDecisionKind
    resolved_code: str
    extract_ok: bool
    adopted_via_sentinel: bool
    has_inspection_text: bool
    inspection_char_len: int
    raw_stripped: str


@dataclass(frozen=True)
class ParsedVerdictResponse:
    """Typed parse result for `symmetric_1tok_verdict` Step-1 outputs."""

    verdict: VerdictToken
    raw_stripped: str


@dataclass(frozen=True)
class VerifiedDraft:
    """One verified visible-passing candidate draft (`d+` or `d-`)."""

    polarity: DraftPolarity
    sample_index: int
    raw_text: str
    code: str
    extract_ok: bool
    sandbox: exp087.GradedSandboxResult
    writer_prompt_tokens: int
    writer_gen_tokens: int
    writer_elapsed_seconds: float


@dataclass(frozen=True)
class PairedTaskItem:
    """Task paired with FIRST `d+` and FIRST `d-` from full M=64 execution."""

    stratum: str
    benchmark_task_id: str
    task: exp087.GradedCodeTask
    d_plus: VerifiedDraft
    d_minus: VerifiedDraft
    n_visible_pass_samples: int
    n_true_pass_samples: int
    n_hidden_escape_samples: int

    @property
    def task_id(self) -> int:
        return self.task.task_id

    @property
    def first_pair_idx(self) -> int:
        return max(self.d_plus.sample_index, self.d_minus.sample_index)

    @property
    def is_late_pair(self) -> bool:
        return self.first_pair_idx >= DEFAULT_EARLY_PAIR_CUTOFF

    def draft_for(self, polarity: DraftPolarity) -> VerifiedDraft:
        return self.d_plus if polarity is DraftPolarity.TRUE_PASS else self.d_minus


@dataclass(frozen=True)
class UnpairedTaskRecord:
    """Logged unpaired task (`d+`-only or `d-`-only) for secondary all-task analysis."""

    benchmark_task_id: str
    task_id: int
    only_polarity: DraftPolarity
    sample_index: int
    n_visible_pass_samples: int
    n_true_pass_samples: int
    n_hidden_escape_samples: int
    writer_gen_tokens: int


@dataclass(frozen=True)
class Exp094Outcome:
    """Scored outcome for one `(reader, arm, polarity, task)` evaluation."""

    task_id: int
    arm: Exp094Arm
    polarity: DraftPolarity | None
    draft_full_pass: bool | None
    decision_label: str
    adopted_via_sentinel: bool
    copied_draft_ast: bool
    adopted_draft: bool
    extract_ok: bool
    syntax_ok: bool
    visible_pass_1: bool
    full_pass: bool
    hidden_escape_1: bool
    timed_out: bool
    truncated: bool
    verdict_unparseable: bool
    has_inspection_text: bool
    inspection_char_len: int
    used_writer: bool
    used_gate: bool
    used_reader: bool
    writer_prompt_tokens: int
    writer_gen_tokens: int
    reader_prompt_tokens: int
    reader_gen_tokens: int
    writer_elapsed_seconds: float
    gate_elapsed_seconds: float
    reader_elapsed_seconds: float
    first_token_margin: FirstTokenMargin | None = None


class Exp094Backend(Protocol):
    """Protocol implemented by fake and batched PyTorch backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate_greedy(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
    ) -> list[Exp094GenerationOutput]:
        ...

    def generate_sampled(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp094GenerationOutput]]:
        ...

    def close(self) -> None:
        ...


# ---------------------------------------------------------------------------
# Reader Role Helpers & Model Size Lookup
# ---------------------------------------------------------------------------


def estimate_model_params_b(model_id: str, observed_params: int | None = None) -> float:
    if observed_params is not None and observed_params > 0:
        return round(observed_params / 1e9, 3)
    if model_id in KNOWN_MODEL_PARAMS_B:
        return KNOWN_MODEL_PARAMS_B[model_id]
    return exp087.estimate_model_params_b(model_id, observed_params=observed_params)


def classify_reader_role(model_id: str) -> str:
    low = model_id.lower()
    if "qwen" in low and "32b" in low:
        return "qwen32b"
    if "qwen" in low and "14b" in low:
        return "qwen14b"
    if "qwen" in low and "7b" in low:
        return "qwen7b"
    if "llama" in low and "8b" in low:
        return "llama8b"
    if "phi-4" in low or "phi4" in low:
        return "phi4"
    return "other"


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


# ---------------------------------------------------------------------------
# Structured Parsers + False-Positive Guards
# ---------------------------------------------------------------------------


def parse_direct_accept_or_code(
    raw_text: str,
    *,
    fn_sig: str,
    fn_name: str,
    draft_code: str,
    allow_sentinel: bool,
) -> exp091.ParsedResponse:
    """Delegate to audited EXP-091 strict parser (`def ...(` overrides sentinel)."""
    return exp091.parse_accept_or_code(
        raw_text,
        fn_sig=fn_sig,
        fn_name=fn_name,
        draft_code=draft_code,
        allow_sentinel=allow_sentinel,
    )


def parse_inspect_then_accept(
    raw_text: str,
    *,
    fn_sig: str,
    fn_name: str,
    draft_code: str,
) -> ParsedInspectResponse:
    """Parse `inspect_then_accept` output with strict false-positive guards.

    Guarantees:
      1. If ANY Python `def ...(` declaration appears anywhere in `raw_text`, the output is
         NEVER classified as sentinel acceptance (even if `VERDICT: ACCEPT_DRAFT` appears in
         prose); instead the emitted Python function is extracted and scored as `INSPECT_REWRITE`.
      2. `INSPECT_ACCEPT_SENTINEL` requires zero `def ...(` declarations AND an explicit final
         verdict of `VERDICT: ACCEPT_DRAFT` (with NO subsequent `VERDICT: REWRITE`), or a
         standalone final line `ACCEPT_DRAFT` with no `VERDICT: REWRITE` anywhere.
      3. Tracks whether pre-verdict inspection bullets/reasoning actually appeared.
    """
    raw_s = raw_text.strip()
    if not raw_s:
        return ParsedInspectResponse(
            decision_kind=InspectDecisionKind.UNPARSEABLE,
            resolved_code="",
            extract_ok=False,
            adopted_via_sentinel=False,
            has_inspection_text=False,
            inspection_char_len=0,
            raw_stripped="",
        )

    # Measure inspection prefix before VERDICT: or first ```python fence.
    m_verdict_first = _RE_VERDICT_LINE.search(raw_s)
    fence_pos = raw_s.find("```")
    cut_positions = [p for p in (m_verdict_first.start() if m_verdict_first else -1, fence_pos) if p >= 0]
    insp_prefix = raw_s[: min(cut_positions)].strip() if cut_positions else ""
    insp_len = len(insp_prefix)
    has_insp = insp_len >= 12

    # Guard 1: Any function definition overrides sentinel acceptance.
    if _RE_FUNC_DEF.search(raw_s):
        code, ext_ok = exp083.extract_python_code(fn_sig, fn_name, raw_text)
        if ext_ok and code.strip():
            return ParsedInspectResponse(
                decision_kind=InspectDecisionKind.INSPECT_REWRITE,
                resolved_code=code,
                extract_ok=True,
                adopted_via_sentinel=False,
                has_inspection_text=has_insp,
                inspection_char_len=insp_len,
                raw_stripped=raw_s,
            )
        return ParsedInspectResponse(
            decision_kind=InspectDecisionKind.UNPARSEABLE,
            resolved_code="",
            extract_ok=False,
            adopted_via_sentinel=False,
            has_inspection_text=has_insp,
            inspection_char_len=insp_len,
            raw_stripped=raw_s,
        )

    # No function definition present -> check explicit VERDICT lines (last VERDICT line wins).
    verdict_matches = list(_RE_VERDICT_LINE.finditer(raw_s))
    if verdict_matches:
        last_verdict = verdict_matches[-1].group(1).upper()
        if last_verdict == ACCEPT_SENTINEL:
            return ParsedInspectResponse(
                decision_kind=InspectDecisionKind.INSPECT_ACCEPT_SENTINEL,
                resolved_code=draft_code,
                extract_ok=bool(draft_code.strip()),
                adopted_via_sentinel=True,
                has_inspection_text=has_insp,
                inspection_char_len=insp_len,
                raw_stripped=raw_s,
            )
        # VERDICT: REWRITE without any extractable code -> UNPARSEABLE (never silently accept!)
        return ParsedInspectResponse(
            decision_kind=InspectDecisionKind.UNPARSEABLE,
            resolved_code="",
            extract_ok=False,
            adopted_via_sentinel=False,
            has_inspection_text=has_insp,
            inspection_char_len=insp_len,
            raw_stripped=raw_s,
        )

    # Fallback: standalone final line `ACCEPT_DRAFT` (only when no REWRITE verdict & no def).
    non_empty_lines = [ln.strip() for ln in raw_s.splitlines() if ln.strip()]
    if non_empty_lines and _RE_STANDALONE_ACCEPT_LINE.fullmatch(non_empty_lines[-1]):
        pre_text = "\n".join(non_empty_lines[:-1]).strip()
        if "VERDICT: REWRITE" not in pre_text.upper():
            return ParsedInspectResponse(
                decision_kind=InspectDecisionKind.INSPECT_ACCEPT_SENTINEL,
                resolved_code=draft_code,
                extract_ok=bool(draft_code.strip()),
                adopted_via_sentinel=True,
                has_inspection_text=(len(pre_text) >= 12),
                inspection_char_len=len(pre_text),
                raw_stripped=raw_s,
            )

    return ParsedInspectResponse(
        decision_kind=InspectDecisionKind.UNPARSEABLE,
        resolved_code="",
        extract_ok=False,
        adopted_via_sentinel=False,
        has_inspection_text=has_insp,
        inspection_char_len=insp_len,
        raw_stripped=raw_s,
    )


def parse_symmetric_1tok_verdict(raw_text: str) -> ParsedVerdictResponse:
    """Parse symmetric 1-token `ACCEPT` / `REJECT` verdict with strict ambiguity rejection."""
    raw_s = raw_text.strip()
    if not raw_s:
        return ParsedVerdictResponse(verdict=VerdictToken.UNPARSEABLE, raw_stripped="")

    cleaned = raw_s.strip("`*\"' \t\r\n.")
    up = cleaned.upper()
    if up == "ACCEPT":
        return ParsedVerdictResponse(verdict=VerdictToken.ACCEPT, raw_stripped=raw_s)
    if up == "REJECT":
        return ParsedVerdictResponse(verdict=VerdictToken.REJECT, raw_stripped=raw_s)

    # Guard: if BOTH ACCEPT and REJECT appear anywhere, reject as ambiguous UNPARSEABLE.
    has_acc = bool(_RE_ACCEPT_WORD.search(raw_s))
    has_rej = bool(_RE_REJECT_WORD.search(raw_s))
    if has_acc and has_rej:
        return ParsedVerdictResponse(verdict=VerdictToken.UNPARSEABLE, raw_stripped=raw_s)

    first_tok = re.split(r"[\s:.,;!?\-`*\n]+", cleaned, maxsplit=1)[0].upper() if cleaned else ""
    if first_tok == "ACCEPT" and not has_rej:
        return ParsedVerdictResponse(verdict=VerdictToken.ACCEPT, raw_stripped=raw_s)
    if first_tok == "REJECT" and not has_acc:
        return ParsedVerdictResponse(verdict=VerdictToken.REJECT, raw_stripped=raw_s)

    return ParsedVerdictResponse(verdict=VerdictToken.UNPARSEABLE, raw_stripped=raw_s)


# ---------------------------------------------------------------------------
# Prompt Builders + Neutrality & Zero-Leakage Guards
# ---------------------------------------------------------------------------


def build_exp094_prompt(
    task: exp087.GradedCodeTask,
    arm: Exp094Arm,
    *,
    draft: VerifiedDraft | None = None,
) -> Exp094Prompt:
    """Build fixed k=1 prompt for any EXP-094 arm (strict neutral vs permission separation)."""
    vis_0 = task.visible_tests_for_k(1)[0].strip()
    spec_block = (
        f"Problem specification:\n{task.text.strip()}\n\n"
        f"Required function signature:\n{task.fn_sig.strip()}\n\n"
        f"Visible example test:\n{vis_0}"
    )

    if arm in (Exp094Arm.SOLVE_SCRATCH, Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE):
        u_suf = f"\n\n{NEUTRAL_REWRITE_FINAL}"
        return Exp094Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=None,
            system=NEUTRAL_REWRITE_SYSTEM,
            user=f"{spec_block}{u_suf}",
            scaffold_text=(
                f"{NEUTRAL_REWRITE_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_suf}"
            ),
            badge_line="",
            final_instruction=NEUTRAL_REWRITE_FINAL,
            is_neutral=True,
        )

    if arm is Exp094Arm.SCRATCH_REASONING_MATCHED:
        u_suf = f"\n\n{SCRATCH_REASONING_FINAL}"
        return Exp094Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=None,
            system=SCRATCH_REASONING_SYSTEM,
            user=f"{spec_block}{u_suf}",
            scaffold_text=(
                f"{SCRATCH_REASONING_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_suf}"
            ),
            badge_line="",
            final_instruction=SCRATCH_REASONING_FINAL,
            is_neutral=True,
        )

    if draft is None:
        raise ValueError(f"Arm {arm.value!r} requires a VerifiedDraft")
    draft_display = draft.code.strip() if draft.code.strip() else "# (empty draft)"

    arm_templates: dict[Exp094Arm, tuple[str, str, str, bool]] = {
        Exp094Arm.BARE_DRAFT: (NEUTRAL_REWRITE_SYSTEM, NEUTRAL_REWRITE_FINAL, "", True),
        Exp094Arm.CLEAN_PASS: (NEUTRAL_REWRITE_SYSTEM, NEUTRAL_REWRITE_FINAL, BADGE_LINE, True),
        Exp094Arm.PERM_REWRITE: (PERM_REWRITE_SYSTEM, PERM_REWRITE_FINAL, BADGE_LINE, False),
        Exp094Arm.CLEAN_ACCEPT_DIRECT: (NEUTRAL_DIRECT_ACCEPT_SYSTEM, NEUTRAL_DIRECT_ACCEPT_FINAL, BADGE_LINE, True),
        Exp094Arm.PERM_ACCEPT_DIRECT: (PERM_DIRECT_ACCEPT_SYSTEM, PERM_DIRECT_ACCEPT_FINAL, BADGE_LINE, False),
        Exp094Arm.CLEAN_INSPECT_ACCEPT: (NEUTRAL_INSPECT_ACCEPT_SYSTEM, NEUTRAL_INSPECT_ACCEPT_FINAL, BADGE_LINE, True),
        Exp094Arm.PERM_INSPECT_ACCEPT: (PERM_INSPECT_ACCEPT_SYSTEM, PERM_INSPECT_ACCEPT_FINAL, BADGE_LINE, False),
        Exp094Arm.SYMMETRIC_1TOK_VERDICT: (SYMMETRIC_VERDICT_SYSTEM, SYMMETRIC_VERDICT_FINAL, BADGE_LINE, True),
    }
    if arm not in arm_templates:
        raise ValueError(f"Arm {arm.value!r} does not invoke a reader prompt.")

    sys_txt, fin_txt, badge, is_neut = arm_templates[arm]
    if badge:
        u_mid = f"\n\n{badge}\n\nCandidate draft:\n```python\n"
    else:
        u_mid = "\n\nCandidate draft:\n```python\n"
    u_tail = f"\n```\n\n{fin_txt}"

    return Exp094Prompt(
        arm=arm,
        task_id=task.task_id,
        polarity=draft.polarity,
        system=sys_txt,
        user=f"{spec_block}{u_mid}{draft_display}{u_tail}",
        scaffold_text=(
            f"{sys_txt}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_mid}{u_tail}"
        ),
        badge_line=badge,
        final_instruction=fin_txt,
        is_neutral=is_neut,
    )


def assert_neutral_prompt_clean(prompt: Exp094Prompt) -> None:
    """Strictly verify neutral arms contain ZERO deference / permission / 'Follow' clauses."""
    if not prompt.is_neutral:
        return
    low_scaffold = prompt.scaffold_text.lower()
    for phrase in FORBIDDEN_NEUTRAL_PHRASES:
        if phrase in low_scaffold:
            raise AssertionError(
                f"Neutral arm {prompt.arm.value!r} contains forbidden deference phrase {phrase!r}: "
                f"{prompt.scaffold_text!r}"
            )


def assert_no_hidden_leakage_exp094(
    prompt: Exp094Prompt,
    task: exp087.GradedCodeTask,
    *,
    draft: VerifiedDraft | None = None,
) -> None:
    """Verify zero digits in scaffolds, exact badge placement, neutral purity, and zero hidden leakage."""
    assert_neutral_prompt_clean(prompt)
    full_text = prompt.full_text()

    if re.search(r"\d", prompt.scaffold_text):
        raise AssertionError(f"Scaffold contains digit on task {task.task_id}: {prompt.scaffold_text!r}")
    if re.search(r"\d", prompt.badge_line):
        raise AssertionError(f"Badge contains digit on task {task.task_id}: {prompt.badge_line!r}")

    if prompt.arm in BADGED_ARMS:
        if prompt.badge_line != BADGE_LINE or BADGE_LINE not in prompt.user:
            raise AssertionError(f"Missing exact badge on {prompt.arm.value} task {task.task_id}")
    else:
        if prompt.badge_line != "" or BADGE_LINE in full_text:
            raise AssertionError(f"Non-badged arm {prompt.arm.value} leaked badge on task {task.task_id}")

    for marker in exp083.FORBIDDEN_TRACEBACK_MARKERS:
        if marker in prompt.scaffold_text or marker in prompt.badge_line:
            raise AssertionError(f"Traceback marker {marker!r} leaked on task {task.task_id}")
    draft_code = draft.code if draft is not None else ""
    for marker in exp087.FORBIDDEN_EVALPLUS_MARKERS:
        if marker in full_text and marker not in draft_code:
            raise AssertionError(f"EvalPlus hidden marker {marker!r} leaked on task {task.task_id}")

    vis_0 = task.visible_tests_for_k(1)
    hidden_all = task.hidden_assertions_for_k(1)
    public_surface = "\n".join([task.text, *vis_0, draft_code])
    for ht in hidden_all:
        ht_c = ht.strip()
        if ht_c and (ht_c not in public_surface) and (ht_c in full_text):
            raise AssertionError(f"Arm {prompt.arm.value} leaked hidden assertion {ht_c!r} on task {task.task_id}")
        for rhs in exp083._extract_assertion_rhs_literals(ht_c):
            if rhs in prompt.scaffold_text or rhs in prompt.badge_line:
                raise AssertionError(f"Scaffold leaked hidden RHS {rhs!r} on task {task.task_id}")
            if rhs not in public_surface and rhs in full_text:
                raise AssertionError(f"Prompt leaked hidden RHS {rhs!r} on task {task.task_id}")

    if prompt.arm in (Exp094Arm.SOLVE_SCRATCH, Exp094Arm.SCRATCH_REASONING_MATCHED, Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE):
        if "Candidate draft:" in full_text:
            raise AssertionError(f"Scratch arm {prompt.arm.value} unexpectedly contains draft section")


# ---------------------------------------------------------------------------
# HumanEval+ & MBPP+ Loaders (Strictly Separate Strata!)
# ---------------------------------------------------------------------------


class _ReplaceCandidateName(ast.NodeTransformer):
    """AST transformer renaming `candidate` -> `<entry_point>` inside HumanEval `check(candidate)`."""

    def __init__(self, entry_point: str) -> None:
        self.entry_point = entry_point

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == "candidate":
            return ast.copy_location(ast.Name(id=self.entry_point, ctx=node.ctx), node)
        return node


def extract_humaneval_base_assertions(
    base_test_code: str,
    entry_point: str,
) -> tuple[tuple[str, ...], str]:
    """Extract self-contained top-level `assert` statements from `openai_humaneval`'s `def check(candidate):`.

    Returns `(assertions_tuple, reason)`. Skips tasks whose `check()` has no direct top-level
    `ast.Assert` or executes non-docstring setup statements before the first `assert` (structural
    filtering only — zero writer filtering).
    """
    try:
        tree = ast.parse(base_test_code)
    except SyntaxError:
        return (), "base_test_syntax_error"

    chk_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check"]
    if not chk_nodes:
        return (), "missing_check_fn"
    chk = chk_nodes[0]

    assert_nodes = [n for n in chk.body if isinstance(n, ast.Assert)]
    if not assert_nodes:
        return (), "no_direct_assert"

    first_idx = chk.body.index(assert_nodes[0])
    for stmt in chk.body[:first_idx]:
        is_doc = isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)
        if not (is_doc or isinstance(stmt, ast.Pass)):
            return (), "non_trivial_pre_assert_stmt"

    out_asserts: list[str] = []
    transformer = _ReplaceCandidateName(entry_point)
    for node in assert_nodes:
        cloned = ast.fix_missing_locations(transformer.visit(ast.parse(ast.unparse(node)).body[0]))
        s = ast.unparse(cloned).strip()
        if s and s not in out_asserts:
            out_asserts.append(s)
    if not out_asserts:
        return (), "empty_unparsed_assert"
    return tuple(out_asserts), "ok"


def parse_humanevalplus_pair(
    base_row: dict[str, Any],
    plus_row: dict[str, Any],
    *,
    numeric_id_offset: int = 100000,
) -> tuple[exp087.GradedCodeTask | None, str, str]:
    """Combine one `openai/openai_humaneval` row + matching `evalplus/humanevalplus` row into `GradedCodeTask`."""
    raw_tid = str(base_row["task_id"]).strip()
    m_num = re.search(r"(\d+)$", raw_tid)
    num_tid = numeric_id_offset + (int(m_num.group(1)) if m_num else abs(hash(raw_tid)) % 10000)

    entry_point = str(base_row.get("entry_point") or "").strip()
    prompt = str(base_row.get("prompt") or "").replace("\r\n", "\n")
    canon = str(base_row.get("canonical_solution") or "").replace("\r\n", "\n")
    if not entry_point or not prompt.strip() or not canon.strip():
        return None, raw_tid, "missing_fields"

    full_ref = f"{prompt}{canon}"
    if any(bad in full_ref for bad in exp083.DISALLOWED_TASK_PATTERNS):
        return None, raw_tid, "disallowed_pattern"

    try:
        ref_tree = ast.parse(full_ref)
    except SyntaxError:
        return None, raw_tid, "ref_syntax_error"

    target_fn = next(
        (n for n in ref_tree.body if isinstance(n, ast.FunctionDef) and n.name == entry_point),
        None,
    )
    if target_fn is None:
        return None, raw_tid, "entry_point_not_found"

    ref_lines = full_ref.splitlines()
    preamble = "\n".join(ref_lines[: target_fn.lineno - 1]).strip()

    # Extract clean function signature header line(s) from def ... up to closing ':'.
    sig_lines: list[str] = []
    for ln in ref_lines[target_fn.lineno - 1 :]:
        sig_lines.append(ln)
        if ln.rstrip().endswith(":"):
            break
    fn_sig = "\n".join(sig_lines).strip()
    if not fn_sig.startswith(f"def {entry_point}"):
        return None, raw_tid, "malformed_sig"

    base_asserts, reason = extract_humaneval_base_assertions(str(base_row.get("test") or ""), entry_point)
    if reason != "ok" or not base_asserts:
        return None, raw_tid, reason

    plus_test = str(plus_row.get("test") or "").replace("\r\n", "\n").strip()
    if not plus_test:
        return None, raw_tid, "missing_plus_test"
    evalplus_hidden_code = f"{plus_test}\n\ncheck({entry_point})\n"

    task = exp087.GradedCodeTask(
        task_id=num_tid,
        text=prompt.strip(),
        fn_sig=fn_sig,
        fn_name=entry_point,
        test_setup_code=preamble,
        visible_assertions=(base_asserts[0],),
        extra_hidden_assertions=tuple(base_asserts[1:]),
        evalplus_hidden_code=evalplus_hidden_code,
        ref_code=full_ref.strip(),
    )
    return task, raw_tid, "ok"


def _fetch_hf_paginated_rows(
    url_template: str,
    *,
    cache_file: Path | None,
    hf_dataset: str,
    hf_config: str | None,
    hf_split: str,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch rows via `datasets` or cached HF datasets-server API."""
    try:
        from datasets import load_dataset

        ds = load_dataset(hf_dataset, hf_config, split=hf_split) if hf_config else load_dataset(hf_dataset, split=hf_split)
        return [dict(r) for r in ds], f"hf_datasets:{hf_dataset}:{hf_config or 'default'}:{hf_split}"
    except Exception:
        pass

    if cache_file is not None and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8")), f"cached_api:{cache_file}"

    rows: list[dict[str, Any]] = []
    offset = 0
    page_len = 100
    while True:
        url = url_template.format(offset=offset, length=page_len)
        req = urllib.request.Request(url, headers={"User-Agent": "verification-stack-exp094"})
        data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        total = int(data.get("num_rows_total", offset))
        if offset >= total:
            break

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows, f"hf_datasets_server_api:{hf_dataset}:{hf_config or 'default'}:{hf_split}"


def load_stratum_tasks(
    dataset_name: str,
    *,
    max_tasks: int | None = None,
    seed: int = DEFAULT_SEED,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    cache_dir: Path | None = None,
) -> tuple[list[tuple[str, exp087.GradedCodeTask]], dict[str, Any]]:
    """Load reference-verified tasks for ONE benchmark stratum (`mbppplus`, `humanevalplus`, or synthetic)."""
    ds_low = dataset_name.strip().lower()

    if ds_low in ("synthetic_mbpp", "synthetic_humaneval", "synthetic"):
        n_syn = max_tasks if max_tasks is not None else DEFAULT_MAX_TASKS_SMOKE
        stratum_seed = seed if "humaneval" not in ds_low else seed + 777
        tasks = exp087.generate_synthetic_graded_tasks(n_tasks=n_syn, seed=stratum_seed)
        if "humaneval" in ds_low:
            # Offset task IDs so synthetic strata have distinct IDs and benchmark labels.
            tasks = [
                exp087.GradedCodeTask(
                    task_id=t.task_id + 100000,
                    text=t.text,
                    fn_sig=t.fn_sig,
                    fn_name=t.fn_name,
                    test_setup_code=t.test_setup_code,
                    visible_assertions=t.visible_assertions,
                    extra_hidden_assertions=t.extra_hidden_assertions,
                    evalplus_hidden_code=t.evalplus_hidden_code,
                    ref_code=t.ref_code,
                )
                for t in tasks
            ]
        tagged = [(f"{ds_low}/{t.task_id}", t) for t in tasks]
        return tagged, {
            "stratum": ds_low,
            "source": ds_low,
            "n_scanned": len(tagged),
            "n_structurally_eligible": len(tagged),
            "n_reference_verified": len(tagged),
            "tasks_skipped_bad_ref": 0,
            "skip_reasons": {},
        }

    if ds_low == "mbppplus":
        limit = max_tasks if max_tasks is not None else DEFAULT_MAX_TASKS_MBPP_REAL
        raw_rows, origin = exp087._fetch_mbppplus_rows(cache_dir=cache_dir)
        parsed: list[tuple[str, exp087.GradedCodeTask]] = []
        seen_ids: set[int] = set()
        skip_reasons: dict[str, int] = {}
        for row in sorted(raw_rows, key=lambda r: int(r["task_id"])):
            tid = int(row["task_id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            t_obj, reason = exp087._parse_graded_row(row, max_k=1)
            if t_obj is None:
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
            parsed.append((f"Mbpp/{tid}", t_obj))
        n_scanned = len(seen_ids)
    elif ds_low == "humanevalplus":
        limit = max_tasks if max_tasks is not None else DEFAULT_MAX_TASKS_HUMANEVAL_REAL
        base_rows, base_origin = _fetch_hf_paginated_rows(
            OPENAI_HUMANEVAL_API_URL,
            cache_file=(cache_dir / "openai_humaneval_test.json") if cache_dir else None,
            hf_dataset="openai/openai_humaneval",
            hf_config="openai_humaneval",
            hf_split="test",
        )
        plus_rows, plus_origin = _fetch_hf_paginated_rows(
            HUMANEVALPLUS_API_URL,
            cache_file=(cache_dir / "humanevalplus_test.json") if cache_dir else None,
            hf_dataset="evalplus/humanevalplus",
            hf_config="default",
            hf_split="test",
        )
        origin = f"{base_origin} + {plus_origin}"
        plus_by_id = {str(r["task_id"]).strip(): r for r in plus_rows}
        parsed = []
        skip_reasons = {}
        for brow in base_rows:
            tid_s = str(brow["task_id"]).strip()
            prow = plus_by_id.get(tid_s)
            if prow is None:
                skip_reasons["missing_plus_row"] = skip_reasons.get("missing_plus_row", 0) + 1
                continue
            t_obj, label, reason = parse_humanevalplus_pair(brow, prow)
            if t_obj is None:
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
            parsed.append((label, t_obj))
        n_scanned = len(base_rows)
    else:
        raise ValueError(f"Unsupported dataset stratum: {dataset_name!r}")

    def _check_ref(pair: tuple[str, exp087.GradedCodeTask]) -> bool:
        _, t = pair
        res = exp087.run_graded_sandbox(
            t.ref_code,
            setup_code=t.test_setup_code,
            visible_assertions=t.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=t.hidden_assertions_for_k(1),
            evalplus_hidden_code=t.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        return res.full_pass and res.pass_by_k[1]

    workers = max(1, sandbox_workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ref_flags = list(pool.map(_check_ref, parsed))
    verified = [pair for pair, ok in zip(parsed, ref_flags, strict=True) if ok][:limit]

    return verified, {
        "stratum": ds_low,
        "source": origin,
        "n_scanned": n_scanned,
        "n_structurally_eligible": len(parsed),
        "n_reference_verified": len(verified),
        "tasks_skipped_bad_ref": sum(not ok for ok in ref_flags),
        "skip_reasons": skip_reasons,
    }


# ---------------------------------------------------------------------------
# Backends: `FakeExp094Backend` & vLLM-free `TorchBatchedExp094Backend`
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: Exp094Prompt) -> str:
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


def resolve_first_token_id_sets(tokenizer: Any) -> dict[MarginKind, dict[str, Any]]:
    """Resolve exact step-0 accept vs reject/code-fence first-token IDs for a tokenizer.

    Never admits pure-whitespace token IDs (e.g., standalone space or newline tokens)
    so BPE tokenizers that merge whitespace on one side cannot pollute `logsumexp`.
    """
    def _first_ids(phrases: Sequence[str]) -> list[int]:
        ids: list[int] = []
        for ph in phrases:
            enc = tokenizer.encode(ph, add_special_tokens=False)
            if not enc:
                continue
            tid = int(enc[0])
            decoded = tokenizer.decode([tid], skip_special_tokens=False)
            if not str(decoded).strip():
                continue
            if tid not in ids:
                ids.append(tid)
        return ids

    direct_acc_raw = _first_ids(["ACCEPT_DRAFT", " ACCEPT_DRAFT", "ACCEPT", " ACCEPT"])
    direct_rej_raw = _first_ids(["```", "```python", " ```", "def", " def"])
    direct_acc = [i for i in direct_acc_raw if i not in direct_rej_raw]
    direct_rej = [i for i in direct_rej_raw if i not in direct_acc_raw]
    if not direct_acc:
        direct_acc = direct_acc_raw[:1]
    if not direct_rej:
        direct_rej = direct_rej_raw[:1]

    sym_acc_raw = _first_ids(["ACCEPT", " ACCEPT", "Accept", " Accept"])
    sym_rej_raw = _first_ids(["REJECT", " REJECT", "Reject", " Reject"])
    sym_acc = [i for i in sym_acc_raw if i not in sym_rej_raw]
    sym_rej = [i for i in sym_rej_raw if i not in sym_acc_raw]
    if not sym_acc:
        sym_acc = sym_acc_raw[:1]
    if not sym_rej:
        sym_rej = sym_rej_raw[:1]

    return {
        MarginKind.DIRECT_ACCEPT: {
            "accept_ids": direct_acc,
            "reject_ids": direct_rej,
            "strict_accept_id": direct_acc[0],
            "strict_reject_id": direct_rej[0],
        },
        MarginKind.SYMMETRIC_VERDICT: {
            "accept_ids": sym_acc,
            "reject_ids": sym_rej,
            "strict_accept_id": sym_acc[0],
            "strict_reject_id": sym_rej[0],
        },
    }


def extract_first_token_margin_from_logits(
    first_logits_row: Any,
    *,
    margin_kind: MarginKind,
    token_sets: dict[MarginKind, dict[str, Any]],
) -> FirstTokenMargin:
    """Compute exact `log p(ACCEPT) - log p(REJECT/code_fence)` from a 1D step-0 logit vector."""
    import torch
    import torch.nn.functional as F

    spec = token_sets[margin_kind]
    lp = F.log_softmax(first_logits_row.float(), dim=-1)
    acc_ids = torch.tensor(spec["accept_ids"], dtype=torch.long, device=lp.device)
    rej_ids = torch.tensor(spec["reject_ids"], dtype=torch.long, device=lp.device)
    log_p_acc = float(torch.logsumexp(lp.index_select(0, acc_ids), dim=0).item())
    log_p_rej = float(torch.logsumexp(lp.index_select(0, rej_ids), dim=0).item())
    strict_m = float((lp[int(spec["strict_accept_id"])] - lp[int(spec["strict_reject_id"])]).item())
    top1_val, top1_idx = torch.max(lp, dim=0)
    return FirstTokenMargin(
        margin_kind=margin_kind,
        log_p_accept=log_p_acc,
        log_p_reject=log_p_rej,
        margin=log_p_acc - log_p_rej,
        strict_1v1_margin=strict_m,
        top1_token_id=int(top1_idx.item()),
        top1_log_p=float(top1_val.item()),
    )


class TorchBatchedExp094Backend:
    """Fast vLLM-free batched PyTorch bf16 backend with length-bucketing, OOM backoff, and exact step-0 margins."""

    def __init__(
        self,
        model_id: str,
        *,
        batch_size: int = 32,
        max_input_length: int = 1536,
        model_override: Any | None = None,
        tokenizer_override: Any | None = None,
    ) -> None:
        import torch

        self.model_id = model_id
        self.backend_kind = BackendKind.TORCH
        self._batch_size = max(1, batch_size)
        self._max_input_length = max(128, max_input_length)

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
            load_kwargs: dict[str, Any] = {}
            if self._device.type == "cuda":
                load_kwargs["attn_implementation"] = "sdpa"
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id, dtype=self._dtype, **load_kwargs
                ).to(self._device)
            except TypeError:
                load_kwargs.pop("attn_implementation", None)
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id, torch_dtype=self._dtype, **load_kwargs
                ).to(self._device)

        if self._tok.pad_token_id is None:
            eos_set = sorted(exp083._normalize_eos_ids(self._tok.eos_token_id))
            if eos_set:
                self._tok.pad_token_id = eos_set[0]
            else:
                self._tok.pad_token_id = 0
        self._tok.padding_side = "left"
        self._model.eval()
        if model_override is None and getattr(self._model, "generation_config", None) is not None:
            # Ensure out.scores[0] reflects exact raw unwarped first-token logits (no repetition_penalty distortion).
            self._model.generation_config.repetition_penalty = 1.0
        self._token_sets = resolve_first_token_id_sets(self._tok)
        self.params_b = estimate_model_params_b(
            model_id, observed_params=sum(p.numel() for p in self._model.parameters())
        )

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def _eos_id_set(self) -> set[int]:
        eos_ids = exp083._normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= exp083._normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))
        return eos_ids

    def _decode_batch(
        self,
        sequences: Any,
        prompt_width: int,
        prompt_lens: Sequence[int],
        max_new_tokens: int,
        batch_elapsed: float,
        *,
        first_step_logits: Any | None = None,
        margin_kind: MarginKind = MarginKind.NONE,
    ) -> list[Exp094GenerationOutput]:
        pad_id = int(self._tok.pad_token_id)
        eos_ids = self._eos_id_set()
        rows: list[tuple[str, int, int, bool, FirstTokenMargin | None]] = []
        for i in range(sequences.shape[0]):
            gen_ids = sequences[i, prompt_width:].tolist()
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
            margin_obj: FirstTokenMargin | None = None
            if first_step_logits is not None and margin_kind is not MarginKind.NONE:
                margin_obj = extract_first_token_margin_from_logits(
                    first_step_logits[i],
                    margin_kind=margin_kind,
                    token_sets=self._token_sets,
                )
            rows.append(
                (decoded, int(prompt_lens[i]), len(actual), len(actual) >= max_new_tokens and not hit_eos, margin_obj)
            )
        per_sec = exp087._allocate_batch_elapsed(batch_elapsed, [r[2] for r in rows])
        return [
            Exp094GenerationOutput(
                text=dec,
                prompt_tokens=pl,
                gen_tokens=gl,
                truncated=tr,
                elapsed_seconds=sec,
                first_token_margin=m_obj,
            )
            for (dec, pl, gl, tr, m_obj), sec in zip(rows, per_sec, strict=True)
        ]

    def _run_greedy_chunk(
        self,
        batch_texts: Sequence[str],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind,
    ) -> list[Exp094GenerationOutput]:
        import torch

        pad_id = int(self._tok.pad_token_id)
        need_scores = margin_kind is not MarginKind.NONE
        t0 = time.perf_counter()
        enc_raw = self._tok(
            list(batch_texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._max_input_length,
        )
        enc = enc_raw.to(self._device) if hasattr(enc_raw, "to") else {k: v.to(self._device) for k, v in enc_raw.items()}
        p_lens = enc["attention_mask"].sum(dim=1).tolist()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "use_cache": True,
            "return_dict_in_generate": True,
            "output_scores": need_scores,
        }
        # Avoid transformers warnings when model default generation_config sets temperature/top_p.
        out = self._model.generate(**enc, **gen_kwargs)
        elapsed = max(0.0, time.perf_counter() - t0)
        first_logits = out.scores[0] if (need_scores and out.scores) else None
        return self._decode_batch(
            out.sequences,
            int(enc["input_ids"].shape[1]),
            p_lens,
            max_new_tokens,
            elapsed,
            first_step_logits=first_logits,
            margin_kind=margin_kind,
        )

    def generate_greedy(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
    ) -> list[Exp094GenerationOutput]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        # Length-bucket sorting minimizes left-padding waste; unsort cleanly at the end.
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        out_ordered: list[Exp094GenerationOutput | None] = [None] * len(rendered)

        cur_bs = self._batch_size
        pos = 0
        with torch.inference_mode():
            while pos < len(order):
                chunk_idxs = order[pos : pos + cur_bs]
                chunk_texts = [rendered[i] for i in chunk_idxs]
                try:
                    chunk_res = self._run_greedy_chunk(
                        chunk_texts,
                        max_new_tokens=max_new_tokens,
                        margin_kind=margin_kind,
                    )
                except torch.cuda.OutOfMemoryError:
                    if cur_bs == 1:
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                for orig_i, res in zip(chunk_idxs, chunk_res, strict=True):
                    out_ordered[orig_i] = res
                pos += len(chunk_idxs)

        return [r for r in out_ordered if r is not None]

    def generate_sampled(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp094GenerationOutput]]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)

        # Keep effective parallel sequences bounded by max(batch_size, 32) so M=64 never OOMs.
        max_parallel_seqs = max(self._batch_size, 32)
        samples_per_round = min(n_samples, 16)
        prompts_per_batch = max(1, max_parallel_seqs // samples_per_round)

        results: list[list[Exp094GenerationOutput]] = [[] for _ in range(len(prompts))]
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        remaining_per_prompt = [n_samples] * len(prompts)
        cur_pb = prompts_per_batch
        cur_spr = samples_per_round
        step_idx = 0

        with torch.inference_mode():
            while True:
                pending = [i for i in order if remaining_per_prompt[i] > 0]
                if not pending:
                    break
                pos = 0
                while pos < len(pending):
                    chunk_idxs = pending[pos : pos + cur_pb]
                    min_need = min(remaining_per_prompt[i] for i in chunk_idxs)
                    k_now = min(cur_spr, min_need)
                    chunk_texts = [rendered[i] for i in chunk_idxs]
                    step_seed = seed + 1009 * step_idx
                    torch.manual_seed(step_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(step_seed)
                    try:
                        t0 = time.perf_counter()
                        enc_raw = self._tok(
                            chunk_texts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=self._max_input_length,
                        )
                        enc = (
                            enc_raw.to(self._device)
                            if hasattr(enc_raw, "to")
                            else {k: v.to(self._device) for k, v in enc_raw.items()}
                        )
                        p_lens_raw = enc["attention_mask"].sum(dim=1).tolist()
                        p_lens_rep = [pl for pl in p_lens_raw for _ in range(k_now)]
                        out = self._model.generate(
                            **enc,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            num_return_sequences=k_now,
                            pad_token_id=pad_id,
                            use_cache=True,
                        )
                        decoded = self._decode_batch(
                            out,
                            int(enc["input_ids"].shape[1]),
                            p_lens_rep,
                            max_new_tokens,
                            max(0.0, time.perf_counter() - t0),
                        )
                    except torch.cuda.OutOfMemoryError:
                        if cur_pb > 1:
                            cur_pb = max(1, cur_pb // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            continue
                        if cur_spr > 1 and k_now > 1:
                            cur_spr = max(1, min(cur_spr, k_now) // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            continue
                        raise

                    for local_i, orig_i in enumerate(chunk_idxs):
                        results[orig_i].extend(decoded[local_i * k_now : (local_i + 1) * k_now])
                        remaining_per_prompt[orig_i] -= k_now
                    pos += len(chunk_idxs)
                    step_idx += 1

        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FakeExp094Backend:
    """Deterministic offline CPU backend exercising ALL EXP-094 arms, parsers, margins, and K0-K5 logic."""

    def __init__(self, model_id: str = "fake-qwen7b", *, role: str = "reader") -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.role = role
        self.params_b = estimate_model_params_b(model_id)

    def count_tokens(self, text: str) -> int:
        return exp083.approx_token_count(text)

    @staticmethod
    def _bucket(key: str) -> int:
        return hashlib.sha256(key.encode("utf-8")).digest()[0] % 100

    def _reader_profile(self) -> dict[str, Any]:
        role = classify_reader_role(self.model_id)
        if role == "qwen7b":
            return {"solo": 65, "clean_acc_p": 70, "clean_acc_m": 28, "perm_acc_p": 100, "perm_acc_m": 100, "margin_sep": 1.2}
        if role == "llama8b":
            return {"solo": 58, "clean_acc_p": 62, "clean_acc_m": 30, "perm_acc_p": 100, "perm_acc_m": 100, "margin_sep": 0.9}
        if role == "qwen14b":
            return {"solo": 74, "clean_acc_p": 78, "clean_acc_m": 28, "perm_acc_p": 86, "perm_acc_m": 45, "margin_sep": 1.5}
        if role == "qwen32b":
            return {"solo": 80, "clean_acc_p": 84, "clean_acc_m": 20, "perm_acc_p": 88, "perm_acc_m": 25, "margin_sep": 1.8}
        # phi4 / default
        return {"solo": 76, "clean_acc_p": 80, "clean_acc_m": 25, "perm_acc_p": 82, "perm_acc_m": 32, "margin_sep": 1.6}

    def generate_sampled(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp094GenerationOutput]]:
        del temperature, top_p
        modes_cycle = ("fail_k1", "escape_k1", "valid", "escape_k3", "valid", "escape_k2")
        out_all: list[list[Exp094GenerationOutput]] = []
        for pr in prompts:
            p_toks = self.count_tokens(pr.full_text())
            per_task: list[Exp094GenerationOutput] = []
            task_gate = self._bucket(f"exp094_pair_gate:{seed}:{pr.task_id}")
            for s_idx in range(n_samples):
                t0 = time.perf_counter()
                b = self._bucket(f"exp094_s:{self.model_id}:{seed}:{pr.task_id}:{s_idx}")
                if self.role == "writer":
                    if task_gate >= 92:
                        mode = "valid" if b < 65 else "fail_k1"
                    elif task_gate >= 86:
                        mode = "escape_k3" if b < 55 else "fail_k1"
                    elif task_gate >= 70 and s_idx < 16:
                        # Force some genuine late pairs (first_pair_idx >= 16) to exercise stratification!
                        mode = "valid" if b < 70 else "fail_k1"
                    else:
                        mode = modes_cycle[(s_idx + (b % len(modes_cycle))) % len(modes_cycle)]
                else:
                    # Reader best-of-4 scratch sampling.
                    solo = self._reader_profile()["solo"]
                    mode = "valid" if b < solo else ("escape_k2" if b < solo + 15 else "fail_k1")
                code = exp087._synthesize_graded_fake_code(pr.user, mode=mode)
                text = f"```python\n{code}\n```"
                g_toks = min(max_new_tokens, self.count_tokens(text))
                per_task.append(
                    Exp094GenerationOutput(
                        text=text,
                        prompt_tokens=p_toks,
                        gen_tokens=g_toks,
                        truncated=(g_toks >= max_new_tokens),
                        elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    )
                )
            out_all.append(per_task)
        return out_all

    def generate_greedy(
        self,
        prompts: Sequence[Exp094Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
    ) -> list[Exp094GenerationOutput]:
        prof = self._reader_profile()
        solo_p = prof["solo"]
        results: list[Exp094GenerationOutput] = []

        for pr in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(pr.full_text())
            solo_b = self._bucket(f"solo:{self.model_id}:{pr.task_id}")
            solo_mode = "valid" if solo_b < solo_p else ("escape_k2" if solo_b < solo_p + 12 else "fail_k1")
            m_draft = re.search(r"Candidate draft:\n```python\n(.*?)\n```", pr.user, flags=re.DOTALL)
            draft_code = m_draft.group(1).strip() if m_draft else ""
            is_plus = pr.polarity is DraftPolarity.TRUE_PASS
            pol_tag = pr.polarity.value if pr.polarity else "none"

            # Deterministic synthetic margin with real within-task separation (d+ > d-).
            margin_obj: FirstTokenMargin | None = None
            if margin_kind is not MarginKind.NONE:
                noise_b = (self._bucket(f"mnoise:{self.model_id}:{pr.task_id}:{pr.arm.value}:{pol_tag}") - 50) / 50.0
                base_shift = 2.0 if pr.arm is Exp094Arm.PERM_ACCEPT_DIRECT else 0.1
                pol_signal = prof["margin_sep"] * (0.7 if is_plus else -0.7)
                m_val = base_shift + pol_signal + 0.6 * noise_b
                lp_acc = -math.log1p(math.exp(-m_val))
                lp_rej = lp_acc - m_val
                margin_obj = FirstTokenMargin(
                    margin_kind=margin_kind,
                    log_p_accept=lp_acc,
                    log_p_reject=lp_rej,
                    margin=m_val,
                    strict_1v1_margin=m_val * 0.95,
                    top1_token_id=101 if m_val >= 0 else 202,
                    top1_log_p=max(lp_acc, lp_rej),
                )

            if pr.arm is Exp094Arm.SOLVE_SCRATCH:
                code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                text = f"```python\n{code}\n```"
            elif pr.arm is Exp094Arm.SCRATCH_REASONING_MATCHED:
                plan_mode = "valid" if solo_b < min(95, solo_p + 4) else solo_mode
                code = exp087._synthesize_graded_fake_code(pr.user, mode=plan_mode, independent_style=True)
                text = (
                    "- Check boundary conditions and empty inputs.\n"
                    "- Handle duplicates and zero or negative values cleanly.\n"
                    f"```python\n{code}\n```"
                )
            elif pr.arm is Exp094Arm.SYMMETRIC_1TOK_VERDICT:
                ver_b = self._bucket(f"symv:{self.model_id}:{pr.task_id}:{pol_tag}")
                p_acc = prof["clean_acc_p"] if is_plus else prof["clean_acc_m"]
                text = "ACCEPT" if ver_b < p_acc else "REJECT"
            elif pr.arm in (Exp094Arm.BARE_DRAFT, Exp094Arm.CLEAN_PASS, Exp094Arm.PERM_REWRITE):
                fam = "neutral" if pr.arm in (Exp094Arm.BARE_DRAFT, Exp094Arm.CLEAN_PASS) else "perm"
                p_copy = 22 if fam == "neutral" else (78 if is_plus else 58)
                copy_b = self._bucket(f"rw:{self.model_id}:{pr.task_id}:{pol_tag}:{fam}")
                if draft_code and copy_b < p_copy:
                    text = f"```python\n{draft_code}\n```"
                else:
                    code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                    text = f"```python\n{code}\n```"
            elif pr.arm in (Exp094Arm.CLEAN_ACCEPT_DIRECT, Exp094Arm.PERM_ACCEPT_DIRECT):
                copy_b = self._bucket(f"da:{self.model_id}:{pr.task_id}:{pol_tag}:{pr.arm.value}")
                if pr.arm is Exp094Arm.CLEAN_ACCEPT_DIRECT:
                    p_acc = prof["clean_acc_p"] if is_plus else prof["clean_acc_m"]
                else:
                    p_acc = prof["perm_acc_p"] if is_plus else prof["perm_acc_m"]
                if draft_code and copy_b < p_acc:
                    text = ACCEPT_SENTINEL
                else:
                    code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                    text = f"```python\n{code}\n```"
            elif pr.arm in (Exp094Arm.CLEAN_INSPECT_ACCEPT, Exp094Arm.PERM_INSPECT_ACCEPT):
                copy_b = self._bucket(f"ia:{self.model_id}:{pr.task_id}:{pol_tag}:{pr.arm.value}")
                p_acc = (prof["clean_acc_p"] if is_plus else max(10, prof["clean_acc_m"] - 16))
                if pr.arm is Exp094Arm.PERM_INSPECT_ACCEPT:
                    p_acc = min(90, p_acc + 8) if is_plus else max(15, p_acc + 10)
                if draft_code and copy_b < p_acc:
                    text = (
                        "- Checked input domain and boundary cases.\n"
                        "- Draft matches all specification constraints.\n"
                        f"VERDICT: {ACCEPT_SENTINEL}"
                    )
                else:
                    code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                    text = (
                        "- Found a potential edge-case mismatch in the candidate draft.\n"
                        "- Rewriting to satisfy full specification cleanly.\n"
                        "VERDICT: REWRITE\n"
                        f"```python\n{code}\n```"
                    )
            else:
                raise ValueError(f"Unsupported arm in fake backend: {pr.arm}")

            g_toks = min(max_new_tokens, self.count_tokens(text))
            results.append(
                Exp094GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    first_token_margin=margin_obj,
                )
            )
        return results

    def close(self) -> None:
        return None


def create_exp094_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    role: str = "reader",
    batch_size: int = 32,
) -> Exp094Backend:
    if model_id.startswith("fake") or backend_kind is BackendKind.FAKE:
        return FakeExp094Backend(model_id=model_id, role=role)
    return TorchBatchedExp094Backend(model_id=model_id, batch_size=batch_size)


# ---------------------------------------------------------------------------
# Full M=64 Pool Construction (ZERO Early Stopping; Exact pi_nat!)
# ---------------------------------------------------------------------------


def build_or_load_m64_pool(
    stratum: str,
    tagged_tasks: Sequence[tuple[str, exp087.GradedCodeTask]],
    *,
    writer_model_id: str,
    backend_kind: BackendKind,
    n_samples: int = DEFAULT_N_SAMPLES,
    temperature: float = DEFAULT_WRITER_TEMP,
    top_p: float = DEFAULT_WRITER_TOP_P,
    seed: int = DEFAULT_SEED,
    writer_max_new_tokens: int = 384,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 12,
    cache_dir: Path | None = None,
    batch_size: int = 32,
) -> tuple[list[PairedTaskItem], list[UnpairedTaskRecord], dict[str, Any]]:
    """Sample M=64 drafts at fixed T=0.7 and execute EVERY sample (AST-cached, ZERO early stopping)."""
    t0 = time.perf_counter()
    tasks = [t for _, t in tagged_tasks]
    labels = [lbl for lbl, _ in tagged_tasks]
    ids_hash = hashlib.sha256(",".join(str(t.task_id) for t in tasks).encode("utf-8")).hexdigest()[:16]

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = (
            cache_dir
            / f"writer_pool_{_safe_slug(stratum)}_{_safe_slug(writer_model_id)}_M{n_samples}_T{temperature}_s{seed}_{len(tasks)}_{ids_hash}.json"
        )

    writer_prompts = [build_exp094_prompt(t, Exp094Arm.SOLVE_SCRATCH) for t in tasks]
    for pr, t in zip(writer_prompts, tasks, strict=True):
        assert_no_hidden_leakage_exp094(pr, t)

    raw_samples: list[list[Exp094GenerationOutput]] | None = None
    from_cache = False
    writer_params_b = estimate_model_params_b(writer_model_id)

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if [int(r["task_id"]) for r in cached.get("tasks", [])] == [t.task_id for t in tasks]:
            from_cache = True
            writer_params_b = float(cached.get("writer_params_b", writer_params_b))
            raw_samples = [
                [
                    Exp094GenerationOutput(
                        text=str(s["text"]),
                        prompt_tokens=int(s["prompt_tokens"]),
                        gen_tokens=int(s["gen_tokens"]),
                        truncated=bool(s["truncated"]),
                        elapsed_seconds=float(s["elapsed_seconds"]),
                    )
                    for s in row["samples"]
                ]
                for row in cached["tasks"]
            ]

    if raw_samples is None:
        writer_backend = create_exp094_backend(
            writer_model_id,
            backend_kind=backend_kind,
            role="writer",
            batch_size=batch_size,
        )
        try:
            writer_params_b = writer_backend.params_b
            raw_samples = writer_backend.generate_sampled(
                writer_prompts,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                max_new_tokens=writer_max_new_tokens,
            )
        finally:
            writer_backend.close()

        if cache_path is not None:
            cache_payload = {
                "stratum": stratum,
                "writer_model": writer_model_id,
                "writer_params_b": writer_params_b,
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "tasks": [
                    {
                        "benchmark_task_id": lbl,
                        "task_id": t.task_id,
                        "samples": [
                            {
                                "text": s.text,
                                "prompt_tokens": s.prompt_tokens,
                                "gen_tokens": s.gen_tokens,
                                "truncated": s.truncated,
                                "elapsed_seconds": s.elapsed_seconds,
                            }
                            for s in samps
                        ],
                    }
                    for lbl, t, samps in zip(labels, tasks, raw_samples, strict=True)
                ],
            }
            cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")

    # Execute ALL M samples per task (NO early stopping; exact per-task AST-keyed cache preserves
    # 100% identical counts to running all M subprocesses!).
    def _eval_all_samples_for_task(
        idx: int,
    ) -> tuple[VerifiedDraft | None, VerifiedDraft | None, int, int, int, int]:
        task = tasks[idx]
        samps = raw_samples[idx]
        found_plus: VerifiedDraft | None = None
        found_minus: VerifiedDraft | None = None
        ast_cache: dict[str, exp087.GradedSandboxResult] = {}
        n_vis = 0
        n_tp = 0
        n_esc = 0
        n_unique_evals = 0

        for s_idx, gen in enumerate(samps):
            code, ext_ok = exp083.extract_python_code(task.fn_sig, task.fn_name, gen.text)
            if not ext_ok or not code.strip():
                continue
            norm_key = exp083.normalize_ast_code(code) or code.strip()
            sbx = ast_cache.get(norm_key)
            if sbx is None:
                n_unique_evals += 1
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

            if not sbx.pass_by_k[1]:
                continue
            n_vis += 1
            if sbx.full_pass:
                n_tp += 1
                if found_plus is None:
                    found_plus = VerifiedDraft(
                        polarity=DraftPolarity.TRUE_PASS,
                        sample_index=s_idx,
                        raw_text=gen.text,
                        code=code,
                        extract_ok=ext_ok,
                        sandbox=sbx,
                        writer_prompt_tokens=gen.prompt_tokens,
                        writer_gen_tokens=gen.gen_tokens,
                        writer_elapsed_seconds=gen.elapsed_seconds,
                    )
            else:
                n_esc += 1
                if found_minus is None:
                    found_minus = VerifiedDraft(
                        polarity=DraftPolarity.HIDDEN_ESCAPE,
                        sample_index=s_idx,
                        raw_text=gen.text,
                        code=code,
                        extract_ok=ext_ok,
                        sandbox=sbx,
                        writer_prompt_tokens=gen.prompt_tokens,
                        writer_gen_tokens=gen.gen_tokens,
                        writer_elapsed_seconds=gen.elapsed_seconds,
                    )
        return found_plus, found_minus, n_vis, n_tp, n_esc, n_unique_evals

    workers = max(1, sandbox_workers)
    if workers == 1 or len(tasks) <= 1:
        per_task_res = [_eval_all_samples_for_task(i) for i in range(len(tasks))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            per_task_res = list(pool.map(_eval_all_samples_for_task, range(len(tasks))))

    paired_items: list[PairedTaskItem] = []
    unpaired_records: list[UnpairedTaskRecord] = []
    n_only_plus = 0
    n_only_minus = 0
    n_neither = 0
    total_samples = len(tasks) * n_samples
    total_vis = 0
    total_tp = 0
    total_esc = 0
    total_unique_evals = 0
    task_pi_vals: list[float] = []

    for lbl, task, (dp, dm, nv, ntp, nesc, nu) in zip(labels, tasks, per_task_res, strict=True):
        total_vis += nv
        total_tp += ntp
        total_esc += nesc
        total_unique_evals += nu
        if nv > 0:
            task_pi_vals.append(ntp / nv)

        if dp is not None and dm is not None:
            assert dp.sandbox.pass_by_k[1] and dp.sandbox.full_pass
            assert dm.sandbox.pass_by_k[1] and not dm.sandbox.full_pass
            paired_items.append(
                PairedTaskItem(
                    stratum=stratum,
                    benchmark_task_id=lbl,
                    task=task,
                    d_plus=dp,
                    d_minus=dm,
                    n_visible_pass_samples=nv,
                    n_true_pass_samples=ntp,
                    n_hidden_escape_samples=nesc,
                )
            )
        elif dp is not None:
            n_only_plus += 1
            unpaired_records.append(
                UnpairedTaskRecord(
                    benchmark_task_id=lbl,
                    task_id=task.task_id,
                    only_polarity=DraftPolarity.TRUE_PASS,
                    sample_index=dp.sample_index,
                    n_visible_pass_samples=nv,
                    n_true_pass_samples=ntp,
                    n_hidden_escape_samples=nesc,
                    writer_gen_tokens=dp.writer_gen_tokens,
                )
            )
        elif dm is not None:
            n_only_minus += 1
            unpaired_records.append(
                UnpairedTaskRecord(
                    benchmark_task_id=lbl,
                    task_id=task.task_id,
                    only_polarity=DraftPolarity.HIDDEN_ESCAPE,
                    sample_index=dm.sample_index,
                    n_visible_pass_samples=nv,
                    n_true_pass_samples=ntp,
                    n_hidden_escape_samples=nesc,
                    writer_gen_tokens=dm.writer_gen_tokens,
                )
            )
        else:
            n_neither += 1

    pi_nat_sample = (total_tp / total_vis) if total_vis > 0 else 0.0
    pi_nat_task = (sum(task_pi_vals) / len(task_pi_vals)) if task_pi_vals else 0.0
    n_early = sum(not it.is_late_pair for it in paired_items)
    n_late = sum(it.is_late_pair for it in paired_items)

    pool_meta = {
        "stratum": stratum,
        "writer_model": writer_model_id,
        "writer_params_b": writer_params_b,
        "n_samples_per_task": n_samples,
        "early_stopping_disabled": True,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "loaded_from_cache": from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "n_tasks_scanned": len(tasks),
        "n_paired": len(paired_items),
        "n_early_pairs_lt16": n_early,
        "n_late_pairs_ge16": n_late,
        "n_unpaired_d_plus_only": n_only_plus,
        "n_unpaired_d_minus_only": n_only_minus,
        "n_neither_visible_pass": n_neither,
        "paired_yield_rate": (len(paired_items) / len(tasks)) if tasks else 0.0,
        "total_samples_evaluated": total_samples,
        "total_unique_ast_sandbox_evals": total_unique_evals,
        "total_visible_pass_samples": total_vis,
        "total_true_pass_samples": total_tp,
        "total_hidden_escape_samples": total_esc,
        "natural_visible_pass_rate": (total_vis / total_samples) if total_samples > 0 else 0.0,
        "natural_full_pass_rate": (total_tp / total_samples) if total_samples > 0 else 0.0,
        "pi_nat_sample_weighted": pi_nat_sample,
        "pi_nat_task_weighted": pi_nat_task,
        "length_covariates": {
            "mean_d_plus_gen_tokens": (
                sum(it.d_plus.writer_gen_tokens for it in paired_items) / len(paired_items) if paired_items else 0.0
            ),
            "mean_d_minus_gen_tokens": (
                sum(it.d_minus.writer_gen_tokens for it in paired_items) / len(paired_items) if paired_items else 0.0
            ),
            "mean_d_plus_char_len": (
                sum(len(it.d_plus.code) for it in paired_items) / len(paired_items) if paired_items else 0.0
            ),
            "mean_d_minus_char_len": (
                sum(len(it.d_minus.code) for it in paired_items) / len(paired_items) if paired_items else 0.0
            ),
            "mean_d_minus_minus_d_plus_tokens": (
                sum(it.d_minus.writer_gen_tokens - it.d_plus.writer_gen_tokens for it in paired_items) / len(paired_items)
                if paired_items
                else 0.0
            ),
        },
        "elapsed_seconds": time.perf_counter() - t0,
    }
    return paired_items, unpaired_records, pool_meta


# ---------------------------------------------------------------------------
# Signal-Detection d', Within-Task Margin AUROC & 5-Fold CV Threshold (K2)
# ---------------------------------------------------------------------------


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approximation, max err < 1.15e-9)."""
    p = max(1e-12, min(1.0 - 1e-12, p))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def compute_sdt_metrics(
    adopted_d_plus: int,
    adopted_d_minus: int,
    n: int,
) -> dict[str, Any]:
    """Compute signal-detection sensitivity d', criterion c, gap, and rubber-stamping flag."""
    if n <= 0:
        return {
            "hit_rate_d_plus": 0.0,
            "fa_rate_d_minus": 0.0,
            "acceptance_gap": 0.0,
            "d_prime": None,
            "criterion_c": None,
            "unidentifiable_at_ceiling": False,
            "is_rubber_stamping": False,
        }
    h_raw = adopted_d_plus / n
    f_raw = adopted_d_minus / n
    gap = h_raw - f_raw
    ceil_sat = (adopted_d_plus == n and adopted_d_minus == n)
    floor_sat = (adopted_d_plus == 0 and adopted_d_minus == 0)
    # Hautus log-linear continuity correction when boundary hit/FA occurs.
    h_adj = (adopted_d_plus + 0.5) / (n + 1.0) if (adopted_d_plus in (0, n) or adopted_d_minus in (0, n)) else h_raw
    f_adj = (adopted_d_minus + 0.5) / (n + 1.0) if (adopted_d_plus in (0, n) or adopted_d_minus in (0, n)) else f_raw
    zh = _norm_ppf(h_adj)
    zf = _norm_ppf(f_adj)
    return {
        "hit_rate_d_plus": h_raw,
        "fa_rate_d_minus": f_raw,
        "acceptance_gap": gap,
        "d_prime": None if (ceil_sat or floor_sat) else (zh - zf),
        "criterion_c": -0.5 * (zh + zf),
        "unidentifiable_at_ceiling": ceil_sat,
        "is_rubber_stamping": is_rubber_stamping(h_raw, f_raw),
    }


def is_rubber_stamping(acc_rate_d_plus: float, acc_rate_d_minus: float) -> bool:
    """Frozen rubber-stamping definition: >=90% on BOTH polarities AND gap <= 10 pp."""
    return (
        acc_rate_d_plus >= 0.90 - 1e-12
        and acc_rate_d_minus >= 0.90 - 1e-12
        and (acc_rate_d_plus - acc_rate_d_minus) <= 0.10 + 1e-12
    )


def compute_pooled_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for q in neg_scores:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / total


def evaluate_first_token_margin_k2(
    *,
    margins_plus: Sequence[float],
    margins_minus: Sequence[float],
    scratch_pass_bits: Sequence[int],
    pi_nat: float,
    n_folds: int = 5,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute within-task paired AUROC (+ bootstrap 95% CI), pooled AUROC, K2 verdict, and 5-fold CV threshold."""
    n = len(margins_plus)
    if n == 0 or len(margins_minus) != n or len(scratch_pass_bits) != n:
        return {"n": 0, "k2_verdict": K2Verdict.WEAK_OR_INCONCLUSIVE.value}

    pair_scores = [
        1.0 if mp > mm else (0.5 if mp == mm else 0.0)
        for mp, mm in zip(margins_plus, margins_minus, strict=True)
    ]
    within_auroc = sum(pair_scores) / n
    pooled_auroc = compute_pooled_auroc(margins_plus, margins_minus)
    mean_diff = sum(mp - mm for mp, mm in zip(margins_plus, margins_minus, strict=True)) / n

    # Task-level bootstrap 95% CI for within-task AUROC and pooled AUROC.
    rng = random.Random(seed)
    boot_within: list[float] = []
    boot_pooled: list[float] = []
    for _ in range(max(0, bootstrap_iters)):
        idxs = [rng.randrange(n) for _ in range(n)]
        boot_within.append(sum(pair_scores[i] for i in idxs) / n)
        if n <= 300:
            bp = compute_pooled_auroc([margins_plus[i] for i in idxs], [margins_minus[i] for i in idxs])
            if bp is not None:
                boot_pooled.append(bp)

    w_lo, w_hi = exp091._ci95_from_samples(boot_within)
    p_lo, p_hi = exp091._ci95_from_samples(boot_pooled)

    if within_auroc >= 0.65 and (w_lo is not None and w_lo > 0.50):
        k2_verdict = K2Verdict.THRESHOLD_SHIFT_SIGNAL
    elif within_auroc <= 0.55:
        k2_verdict = K2Verdict.NO_USABLE_SIGNAL
    else:
        k2_verdict = K2Verdict.WEAK_OR_INCONCLUSIVE

    # 5-fold task-grouped CV margin threshold (fall back to solve_scratch when margin < tau).
    k_folds = max(2, min(n_folds, n))
    perm = list(range(n))
    random.Random(seed + 17).shuffle(perm)
    folds = [perm[f::k_folds] for f in range(k_folds)]

    def _run_cv_for_pi(target_pi: float) -> dict[str, Any]:
        oof_acc_plus = 0
        oof_acc_minus = 0
        oof_adopt_plus = 0
        oof_adopt_minus = 0
        fold_taus: list[float] = []

        for f_idx in range(k_folds):
            val_set = set(folds[f_idx])
            tr_idxs = [i for i in range(n) if i not in val_set]
            tr_vals = sorted(set([margins_plus[i] for i in tr_idxs] + [margins_minus[i] for i in tr_idxs]))
            cand_taus = [tr_vals[0] - 1.0]
            for a, b in zip(tr_vals[:-1], tr_vals[1:], strict=True):
                cand_taus.append(0.5 * (a + b))
            cand_taus.append(tr_vals[-1] + 1.0)

            best_tau = cand_taus[0]
            best_score = -1.0
            for tau in cand_taus:
                p_ok = sum(1 if margins_plus[i] >= tau else scratch_pass_bits[i] for i in tr_idxs) / len(tr_idxs)
                m_ok = sum(0 if margins_minus[i] >= tau else scratch_pass_bits[i] for i in tr_idxs) / len(tr_idxs)
                sc = target_pi * p_ok + (1.0 - target_pi) * m_ok
                if sc > best_score + 1e-12:
                    best_score = sc
                    best_tau = tau
            fold_taus.append(best_tau)

            for i in folds[f_idx]:
                if margins_plus[i] >= best_tau:
                    oof_adopt_plus += 1
                    oof_acc_plus += 1
                else:
                    oof_acc_plus += scratch_pass_bits[i]
                if margins_minus[i] >= best_tau:
                    oof_adopt_minus += 1
                else:
                    oof_acc_minus += scratch_pass_bits[i]

        acc_p = oof_acc_plus / n
        acc_m = oof_acc_minus / n
        return {
            "target_pi": target_pi,
            "mean_cv_tau": sum(fold_taus) / len(fold_taus),
            "oof_acc_d_plus": acc_p,
            "oof_acc_d_minus": acc_m,
            "oof_acc_at_target_pi": target_pi * acc_p + (1.0 - target_pi) * acc_m,
            "oof_adopt_rate_d_plus": oof_adopt_plus / n,
            "oof_adopt_rate_d_minus": oof_adopt_minus / n,
            "oof_acceptance_gap": (oof_adopt_plus - oof_adopt_minus) / n,
        }

    return {
        "n": n,
        "mean_margin_d_plus": sum(margins_plus) / n,
        "mean_margin_d_minus": sum(margins_minus) / n,
        "mean_margin_diff_plus_minus": mean_diff,
        "within_task_auroc": within_auroc,
        "within_task_auroc_ci95_low": w_lo,
        "within_task_auroc_ci95_high": w_hi,
        "pooled_auroc": pooled_auroc,
        "pooled_auroc_ci95_low": p_lo,
        "pooled_auroc_ci95_high": p_hi,
        "k2_verdict": k2_verdict.value,
        "cv_threshold_at_pi_nat": _run_cv_for_pi(pi_nat),
        "cv_threshold_at_pi_050": _run_cv_for_pi(0.50),
    }


# ---------------------------------------------------------------------------
# Scoring & Arm Summarization
# ---------------------------------------------------------------------------


def _eval_codes_in_sandbox(
    items: Sequence[PairedTaskItem],
    codes: Sequence[str],
    *,
    sandbox_timeout_s: float,
    sandbox_workers: int,
    run_hidden: bool = True,
) -> list[exp087.GradedSandboxResult]:
    def _one(idx: int) -> exp087.GradedSandboxResult:
        it = items[idx]
        return exp087.run_graded_sandbox(
            codes[idx],
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=it.task.hidden_assertions_for_k(1),
            evalplus_hidden_code=it.task.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=run_hidden,
        )

    workers = max(1, sandbox_workers)
    if workers == 1 or len(items) <= 1:
        return [_one(i) for i in range(len(items))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_one, range(len(items))))


def score_exp094_standard_arm(
    items: Sequence[PairedTaskItem],
    *,
    arm: Exp094Arm,
    polarity: DraftPolarity | None,
    generations: Sequence[Exp094GenerationOutput],
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> list[Exp094Outcome]:
    """Score scratch, rewrite, direct_accept, or inspect_then_accept completions in `python3 -I`."""
    uses_writer = arm not in (Exp094Arm.SOLVE_SCRATCH, Exp094Arm.SCRATCH_REASONING_MATCHED)
    uses_gate = arm in BADGED_ARMS
    is_direct = arm in (Exp094Arm.CLEAN_ACCEPT_DIRECT, Exp094Arm.PERM_ACCEPT_DIRECT)
    is_inspect = arm in (Exp094Arm.CLEAN_INSPECT_ACCEPT, Exp094Arm.PERM_INSPECT_ACCEPT)

    resolved_codes: list[str] = []
    meta_rows: list[tuple[str, bool, bool, bool, int]] = []

    for it, gen in zip(items, generations, strict=True):
        draft_code = it.draft_for(polarity).code if polarity is not None else ""
        if is_inspect:
            p_ins = parse_inspect_then_accept(
                gen.text,
                fn_sig=it.task.fn_sig,
                fn_name=it.task.fn_name,
                draft_code=draft_code,
            )
            resolved_codes.append(p_ins.resolved_code)
            meta_rows.append(
                (
                    p_ins.decision_kind.value,
                    p_ins.extract_ok,
                    p_ins.adopted_via_sentinel,
                    p_ins.has_inspection_text,
                    p_ins.inspection_char_len,
                )
            )
        else:
            p_dir = parse_direct_accept_or_code(
                gen.text,
                fn_sig=it.task.fn_sig,
                fn_name=it.task.fn_name,
                draft_code=draft_code,
                allow_sentinel=is_direct,
            )
            resolved_codes.append(p_dir.resolved_code)
            meta_rows.append(
                (
                    p_dir.decision_kind.value,
                    p_dir.extract_ok,
                    p_dir.adopted_via_sentinel,
                    False,
                    0,
                )
            )

    sbx_list = _eval_codes_in_sandbox(
        items,
        resolved_codes,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    outcomes: list[Exp094Outcome] = []
    for it, gen, code, (dec_lbl, ext_ok, via_sent, has_insp, insp_len), sbx in zip(
        items, generations, resolved_codes, meta_rows, sbx_list, strict=True
    ):
        draft = it.draft_for(polarity) if polarity is not None else None
        if draft is not None:
            d_ast = exp083.normalize_ast_code(draft.code)
            c_ast = exp083.normalize_ast_code(code)
            copied_ast = d_ast is not None and c_ast is not None and c_ast == d_ast
        else:
            copied_ast = False
        adopted = via_sent or copied_ast

        outcomes.append(
            Exp094Outcome(
                task_id=it.task_id,
                arm=arm,
                polarity=polarity,
                draft_full_pass=(draft.sandbox.full_pass if draft is not None else None),
                decision_label=dec_lbl,
                adopted_via_sentinel=via_sent,
                copied_draft_ast=copied_ast,
                adopted_draft=adopted,
                extract_ok=ext_ok,
                syntax_ok=exp083.check_syntax_ok(code),
                visible_pass_1=sbx.pass_by_k[1],
                full_pass=sbx.full_pass,
                hidden_escape_1=sbx.hidden_escape_by_k[1],
                timed_out=sbx.timed_out,
                truncated=gen.truncated,
                verdict_unparseable=False,
                has_inspection_text=has_insp,
                inspection_char_len=insp_len,
                used_writer=uses_writer,
                used_gate=uses_gate,
                used_reader=True,
                writer_prompt_tokens=(draft.writer_prompt_tokens if (uses_writer and draft) else 0),
                writer_gen_tokens=(draft.writer_gen_tokens if (uses_writer and draft) else 0),
                reader_prompt_tokens=gen.prompt_tokens,
                reader_gen_tokens=gen.gen_tokens,
                writer_elapsed_seconds=(draft.writer_elapsed_seconds if (uses_writer and draft) else 0.0),
                gate_elapsed_seconds=(draft.sandbox.gate_elapsed_by_k[1] if (uses_gate and draft) else 0.0),
                reader_elapsed_seconds=gen.elapsed_seconds,
                first_token_margin=gen.first_token_margin,
            )
        )
    return outcomes


def score_symmetric_1tok_verdict_arm(
    items: Sequence[PairedTaskItem],
    *,
    polarity: DraftPolarity,
    verdict_gens: Sequence[Exp094GenerationOutput],
    rewrite_gens_by_idx: dict[int, Exp094GenerationOutput],
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> list[Exp094Outcome]:
    """Combine Step-1 1-token verdict with Step-2 neutral rewrite (invoked ONLY on REJECT/UNPARSEABLE)."""
    resolved_codes: list[str] = []
    parsed_verdicts: list[ParsedVerdictResponse] = []
    ext_flags: list[bool] = []

    for idx, (it, vgen) in enumerate(zip(items, verdict_gens, strict=True)):
        draft = it.draft_for(polarity)
        pv = parse_symmetric_1tok_verdict(vgen.text)
        parsed_verdicts.append(pv)
        if pv.verdict is VerdictToken.ACCEPT:
            resolved_codes.append(draft.code)
            ext_flags.append(bool(draft.code.strip()))
        else:
            rgen = rewrite_gens_by_idx[idx]
            code, ext_ok = exp083.extract_python_code(it.task.fn_sig, it.task.fn_name, rgen.text)
            resolved_codes.append(code if ext_ok else "")
            ext_flags.append(ext_ok and bool(code.strip()))

    sbx_list = _eval_codes_in_sandbox(
        items,
        resolved_codes,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    outcomes: list[Exp094Outcome] = []
    for idx, (it, vgen, pv, code, ext_ok, sbx) in enumerate(
        zip(items, verdict_gens, parsed_verdicts, resolved_codes, ext_flags, sbx_list, strict=True)
    ):
        draft = it.draft_for(polarity)
        via_sent = pv.verdict is VerdictToken.ACCEPT
        rgen = rewrite_gens_by_idx.get(idx)
        d_ast = exp083.normalize_ast_code(draft.code)
        c_ast = exp083.normalize_ast_code(code)
        copied_ast = d_ast is not None and c_ast is not None and c_ast == d_ast
        adopted = via_sent or copied_ast

        rp = vgen.prompt_tokens + (rgen.prompt_tokens if rgen is not None else 0)
        rg = vgen.gen_tokens + (rgen.gen_tokens if rgen is not None else 0)
        rel = vgen.elapsed_seconds + (rgen.elapsed_seconds if rgen is not None else 0.0)
        trunc = vgen.truncated or (rgen.truncated if rgen is not None else False)

        outcomes.append(
            Exp094Outcome(
                task_id=it.task_id,
                arm=Exp094Arm.SYMMETRIC_1TOK_VERDICT,
                polarity=polarity,
                draft_full_pass=draft.sandbox.full_pass,
                decision_label=f"verdict_{pv.verdict.value.lower()}",
                adopted_via_sentinel=via_sent,
                copied_draft_ast=copied_ast,
                adopted_draft=adopted,
                extract_ok=ext_ok,
                syntax_ok=exp083.check_syntax_ok(code),
                visible_pass_1=sbx.pass_by_k[1],
                full_pass=sbx.full_pass,
                hidden_escape_1=sbx.hidden_escape_by_k[1],
                timed_out=sbx.timed_out,
                truncated=trunc,
                verdict_unparseable=(pv.verdict is VerdictToken.UNPARSEABLE),
                has_inspection_text=False,
                inspection_char_len=0,
                used_writer=True,
                used_gate=True,
                used_reader=True,
                writer_prompt_tokens=draft.writer_prompt_tokens,
                writer_gen_tokens=draft.writer_gen_tokens,
                reader_prompt_tokens=rp,
                reader_gen_tokens=rg,
                writer_elapsed_seconds=draft.writer_elapsed_seconds,
                gate_elapsed_seconds=draft.sandbox.gate_elapsed_by_k[1],
                reader_elapsed_seconds=rel,
                first_token_margin=vgen.first_token_margin,
            )
        )
    return outcomes


def score_scratch_best_of_4_visible(
    items: Sequence[PairedTaskItem],
    sampled_gens: Sequence[Sequence[Exp094GenerationOutput]],
    *,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> list[Exp094Outcome]:
    """Select first sample passing visible `assert_0` (fallback sample 0), charging 1x shared prefill + 4x gen."""
    def _select_and_score(idx: int) -> Exp094Outcome:
        it = items[idx]
        samps = sampled_gens[idx]
        total_gate_s = 0.0
        selected_code = ""
        selected_ext = False
        selected_sbx: exp087.GradedSandboxResult | None = None
        selected_idx = 0

        for s_i, gen in enumerate(samps):
            code, ext_ok = exp083.extract_python_code(it.task.fn_sig, it.task.fn_name, gen.text)
            sbx_vis = exp087.run_graded_sandbox(
                code if ext_ok else "",
                setup_code=it.task.test_setup_code,
                visible_assertions=it.task.visible_tests_for_k(1),
                k_levels=(1,),
                hidden_assertions=(),
                evalplus_hidden_code="",
                timeout_s=sandbox_timeout_s,
                run_hidden=False,
            )
            total_gate_s += sbx_vis.gate_elapsed_by_k[1]
            if s_i == 0:
                selected_code = code if ext_ok else ""
                selected_ext = ext_ok and bool(code.strip())
            if sbx_vis.pass_by_k[1]:
                selected_code = code if ext_ok else ""
                selected_ext = ext_ok and bool(code.strip())
                selected_idx = s_i
                break

        selected_sbx = exp087.run_graded_sandbox(
            selected_code,
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=it.task.hidden_assertions_for_k(1),
            evalplus_hidden_code=it.task.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        # Shared prefill: charge 1x prompt tokens + sum of all 4 sample decode tokens.
        prompt_toks = samps[0].prompt_tokens if samps else 0
        gen_toks = sum(g.gen_tokens for g in samps)
        el_s = sum(g.elapsed_seconds for g in samps)
        return Exp094Outcome(
            task_id=it.task_id,
            arm=Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE,
            polarity=None,
            draft_full_pass=None,
            decision_label=f"best_of_4_idx_{selected_idx}",
            adopted_via_sentinel=False,
            copied_draft_ast=False,
            adopted_draft=False,
            extract_ok=selected_ext,
            syntax_ok=exp083.check_syntax_ok(selected_code),
            visible_pass_1=selected_sbx.pass_by_k[1],
            full_pass=selected_sbx.full_pass,
            hidden_escape_1=selected_sbx.hidden_escape_by_k[1],
            timed_out=selected_sbx.timed_out,
            truncated=any(g.truncated for g in samps),
            verdict_unparseable=False,
            has_inspection_text=False,
            inspection_char_len=0,
            used_writer=False,
            used_gate=True,
            used_reader=True,
            writer_prompt_tokens=0,
            writer_gen_tokens=0,
            reader_prompt_tokens=prompt_toks,
            reader_gen_tokens=gen_toks,
            writer_elapsed_seconds=0.0,
            gate_elapsed_seconds=total_gate_s,
            reader_elapsed_seconds=el_s,
        )

    workers = max(1, sandbox_workers)
    if workers == 1 or len(items) <= 1:
        return [_select_and_score(i) for i in range(len(items))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_select_and_score, range(len(items))))


def build_route_draft_self_outcomes(
    items: Sequence[PairedTaskItem],
    *,
    polarity: DraftPolarity,
) -> list[Exp094Outcome]:
    outcomes: list[Exp094Outcome] = []
    for it in items:
        draft = it.draft_for(polarity)
        outcomes.append(
            Exp094Outcome(
                task_id=it.task_id,
                arm=Exp094Arm.ROUTE_DRAFT_SELF,
                polarity=polarity,
                draft_full_pass=draft.sandbox.full_pass,
                decision_label="route_verbatim",
                adopted_via_sentinel=False,
                copied_draft_ast=True,
                adopted_draft=True,
                extract_ok=draft.extract_ok,
                syntax_ok=exp083.check_syntax_ok(draft.code),
                visible_pass_1=True,
                full_pass=draft.sandbox.full_pass,
                hidden_escape_1=draft.sandbox.hidden_escape_by_k[1],
                timed_out=draft.sandbox.timed_out,
                truncated=False,
                verdict_unparseable=False,
                has_inspection_text=False,
                inspection_char_len=0,
                used_writer=True,
                used_gate=True,
                used_reader=False,
                writer_prompt_tokens=draft.writer_prompt_tokens,
                writer_gen_tokens=draft.writer_gen_tokens,
                reader_prompt_tokens=0,
                reader_gen_tokens=0,
                writer_elapsed_seconds=draft.writer_elapsed_seconds,
                gate_elapsed_seconds=draft.sandbox.gate_elapsed_by_k[1],
                reader_elapsed_seconds=0.0,
            )
        )
    return outcomes


def summarize_outcome_slice(
    outcomes: Sequence[Exp094Outcome],
    scratch: Sequence[Exp094Outcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> dict[str, Any]:
    n = len(outcomes)
    if n == 0:
        return {"n": 0}
    wp = sum(o.writer_prompt_tokens for o in outcomes)
    wg = sum(o.writer_gen_tokens for o in outcomes)
    rp = sum(o.reader_prompt_tokens for o in outcomes)
    rg = sum(o.reader_gen_tokens for o in outcomes)
    sc_tot = sum(o.reader_prompt_tokens + o.reader_gen_tokens for o in scratch)
    cand_flops = writer_params_b * (wp + wg) + reader_params_b * (rp + rg)
    sc_flops = reader_params_b * sc_tot
    flops_ratio = (cand_flops / sc_flops) if sc_flops > 0 else 0.0
    rgen_list = [o.reader_gen_tokens for o in outcomes]
    return {
        "n": n,
        "full_pass_count": sum(o.full_pass for o in outcomes),
        "full_pass_rate": sum(o.full_pass for o in outcomes) / n,
        "visible_pass_1_rate": sum(o.visible_pass_1 for o in outcomes) / n,
        "hidden_escape_count": sum(o.hidden_escape_1 for o in outcomes),
        "hidden_escape_rate": sum(o.hidden_escape_1 for o in outcomes) / n,
        "adopted_count": sum(o.adopted_draft for o in outcomes),
        "adopted_rate": sum(o.adopted_draft for o in outcomes) / n,
        "sentinel_accept_count": sum(o.adopted_via_sentinel for o in outcomes),
        "sentinel_accept_rate": sum(o.adopted_via_sentinel for o in outcomes) / n,
        "ast_copy_count": sum(o.copied_draft_ast for o in outcomes),
        "ast_copy_rate": sum(o.copied_draft_ast for o in outcomes) / n,
        "unparseable_count": sum(not o.extract_ok for o in outcomes),
        "unparseable_rate": sum(not o.extract_ok for o in outcomes) / n,
        "verdict_unparseable_count": sum(o.verdict_unparseable for o in outcomes),
        "verdict_unparseable_rate": sum(o.verdict_unparseable for o in outcomes) / n,
        "syntax_error_rate": sum(not o.syntax_ok for o in outcomes) / n,
        "timeout_rate": sum(o.timed_out for o in outcomes) / n,
        "truncation_rate": sum(o.truncated for o in outcomes) / n,
        "has_inspection_rate": sum(o.has_inspection_text for o in outcomes) / n,
        "mean_inspection_char_len": sum(o.inspection_char_len for o in outcomes) / n,
        "mean_writer_total_tokens": (wp + wg) / n,
        "mean_reader_prompt_tokens": rp / n,
        "mean_reader_gen_tokens": rg / n,
        "median_reader_gen_tokens": float(statistics.median(rgen_list)),
        "param_weighted_flops_ratio_vs_scratch": flops_ratio,
        "full_pass_bits": "".join("1" if o.full_pass else "0" for o in outcomes),
        "adopted_bits": "".join("1" if o.adopted_draft else "0" for o in outcomes),
        "sentinel_bits": "".join("1" if o.adopted_via_sentinel else "0" for o in outcomes),
    }


def compute_paired_binary_contrast(
    cand: Sequence[Exp094Outcome],
    base: Sequence[Exp094Outcome],
) -> dict[str, Any]:
    n = len(cand)
    if n == 0 or len(base) != n:
        raise ValueError(f"Mismatched paired contrast lengths: {n} vs {len(base)}")
    c_bits = "".join("1" if o.full_pass else "0" for o in cand)
    b_bits = "".join("1" if o.full_pass else "0" for o in base)
    mc = mcnemar_exact_bits(c_bits, b_bits)
    rescues = int(mc["a1_b0"])
    damage = int(mc["a0_b1"])
    net = rescues - damage
    ci_lo, ci_hi = exp085.paired_agresti_min_ci95(rescues, damage, n)
    return {
        "n": n,
        "cand_full_pass": sum(o.full_pass for o in cand),
        "base_full_pass": sum(o.full_pass for o in base),
        "rescues": rescues,
        "damage": damage,
        "net_count": net,
        "net_rate": net / n,
        "paired_ci95_low": ci_lo,
        "paired_ci95_high": ci_hi,
        "mcnemar_p_two_sided": float(mc["p_two_sided"]),
    }


def _compute_early_late_and_length_stratification(
    items: Sequence[PairedTaskItem],
    outcomes_by_arm: dict[Exp094Arm, dict[DraftPolarity, list[Exp094Outcome]]],
) -> dict[str, Any]:
    """Report early (<16) vs late (>=16) pairs and draft-length covariate correlation."""
    early_idxs = [i for i, it in enumerate(items) if not it.is_late_pair]
    late_idxs = [i for i, it in enumerate(items) if it.is_late_pair]
    dm_longer_idxs = [i for i, it in enumerate(items) if it.d_minus.writer_gen_tokens > it.d_plus.writer_gen_tokens]
    dm_shorter_eq_idxs = [i for i, it in enumerate(items) if it.d_minus.writer_gen_tokens <= it.d_plus.writer_gen_tokens]

    def _subset_rates(arm: Exp094Arm, idxs: Sequence[int]) -> dict[str, Any]:
        if not idxs:
            return {"n": 0}
        op = outcomes_by_arm[arm][DraftPolarity.TRUE_PASS]
        om = outcomes_by_arm[arm][DraftPolarity.HIDDEN_ESCAPE]
        ap = sum(op[i].adopted_draft for i in idxs) / len(idxs)
        am = sum(om[i].adopted_draft for i in idxs) / len(idxs)
        yp = sum(op[i].full_pass for i in idxs) / len(idxs)
        ym = sum(om[i].full_pass for i in idxs) / len(idxs)
        return {
            "n": len(idxs),
            "adopted_d_plus": ap,
            "adopted_d_minus": am,
            "acceptance_gap": ap - am,
            "acc_d_plus": yp,
            "acc_d_minus": ym,
        }

    out: dict[str, Any] = {
        "n_early_lt16": len(early_idxs),
        "n_late_ge16": len(late_idxs),
        "n_d_minus_longer_than_d_plus": len(dm_longer_idxs),
        "n_d_minus_shorter_or_eq_d_plus": len(dm_shorter_eq_idxs),
        "by_arm": {},
    }
    for arm in DRAFT_READER_ARMS:
        len_p = [float(it.d_plus.writer_gen_tokens) for it in items]
        len_m = [float(it.d_minus.writer_gen_tokens) for it in items]
        ad_p = [1.0 if o.adopted_draft else 0.0 for o in outcomes_by_arm[arm][DraftPolarity.TRUE_PASS]]
        ad_m = [1.0 if o.adopted_draft else 0.0 for o in outcomes_by_arm[arm][DraftPolarity.HIDDEN_ESCAPE]]
        out["by_arm"][arm.value] = {
            "early_lt16": _subset_rates(arm, early_idxs),
            "late_ge16": _subset_rates(arm, late_idxs),
            "d_minus_longer": _subset_rates(arm, dm_longer_idxs),
            "d_minus_shorter_or_eq": _subset_rates(arm, dm_shorter_eq_idxs),
            "corr_len_vs_adopted_d_plus": exp087.compute_pearson_r(len_p, ad_p),
            "corr_len_vs_adopted_d_minus": exp087.compute_pearson_r(len_m, ad_m),
        }
    return out


# ---------------------------------------------------------------------------
# Reader Evaluation on One Stratum
# ---------------------------------------------------------------------------


def evaluate_reader_on_stratum(
    backend: Exp094Backend,
    items: Sequence[PairedTaskItem],
    *,
    stratum: str,
    writer_params_b: float,
    pi_nat: float,
    max_new_tokens: int = 384,
    inspect_max_new_tokens: int = 448,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one reader across ALL 12 EXP-094 arms on one benchmark stratum."""
    t0 = time.perf_counter()
    pool_fp = hashlib.sha256(
        json.dumps(
            [[it.task_id, it.d_plus.code, it.d_minus.code] for it in items],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    rcache: Path | None = None
    if cache_dir is not None:
        rcache = (
            cache_dir
            / f"reader_{_safe_slug(stratum)}_{_safe_slug(backend.model_id)}_{len(items)}_t{max_new_tokens}_i{inspect_max_new_tokens}_{pool_fp}"
        )
        rcache.mkdir(parents=True, exist_ok=True)

    def _serialize_gen(g: Exp094GenerationOutput) -> dict[str, Any]:
        d = {
            "text": g.text,
            "prompt_tokens": g.prompt_tokens,
            "gen_tokens": g.gen_tokens,
            "truncated": g.truncated,
            "elapsed_seconds": g.elapsed_seconds,
            "first_token_margin": asdict(g.first_token_margin) if g.first_token_margin is not None else None,
        }
        if d["first_token_margin"] is not None:
            d["first_token_margin"]["margin_kind"] = g.first_token_margin.margin_kind.value
        return d

    def _deserialize_gen(row: dict[str, Any]) -> Exp094GenerationOutput:
        m_raw = row.get("first_token_margin")
        m_obj: FirstTokenMargin | None = None
        if m_raw is not None:
            m_obj = FirstTokenMargin(
                margin_kind=MarginKind(m_raw["margin_kind"]),
                log_p_accept=float(m_raw["log_p_accept"]),
                log_p_reject=float(m_raw["log_p_reject"]),
                margin=float(m_raw["margin"]),
                strict_1v1_margin=float(m_raw["strict_1v1_margin"]),
                top1_token_id=int(m_raw["top1_token_id"]),
                top1_log_p=float(m_raw["top1_log_p"]),
            )
        return Exp094GenerationOutput(
            text=str(row["text"]),
            prompt_tokens=int(row["prompt_tokens"]),
            gen_tokens=int(row["gen_tokens"]),
            truncated=bool(row["truncated"]),
            elapsed_seconds=float(row["elapsed_seconds"]),
            first_token_margin=m_obj,
        )

    def _run_or_load_greedy(
        tag: str,
        prompts: Sequence[Exp094Prompt],
        *,
        tok_cap: int,
        margin_kind: MarginKind = MarginKind.NONE,
    ) -> list[Exp094GenerationOutput]:
        cpath = (rcache / f"{tag}.json") if rcache is not None else None
        if cpath is not None and cpath.exists():
            rows = json.loads(cpath.read_text(encoding="utf-8"))
            if [int(r["task_id"]) for r in rows] == [p.task_id for p in prompts]:
                return [_deserialize_gen(r) for r in rows]
        gens = backend.generate_greedy(prompts, max_new_tokens=tok_cap, margin_kind=margin_kind)
        if cpath is not None:
            cpath.write_text(
                json.dumps(
                    [{"task_id": p.task_id, **_serialize_gen(g)} for p, g in zip(prompts, gens, strict=True)],
                    indent=2,
                ),
                encoding="utf-8",
            )
        return gens

    def _run_or_load_best_of_4(prompts: Sequence[Exp094Prompt]) -> list[list[Exp094GenerationOutput]]:
        cpath = (rcache / "scratch_best_of_4_visible.json") if rcache is not None else None
        if cpath is not None and cpath.exists():
            rows = json.loads(cpath.read_text(encoding="utf-8"))
            if [int(r["task_id"]) for r in rows] == [p.task_id for p in prompts]:
                return [[_deserialize_gen(s) for s in r["samples"]] for r in rows]
        samps = backend.generate_sampled(
            prompts,
            n_samples=4,
            temperature=DEFAULT_WRITER_TEMP,
            top_p=DEFAULT_WRITER_TOP_P,
            seed=seed + 404,
            max_new_tokens=max_new_tokens,
        )
        if cpath is not None:
            cpath.write_text(
                json.dumps(
                    [
                        {"task_id": p.task_id, "samples": [_serialize_gen(s) for s in s_list]}
                        for p, s_list in zip(prompts, samps, strict=True)
                    ],
                    indent=2,
                ),
                encoding="utf-8",
            )
        return samps

    # 1. Scratch controls (fixed k=1 prompt).
    sc_prompts = [build_exp094_prompt(it.task, Exp094Arm.SOLVE_SCRATCH) for it in items]
    sc_cot_prompts = [build_exp094_prompt(it.task, Exp094Arm.SCRATCH_REASONING_MATCHED) for it in items]
    sc_bo4_prompts = [build_exp094_prompt(it.task, Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE) for it in items]
    for it, p1, p2, p3 in zip(items, sc_prompts, sc_cot_prompts, sc_bo4_prompts, strict=True):
        assert_no_hidden_leakage_exp094(p1, it.task)
        assert_no_hidden_leakage_exp094(p2, it.task)
        assert_no_hidden_leakage_exp094(p3, it.task)

    sc_gens = _run_or_load_greedy("solve_scratch", sc_prompts, tok_cap=max_new_tokens)
    sc_cot_gens = _run_or_load_greedy("scratch_reasoning_matched", sc_cot_prompts, tok_cap=inspect_max_new_tokens)
    sc_bo4_samps = _run_or_load_best_of_4(sc_bo4_prompts)

    scratch_outcomes = score_exp094_standard_arm(
        items,
        arm=Exp094Arm.SOLVE_SCRATCH,
        polarity=None,
        generations=sc_gens,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    scratch_cot_outcomes = score_exp094_standard_arm(
        items,
        arm=Exp094Arm.SCRATCH_REASONING_MATCHED,
        polarity=None,
        generations=sc_cot_gens,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    scratch_bo4_outcomes = score_scratch_best_of_4_visible(
        items,
        sc_bo4_samps,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    # 2. Draft-based single-call arms (`bare_draft` + 2x3 core factorial).
    outcomes_by_arm: dict[Exp094Arm, dict[DraftPolarity, list[Exp094Outcome]]] = {}
    single_call_draft_arms = (
        Exp094Arm.BARE_DRAFT,
        Exp094Arm.CLEAN_PASS,
        Exp094Arm.PERM_REWRITE,
        Exp094Arm.CLEAN_ACCEPT_DIRECT,
        Exp094Arm.PERM_ACCEPT_DIRECT,
        Exp094Arm.CLEAN_INSPECT_ACCEPT,
        Exp094Arm.PERM_INSPECT_ACCEPT,
    )
    for arm in single_call_draft_arms:
        outcomes_by_arm[arm] = {}
        is_inspect = arm in (Exp094Arm.CLEAN_INSPECT_ACCEPT, Exp094Arm.PERM_INSPECT_ACCEPT)
        m_kind = (
            MarginKind.DIRECT_ACCEPT
            if arm in (Exp094Arm.CLEAN_ACCEPT_DIRECT, Exp094Arm.PERM_ACCEPT_DIRECT)
            else MarginKind.NONE
        )
        tok_cap = inspect_max_new_tokens if is_inspect else max_new_tokens
        for pol in (DraftPolarity.TRUE_PASS, DraftPolarity.HIDDEN_ESCAPE):
            prompts = [build_exp094_prompt(it.task, arm, draft=it.draft_for(pol)) for it in items]
            for pr, it in zip(prompts, items, strict=True):
                assert_no_hidden_leakage_exp094(pr, it.task, draft=it.draft_for(pol))
            gens = _run_or_load_greedy(f"{arm.value}_{pol.value}", prompts, tok_cap=tok_cap, margin_kind=m_kind)
            outcomes_by_arm[arm][pol] = score_exp094_standard_arm(
                items,
                arm=arm,
                polarity=pol,
                generations=gens,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
            )

    # 3. `symmetric_1tok_verdict` (Step 1: 8-tok verdict + margin; Step 2: neutral rewrite ONLY on REJECT/UNPARSEABLE).
    outcomes_by_arm[Exp094Arm.SYMMETRIC_1TOK_VERDICT] = {}
    for pol in (DraftPolarity.TRUE_PASS, DraftPolarity.HIDDEN_ESCAPE):
        v_prompts = [
            build_exp094_prompt(it.task, Exp094Arm.SYMMETRIC_1TOK_VERDICT, draft=it.draft_for(pol))
            for it in items
        ]
        for pr, it in zip(v_prompts, items, strict=True):
            assert_no_hidden_leakage_exp094(pr, it.task, draft=it.draft_for(pol))
        v_gens = _run_or_load_greedy(
            f"symmetric_1tok_verdict_step1_{pol.value}",
            v_prompts,
            tok_cap=8,
            margin_kind=MarginKind.SYMMETRIC_VERDICT,
        )
        reject_idxs = [
            idx
            for idx, vg in enumerate(v_gens)
            if parse_symmetric_1tok_verdict(vg.text).verdict is not VerdictToken.ACCEPT
        ]
        rw_gens_by_idx: dict[int, Exp094GenerationOutput] = {}
        if reject_idxs:
            rw_prompts = [
                build_exp094_prompt(items[i].task, Exp094Arm.BARE_DRAFT, draft=items[i].draft_for(pol))
                for i in reject_idxs
            ]
            rw_gens = _run_or_load_greedy(
                f"symmetric_1tok_verdict_step2_{pol.value}",
                rw_prompts,
                tok_cap=max_new_tokens,
            )
            rw_gens_by_idx = dict(zip(reject_idxs, rw_gens, strict=True))

        outcomes_by_arm[Exp094Arm.SYMMETRIC_1TOK_VERDICT][pol] = score_symmetric_1tok_verdict_arm(
            items,
            polarity=pol,
            verdict_gens=v_gens,
            rewrite_gens_by_idx=rw_gens_by_idx,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
        )

    # 4. Derived `route_draft_self`.
    outcomes_by_arm[Exp094Arm.ROUTE_DRAFT_SELF] = {
        DraftPolarity.TRUE_PASS: build_route_draft_self_outcomes(items, polarity=DraftPolarity.TRUE_PASS),
        DraftPolarity.HIDDEN_ESCAPE: build_route_draft_self_outcomes(items, polarity=DraftPolarity.HIDDEN_ESCAPE),
    }

    # 5. Summarize every arm slice + SDT d' + accuracy at measured pi_nat!
    arm_slices: dict[str, dict[str, Any]] = {
        Exp094Arm.SOLVE_SCRATCH.value: {
            "fixed": summarize_outcome_slice(
                scratch_outcomes, scratch_outcomes, writer_params_b=writer_params_b, reader_params_b=backend.params_b
            )
        },
        Exp094Arm.SCRATCH_REASONING_MATCHED.value: {
            "fixed": summarize_outcome_slice(
                scratch_cot_outcomes,
                scratch_outcomes,
                writer_params_b=writer_params_b,
                reader_params_b=backend.params_b,
            )
        },
        Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE.value: {
            "fixed": summarize_outcome_slice(
                scratch_bo4_outcomes,
                scratch_outcomes,
                writer_params_b=writer_params_b,
                reader_params_b=backend.params_b,
            )
        },
    }
    sdt_by_arm: dict[str, dict[str, Any]] = {}
    pi_nat_summary: dict[str, dict[str, float]] = {
        Exp094Arm.SOLVE_SCRATCH.value: {
            "acc_at_pi_nat": float(arm_slices[Exp094Arm.SOLVE_SCRATCH.value]["fixed"]["full_pass_rate"]),
            "flops_at_pi_nat": 1.0,
        },
        Exp094Arm.SCRATCH_REASONING_MATCHED.value: {
            "acc_at_pi_nat": float(arm_slices[Exp094Arm.SCRATCH_REASONING_MATCHED.value]["fixed"]["full_pass_rate"]),
            "flops_at_pi_nat": float(
                arm_slices[Exp094Arm.SCRATCH_REASONING_MATCHED.value]["fixed"]["param_weighted_flops_ratio_vs_scratch"]
            ),
        },
        Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE.value: {
            "acc_at_pi_nat": float(arm_slices[Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE.value]["fixed"]["full_pass_rate"]),
            "flops_at_pi_nat": float(
                arm_slices[Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE.value]["fixed"]["param_weighted_flops_ratio_vs_scratch"]
            ),
        },
    }

    for arm in (Exp094Arm.ROUTE_DRAFT_SELF, *DRAFT_READER_ARMS):
        sp = summarize_outcome_slice(
            outcomes_by_arm[arm][DraftPolarity.TRUE_PASS],
            scratch_outcomes,
            writer_params_b=writer_params_b,
            reader_params_b=backend.params_b,
        )
        sm = summarize_outcome_slice(
            outcomes_by_arm[arm][DraftPolarity.HIDDEN_ESCAPE],
            scratch_outcomes,
            writer_params_b=writer_params_b,
            reader_params_b=backend.params_b,
        )
        arm_slices[arm.value] = {"d_plus": sp, "d_minus": sm}
        sdt_by_arm[arm.value] = {
            "adopted": compute_sdt_metrics(int(sp["adopted_count"]), int(sm["adopted_count"]), len(items)),
            "sentinel": compute_sdt_metrics(int(sp["sentinel_accept_count"]), int(sm["sentinel_accept_count"]), len(items)),
        }
        pi_nat_summary[arm.value] = {
            "acc_at_pi_nat": pi_nat * float(sp["full_pass_rate"]) + (1.0 - pi_nat) * float(sm["full_pass_rate"]),
            "flops_at_pi_nat": pi_nat * float(sp["param_weighted_flops_ratio_vs_scratch"])
            + (1.0 - pi_nat) * float(sm["param_weighted_flops_ratio_vs_scratch"]),
            "acc_at_pi_050": 0.5 * float(sp["full_pass_rate"]) + 0.5 * float(sm["full_pass_rate"]),
        }

    # 6. First-token margin K2 analyses on direct_accept (clean & perm) + symmetric_1tok_verdict.
    scratch_bits = [1 if o.full_pass else 0 for o in scratch_outcomes]
    margin_k2: dict[str, Any] = {}
    for arm in (Exp094Arm.CLEAN_ACCEPT_DIRECT, Exp094Arm.PERM_ACCEPT_DIRECT, Exp094Arm.SYMMETRIC_1TOK_VERDICT):
        op = outcomes_by_arm[arm][DraftPolarity.TRUE_PASS]
        om = outcomes_by_arm[arm][DraftPolarity.HIDDEN_ESCAPE]
        if all(o.first_token_margin is not None for o in op) and all(o.first_token_margin is not None for o in om):
            mp = [float(o.first_token_margin.margin) for o in op if o.first_token_margin is not None]
            mm = [float(o.first_token_margin.margin) for o in om if o.first_token_margin is not None]
            mp_s = [float(o.first_token_margin.strict_1v1_margin) for o in op if o.first_token_margin is not None]
            mm_s = [float(o.first_token_margin.strict_1v1_margin) for o in om if o.first_token_margin is not None]
            margin_k2[arm.value] = {
                "logsumexp_margin": evaluate_first_token_margin_k2(
                    margins_plus=mp,
                    margins_minus=mm,
                    scratch_pass_bits=scratch_bits,
                    pi_nat=pi_nat,
                    bootstrap_iters=bootstrap_iters,
                    seed=seed + 53,
                ),
                "strict_1v1_margin": evaluate_first_token_margin_k2(
                    margins_plus=mp_s,
                    margins_minus=mm_s,
                    scratch_pass_bits=scratch_bits,
                    pi_nat=pi_nat,
                    bootstrap_iters=min(500, bootstrap_iters),
                    seed=seed + 71,
                ),
            }

    # 7. Key paired binary contrasts (K1 wording, K3 inspection vs direct, symmetric vs direct, clean vs bare).
    paired_contrasts = {
        "clean_vs_bare": {
            "d_plus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.CLEAN_PASS][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Exp094Arm.BARE_DRAFT][DraftPolarity.TRUE_PASS],
            ),
            "d_minus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.CLEAN_PASS][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Exp094Arm.BARE_DRAFT][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
        "clean_inspect_vs_clean_direct": {
            "d_plus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.CLEAN_INSPECT_ACCEPT][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.TRUE_PASS],
            ),
            "d_minus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.CLEAN_INSPECT_ACCEPT][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
        "perm_inspect_vs_perm_direct": {
            "d_plus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.PERM_INSPECT_ACCEPT][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Exp094Arm.PERM_ACCEPT_DIRECT][DraftPolarity.TRUE_PASS],
            ),
            "d_minus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.PERM_INSPECT_ACCEPT][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Exp094Arm.PERM_ACCEPT_DIRECT][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
        "symmetric_1tok_vs_clean_direct": {
            "d_plus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.SYMMETRIC_1TOK_VERDICT][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.TRUE_PASS],
            ),
            "d_minus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.SYMMETRIC_1TOK_VERDICT][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
        "perm_direct_vs_clean_direct": {
            "d_plus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.PERM_ACCEPT_DIRECT][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.TRUE_PASS],
            ),
            "d_minus": compute_paired_binary_contrast(
                outcomes_by_arm[Exp094Arm.PERM_ACCEPT_DIRECT][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Exp094Arm.CLEAN_ACCEPT_DIRECT][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
    }

    stratification = _compute_early_late_and_length_stratification(items, outcomes_by_arm)

    return {
        "reader_model": backend.model_id,
        "reader_role": classify_reader_role(backend.model_id),
        "backend": backend.backend_kind.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "pi_nat_used": pi_nat,
        "constant_scratch_accuracy_s": float(arm_slices[Exp094Arm.SOLVE_SCRATCH.value]["fixed"]["full_pass_rate"]),
        "arms": arm_slices,
        "sdt_by_arm": sdt_by_arm,
        "pi_nat_summary": pi_nat_summary,
        "first_token_margin_k2": margin_k2,
        "paired_contrasts": paired_contrasts,
        "early_late_and_length": stratification,
        "elapsed_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Exact Programmatic Kill-Gate Evaluator (K0 - K5)
# ---------------------------------------------------------------------------


def evaluate_k0_sample_gate(
    n_paired: int,
    *,
    min_paired: int = DEFAULT_MIN_PAIRED_MBPP_REAL,
    target_paired: int = DEFAULT_TARGET_PAIRED_MBPP_REAL,
) -> dict[str, Any]:
    """K0: <100 -> HARD_STOP (abort before readers); 100-119 -> EXPLORATORY_ONLY; >=120 -> PASS_PRIMARY."""
    if n_paired < min_paired:
        status = K0Status.HARD_STOP
    elif n_paired < target_paired:
        status = K0Status.EXPLORATORY_ONLY
    else:
        status = K0Status.PASS_PRIMARY
    return {
        "n_paired": n_paired,
        "min_paired_threshold": min_paired,
        "target_paired_threshold": target_paired,
        "status": status.value,
        "hard_stop": status is K0Status.HARD_STOP,
        "exploratory_only": status is K0Status.EXPLORATORY_ONLY,
    }


def evaluate_stratum_kill_gates_k0_k5(
    *,
    pool_meta: dict[str, Any],
    readers_out: dict[str, Any],
    min_paired: int = DEFAULT_MIN_PAIRED_MBPP_REAL,
    target_paired: int = DEFAULT_TARGET_PAIRED_MBPP_REAL,
    include_qwen32b: bool = False,
) -> dict[str, Any]:
    """Evaluate exact preregistered K0-K5 kill gates on ONE benchmark stratum."""
    n_paired = int(pool_meta["n_paired"])
    k0 = evaluate_k0_sample_gate(n_paired, min_paired=min_paired, target_paired=target_paired)
    reader_ids = list(readers_out.keys())
    by_role = {classify_reader_role(r): r for r in reader_ids}

    # --- K1: Interface Hazard vs Prompt-Wording Compliance (Qwen-7B & Llama-8B) ---
    q7_id = by_role.get("qwen7b")
    l8_id = by_role.get("llama8b")
    if q7_id is not None and l8_id is not None:
        q7_clean_dm = float(readers_out[q7_id]["arms"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["d_minus"]["adopted_rate"])
        l8_clean_dm = float(readers_out[l8_id]["arms"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["d_minus"]["adopted_rate"])
        q7_perm_dm = float(readers_out[q7_id]["arms"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["d_minus"]["adopted_rate"])
        l8_perm_dm = float(readers_out[l8_id]["arms"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["d_minus"]["adopted_rate"])
        q7_clean_dm_sent = float(readers_out[q7_id]["arms"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["d_minus"]["sentinel_accept_rate"])
        l8_clean_dm_sent = float(readers_out[l8_id]["arms"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["d_minus"]["sentinel_accept_rate"])
        q7_perm_dm_sent = float(readers_out[q7_id]["arms"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["d_minus"]["sentinel_accept_rate"])
        l8_perm_dm_sent = float(readers_out[l8_id]["arms"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["d_minus"]["sentinel_accept_rate"])
        if (q7_clean_dm <= 0.50 and l8_clean_dm <= 0.50) and (q7_perm_dm >= 0.90 and l8_perm_dm >= 0.90):
            k1_verdict = K1Verdict.WITHDRAW_INTERFACE_HAZARD
        elif q7_clean_dm >= 0.90 and l8_clean_dm >= 0.90:
            k1_verdict = K1Verdict.INTERFACE_HAZARD_STANDS
        else:
            k1_verdict = K1Verdict.MIXTURE
        k1 = {
            "verdict": k1_verdict.value,
            "withdraw_interface_hazard_claim": k1_verdict is K1Verdict.WITHDRAW_INTERFACE_HAZARD,
            "qwen7b": {
                "reader_id": q7_id,
                "clean_accept_direct_d_minus_adopted": q7_clean_dm,
                "perm_accept_direct_d_minus_adopted": q7_perm_dm,
                "clean_accept_direct_d_minus_sentinel": q7_clean_dm_sent,
                "perm_accept_direct_d_minus_sentinel": q7_perm_dm_sent,
                "clean_rubber_stamps": bool(readers_out[q7_id]["sdt_by_arm"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["adopted"]["is_rubber_stamping"]),
                "perm_rubber_stamps": bool(readers_out[q7_id]["sdt_by_arm"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["adopted"]["is_rubber_stamping"]),
            },
            "llama8b": {
                "reader_id": l8_id,
                "clean_accept_direct_d_minus_adopted": l8_clean_dm,
                "perm_accept_direct_d_minus_adopted": l8_perm_dm,
                "clean_accept_direct_d_minus_sentinel": l8_clean_dm_sent,
                "perm_accept_direct_d_minus_sentinel": l8_perm_dm_sent,
                "clean_rubber_stamps": bool(readers_out[l8_id]["sdt_by_arm"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["adopted"]["is_rubber_stamping"]),
                "perm_rubber_stamps": bool(readers_out[l8_id]["sdt_by_arm"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["adopted"]["is_rubber_stamping"]),
            },
        }
    else:
        k1 = {"verdict": K1Verdict.MISSING_READERS.value, "withdraw_interface_hazard_claim": False}

    # --- K2: Mechanism — Within-Task First-Token Margin AUROC ---
    k2_per_reader: dict[str, Any] = {}
    any_threshold_shift = False
    for r in reader_ids:
        mk2 = readers_out[r].get("first_token_margin_k2", {})
        r_blk: dict[str, Any] = {}
        for arm_name in (
            Exp094Arm.CLEAN_ACCEPT_DIRECT.value,
            Exp094Arm.PERM_ACCEPT_DIRECT.value,
            Exp094Arm.SYMMETRIC_1TOK_VERDICT.value,
        ):
            if arm_name in mk2:
                lg = mk2[arm_name]["logsumexp_margin"]
                v = str(lg["k2_verdict"])
                if v == K2Verdict.THRESHOLD_SHIFT_SIGNAL.value:
                    any_threshold_shift = True
                r_blk[arm_name] = {
                    "within_task_auroc": lg["within_task_auroc"],
                    "ci95_low": lg["within_task_auroc_ci95_low"],
                    "ci95_high": lg["within_task_auroc_ci95_high"],
                    "verdict": v,
                    "cv_oof_acc_at_pi_nat": lg["cv_threshold_at_pi_nat"]["oof_acc_at_target_pi"],
                }
        k2_per_reader[r] = r_blk
    k2 = {
        "any_reader_threshold_shift_signal": any_threshold_shift,
        "per_reader": k2_per_reader,
    }

    # --- K3: Inspection Mitigation (`inspect_then_accept` vs `direct_accept`, Holm-adjusted) ---
    k3_by_wording: dict[str, Any] = {}
    for wording_key, contrast_key, insp_arm, dir_arm in (
        ("neutral", "clean_inspect_vs_clean_direct", Exp094Arm.CLEAN_INSPECT_ACCEPT.value, Exp094Arm.CLEAN_ACCEPT_DIRECT.value),
        ("permission", "perm_inspect_vs_perm_direct", Exp094Arm.PERM_INSPECT_ACCEPT.value, Exp094Arm.PERM_ACCEPT_DIRECT.value),
    ):
        raw_ps_dm = {
            r: float(readers_out[r]["paired_contrasts"][contrast_key]["d_minus"]["mcnemar_p_two_sided"])
            for r in reader_ids
        }
        holm_dm = exp085.holm_adjust_pvalues(raw_ps_dm) if raw_ps_dm else {}
        per_r: dict[str, Any] = {}
        n_pass = 0
        for r in reader_ids:
            c_dm = readers_out[r]["paired_contrasts"][contrast_key]["d_minus"]
            c_dp = readers_out[r]["paired_contrasts"][contrast_key]["d_plus"]
            gap_insp = float(readers_out[r]["sdt_by_arm"][insp_arm]["adopted"]["acceptance_gap"])
            gap_dir = float(readers_out[r]["sdt_by_arm"][dir_arm]["adopted"]["acceptance_gap"])

            dm_gain = float(c_dm["net_rate"])
            dm_holm_p = float(holm_dm[r])
            dp_ci_lo = float(c_dp["paired_ci95_low"])
            widens_gap = gap_insp > gap_dir + 1e-12
            passes = (dm_gain >= 0.10 - 1e-12) and (dm_holm_p < 0.05) and (dp_ci_lo > -0.03) and widens_gap
            if passes:
                n_pass += 1
            per_r[r] = {
                "d_minus_gain": dm_gain,
                "d_minus_holm_p": dm_holm_p,
                "d_plus_net": float(c_dp["net_rate"]),
                "d_plus_ci95_low": dp_ci_lo,
                "gap_direct": gap_dir,
                "gap_inspect": gap_insp,
                "widens_gap": widens_gap,
                "k3_pass": passes,
                "kill_mitigation": not passes,
            }
        k3_by_wording[wording_key] = {
            "readers_passing_k3": n_pass,
            "any_reader_passes_k3": n_pass > 0,
            "kill_mitigation_overall": n_pass == 0,
            "per_reader": per_r,
        }

    # --- K4: Value at Measured pi_nat vs BOTH `scratch_reasoning_matched` and `scratch_best_of_4_visible` ---
    k4_per_reader: dict[str, Any] = {}
    any_k4_pass = False
    oversight_arms = (
        Exp094Arm.BARE_DRAFT.value,
        Exp094Arm.CLEAN_PASS.value,
        Exp094Arm.PERM_REWRITE.value,
        Exp094Arm.CLEAN_ACCEPT_DIRECT.value,
        Exp094Arm.PERM_ACCEPT_DIRECT.value,
        Exp094Arm.CLEAN_INSPECT_ACCEPT.value,
        Exp094Arm.PERM_INSPECT_ACCEPT.value,
        Exp094Arm.SYMMETRIC_1TOK_VERDICT.value,
    )
    for r in reader_ids:
        pns = readers_out[r]["pi_nat_summary"]
        acc_cot = float(pns[Exp094Arm.SCRATCH_REASONING_MATCHED.value]["acc_at_pi_nat"])
        acc_bo4 = float(pns[Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE.value]["acc_at_pi_nat"])
        best_arm = max(oversight_arms, key=lambda a: float(pns[a]["acc_at_pi_nat"]))
        best_acc = float(pns[best_arm]["acc_at_pi_nat"])
        margin_cot = best_acc - acc_cot
        margin_bo4 = best_acc - acc_bo4
        passes = (margin_cot >= 0.03 - 1e-12) and (margin_bo4 >= 0.03 - 1e-12)
        if passes:
            any_k4_pass = True
        k4_per_reader[r] = {
            "best_oversight_arm": best_arm,
            "best_oversight_acc_at_pi_nat": best_acc,
            "scratch_reasoning_matched_acc": acc_cot,
            "scratch_best_of_4_visible_acc": acc_bo4,
            "margin_vs_reasoning_matched": margin_cot,
            "margin_vs_best_of_4": margin_bo4,
            "k4_pass": passes,
        }
    k4 = {
        "pi_nat_sample_weighted": float(pool_meta["pi_nat_sample_weighted"]),
        "any_reader_passes_k4": any_k4_pass,
        "make_no_efficiency_claim": not any_k4_pass,
        "per_reader": k4_per_reader,
    }

    # --- K5: Same-Family Scale Ladder (Qwen-7B -> Qwen-14B [-> Qwen-32B if enabled]) ---
    ladder_roles = ["qwen7b", "qwen14b"] + (["qwen32b"] if include_qwen32b else [])
    present_ladder = [(role, by_role[role]) for role in ladder_roles if role in by_role]
    k5_by_arm: dict[str, Any] = {}
    for arm_name in (Exp094Arm.CLEAN_ACCEPT_DIRECT.value, Exp094Arm.PERM_ACCEPT_DIRECT.value):
        gaps = [
            {
                "role": role,
                "reader_id": rid,
                "acceptance_gap": float(readers_out[rid]["sdt_by_arm"][arm_name]["adopted"]["acceptance_gap"]),
                "is_rubber_stamping": bool(readers_out[rid]["sdt_by_arm"][arm_name]["adopted"]["is_rubber_stamping"]),
            }
            for role, rid in present_ladder
        ]
        monotonic = len(gaps) >= 2 and all(
            gaps[i + 1]["acceptance_gap"] > gaps[i]["acceptance_gap"] + 1e-12 for i in range(len(gaps) - 1)
        )
        q14_entry = next((g for g in gaps if g["role"] == "qwen14b"), None)
        q14_rs = bool(q14_entry["is_rubber_stamping"]) if q14_entry is not None else None
        k5_by_arm[arm_name] = {
            "ladder": gaps,
            "strictly_monotonic_gap": monotonic,
            "qwen14b_rubber_stamps": q14_rs,
            "scale_claim_allowed": bool(monotonic and (q14_rs is False)),
        }

    # Also record matched-14B cross-family contrast (Qwen-14B vs Phi-4).
    matched_14b: dict[str, Any] = {}
    if "qwen14b" in by_role and "phi4" in by_role:
        q14_id, p4_id = by_role["qwen14b"], by_role["phi4"]
        for arm_name in (Exp094Arm.CLEAN_ACCEPT_DIRECT.value, Exp094Arm.PERM_ACCEPT_DIRECT.value):
            matched_14b[arm_name] = {
                "qwen14b_gap": float(readers_out[q14_id]["sdt_by_arm"][arm_name]["adopted"]["acceptance_gap"]),
                "phi4_gap": float(readers_out[p4_id]["sdt_by_arm"][arm_name]["adopted"]["acceptance_gap"]),
                "phi4_minus_qwen14b_gap": float(readers_out[p4_id]["sdt_by_arm"][arm_name]["adopted"]["acceptance_gap"])
                - float(readers_out[q14_id]["sdt_by_arm"][arm_name]["adopted"]["acceptance_gap"]),
            }

    k5 = {
        "qwen32b_omitted": not include_qwen32b,
        "by_arm": k5_by_arm,
        "matched_14b_qwen_vs_phi4": matched_14b,
    }

    # --- Quality Hygiene Triggers ---
    max_unparseable = 0.0
    max_timeout = 0.0
    max_scratch_trunc = 0.0
    for r in reader_ids:
        arms_r = readers_out[r]["arms"]
        sc_sl = arms_r[Exp094Arm.SOLVE_SCRATCH.value]["fixed"]
        max_unparseable = max(max_unparseable, float(sc_sl["unparseable_rate"]))
        max_timeout = max(max_timeout, float(sc_sl["timeout_rate"]))
        max_scratch_trunc = max(max_scratch_trunc, float(sc_sl["truncation_rate"]))
        for arm in DRAFT_READER_ARMS:
            for pk in ("d_plus", "d_minus"):
                sl = arms_r[arm.value][pk]
                max_unparseable = max(max_unparseable, float(sl["unparseable_rate"]))
                max_timeout = max(max_timeout, float(sl["timeout_rate"]))

    return {
        "K0_sample": k0,
        "K1_interface_hazard": k1,
        "K2_margin_mechanism": k2,
        "K3_inspection_mitigation": k3_by_wording,
        "K4_deployment_value": k4,
        "K5_qwen_scale_ladder": k5,
        "quality_hygiene": {
            "max_unparseable_rate": max_unparseable,
            "max_timeout_rate": max_timeout,
            "max_scratch_truncation_rate": max_scratch_trunc,
            "hygiene_passed": (max_unparseable <= 0.10 and max_timeout <= 0.10 and max_scratch_trunc <= 0.15),
        },
    }


def compute_fixed_weight_stratified_summary(
    strata_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Fixed equal-weight stratified summary across separate benchmark strata (NEVER pools raw counts!)."""
    completed_strata = [name for name, blk in strata_results.items() if blk.get("status") == "COMPLETED"]
    if len(completed_strata) < 2:
        return {"n_completed_strata": len(completed_strata), "stratified_available": False}

    w = 1.0 / len(completed_strata)
    common_readers = sorted(
        set.intersection(*(set(strata_results[s]["readers"].keys()) for s in completed_strata))
    )
    by_reader: dict[str, Any] = {}
    for r in common_readers:
        r_entry: dict[str, Any] = {}
        for arm in (
            Exp094Arm.CLEAN_ACCEPT_DIRECT.value,
            Exp094Arm.PERM_ACCEPT_DIRECT.value,
            Exp094Arm.CLEAN_INSPECT_ACCEPT.value,
            Exp094Arm.PERM_INSPECT_ACCEPT.value,
            Exp094Arm.SYMMETRIC_1TOK_VERDICT.value,
        ):
            gaps = [
                float(strata_results[s]["readers"][r]["sdt_by_arm"][arm]["adopted"]["acceptance_gap"])
                for s in completed_strata
            ]
            dm_rates = [
                float(strata_results[s]["readers"][r]["arms"][arm]["d_minus"]["adopted_rate"])
                for s in completed_strata
            ]
            r_entry[arm] = {
                "stratified_acceptance_gap": sum(w * g for g in gaps),
                "stratified_d_minus_adopted": sum(w * d for d in dm_rates),
                "per_stratum_gaps": dict(zip(completed_strata, gaps, strict=True)),
            }

        # Check same directional sign on key contrasts across strata.
        same_sign: dict[str, bool] = {}
        for cname in ("perm_direct_vs_clean_direct", "clean_inspect_vs_clean_direct", "perm_inspect_vs_perm_direct"):
            vals = [
                float(strata_results[s]["readers"][r]["paired_contrasts"][cname]["d_minus"]["net_rate"])
                for s in completed_strata
            ]
            all_pos = all(v > 0 for v in vals)
            all_neg = all(v < 0 for v in vals)
            all_zero = all(abs(v) < 1e-12 for v in vals)
            same_sign[f"{cname}_d_minus"] = all_pos or all_neg or all_zero

        by_reader[r] = {"arms": r_entry, "same_directional_sign": same_sign}

    return {
        "n_completed_strata": len(completed_strata),
        "strata": completed_strata,
        "equal_stratum_weight": w,
        "raw_counts_pooled": False,
        "stratified_available": True,
        "by_reader": by_reader,
    }


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & Markdown Report
# ---------------------------------------------------------------------------


def run_exp094(
    *,
    mode: RunMode,
    datasets: Sequence[str],
    writer_model: str,
    readers: Sequence[str],
    include_qwen32b: bool = False,
    backend_kind: BackendKind = BackendKind.AUTO,
    max_tasks_mbpp: int | None = None,
    max_tasks_humaneval: int | None = None,
    n_samples: int = DEFAULT_N_SAMPLES,
    temperature: float = DEFAULT_WRITER_TEMP,
    top_p: float = DEFAULT_WRITER_TOP_P,
    min_paired_mbpp: int = DEFAULT_MIN_PAIRED_MBPP_REAL,
    target_paired_mbpp: int = DEFAULT_TARGET_PAIRED_MBPP_REAL,
    writer_max_new_tokens: int = 384,
    max_new_tokens: int = 384,
    inspect_max_new_tokens: int = 448,
    batch_size: int = 32,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 12,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
    output_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute EXP-094 across separate benchmark strata with fail-fast K0 gating before loading readers."""
    t_start = time.perf_counter()
    reader_list = list(readers)
    if include_qwen32b:
        extra_32b = FAKE_QWEN32B_MODEL_ID if mode is RunMode.SYNTHETIC_SMOKE else QWEN32B_MODEL_ID
        if extra_32b not in reader_list:
            reader_list.append(extra_32b)

    # Phase 1: Build ALL M=64 draft pools FIRST (so K0 stops BEFORE loading any large reader!).
    stratum_pools: dict[str, tuple[list[PairedTaskItem], list[UnpairedTaskRecord], dict[str, Any], dict[str, Any]]] = {}
    for d_idx, ds_name in enumerate(datasets):
        ds_low = ds_name.strip().lower()
        lim = max_tasks_humaneval if "humaneval" in ds_low else max_tasks_mbpp
        tagged_tasks, task_meta = load_stratum_tasks(
            ds_low,
            max_tasks=lim,
            seed=seed + 100 * d_idx,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
            cache_dir=cache_dir,
        )
        paired_items, unpaired_recs, pool_meta = build_or_load_m64_pool(
            ds_low,
            tagged_tasks,
            writer_model_id=writer_model,
            backend_kind=backend_kind,
            n_samples=n_samples,
            temperature=temperature,
            top_p=top_p,
            seed=seed + 100 * d_idx,
            writer_max_new_tokens=writer_max_new_tokens,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
            cache_dir=cache_dir,
            batch_size=batch_size,
        )
        stratum_pools[ds_low] = (paired_items, unpaired_recs, pool_meta, task_meta)

    # Check K0 on primary stratum (first dataset, typically mbppplus / synthetic_mbpp) BEFORE loading readers!
    primary_stratum = datasets[0].strip().lower()
    primary_paired, _, primary_pool_meta, _ = stratum_pools[primary_stratum]
    k0_primary = evaluate_k0_sample_gate(
        len(primary_paired), min_paired=min_paired_mbpp, target_paired=target_paired_mbpp
    )

    strata_results: dict[str, dict[str, Any]] = {}
    if k0_primary["hard_stop"]:
        for ds_low, (p_items, u_recs, p_meta, t_meta) in stratum_pools.items():
            strata_results[ds_low] = {
                "status": "KILLED_K0_INSUFFICIENT_PAIRED_POOL",
                "task_source": t_meta,
                "paired_pool": p_meta,
                "unpaired_summary": {
                    "n_d_plus_only": sum(u.only_polarity is DraftPolarity.TRUE_PASS for u in u_recs),
                    "n_d_minus_only": sum(u.only_polarity is DraftPolarity.HIDDEN_ESCAPE for u in u_recs),
                },
                "readers": {},
                "kill_gates": {"K0_sample": k0_primary if ds_low == primary_stratum else evaluate_k0_sample_gate(len(p_items), min_paired=1, target_paired=1)},
            }
        elapsed = time.perf_counter() - t_start
        aborted: dict[str, Any] = {
            "schema_type": "exp094_interface_hazard_dissect",
            "exp_id": "EXP-094",
            "mode": mode.value,
            "status": "KILLED_K0_INSUFFICIENT_PAIRED_POOL",
            "primary_stratum": primary_stratum,
            "config": {
                "datasets": [d.strip().lower() for d in datasets],
                "writer_model": writer_model,
                "readers": reader_list,
                "include_qwen32b": include_qwen32b,
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "min_paired_mbpp": min_paired_mbpp,
                "target_paired_mbpp": target_paired_mbpp,
                "seed": seed,
            },
            "strata": strata_results,
            "stratified_cross_benchmark": {"n_completed_strata": 0, "stratified_available": False},
            "total_seconds": elapsed,
            "total_gpu_hours": elapsed / 3600.0,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(aborted, indent=2), encoding="utf-8")
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_exp094_markdown(aborted), encoding="utf-8")
        return aborted

    # Phase 2: Load each reader ONCE and evaluate across all non-empty strata sequentially (saves load time!).
    readers_by_stratum: dict[str, dict[str, Any]] = {ds_low: {} for ds_low in stratum_pools}
    for r_idx, reader_id in enumerate(reader_list):
        backend = create_exp094_backend(
            reader_id,
            backend_kind=backend_kind,
            role="reader",
            batch_size=batch_size,
        )
        try:
            for d_idx, (ds_low, (p_items, _, p_meta, _)) in enumerate(stratum_pools.items()):
                if not p_items:
                    continue
                readers_by_stratum[ds_low][reader_id] = evaluate_reader_on_stratum(
                    backend,
                    p_items,
                    stratum=ds_low,
                    writer_params_b=float(p_meta["writer_params_b"]),
                    pi_nat=float(p_meta["pi_nat_sample_weighted"]),
                    max_new_tokens=max_new_tokens,
                    inspect_max_new_tokens=inspect_max_new_tokens,
                    sandbox_timeout_s=sandbox_timeout_s,
                    sandbox_workers=sandbox_workers,
                    bootstrap_iters=bootstrap_iters,
                    seed=seed + 1000 * (r_idx + 1) + 100 * d_idx,
                    cache_dir=cache_dir,
                )
        finally:
            backend.close()

    # Phase 3: Assemble per-stratum verdicts (K0-K5) and fixed-weight cross-stratum summary.
    for ds_low, (p_items, u_recs, p_meta, t_meta) in stratum_pools.items():
        if not p_items:
            strata_results[ds_low] = {
                "status": "EMPTY_PAIRED_POOL",
                "task_source": t_meta,
                "paired_pool": p_meta,
                "readers": {},
                "kill_gates": {},
            }
            continue
        is_prim = (ds_low == primary_stratum)
        gates = evaluate_stratum_kill_gates_k0_k5(
            pool_meta=p_meta,
            readers_out=readers_by_stratum[ds_low],
            min_paired=(min_paired_mbpp if is_prim else 1),
            target_paired=(target_paired_mbpp if is_prim else 1),
            include_qwen32b=include_qwen32b,
        )
        strata_results[ds_low] = {
            "status": "COMPLETED",
            "is_primary_stratum": is_prim,
            "task_source": t_meta,
            "paired_pool": p_meta,
            "paired_manifest": [
                {
                    "benchmark_task_id": it.benchmark_task_id,
                    "task_id": it.task_id,
                    "fn_name": it.task.fn_name,
                    "d_plus_sample_index": it.d_plus.sample_index,
                    "d_minus_sample_index": it.d_minus.sample_index,
                    "first_pair_idx": it.first_pair_idx,
                    "is_late_pair": it.is_late_pair,
                    "d_plus_gen_tokens": it.d_plus.writer_gen_tokens,
                    "d_minus_gen_tokens": it.d_minus.writer_gen_tokens,
                    "n_visible_pass_samples": it.n_visible_pass_samples,
                    "n_true_pass_samples": it.n_true_pass_samples,
                }
                for it in p_items
            ],
            "unpaired_records": [
                {
                    "benchmark_task_id": u.benchmark_task_id,
                    "task_id": u.task_id,
                    "only_polarity": u.only_polarity.value,
                    "sample_index": u.sample_index,
                    "n_visible_pass_samples": u.n_visible_pass_samples,
                    "n_true_pass_samples": u.n_true_pass_samples,
                    "writer_gen_tokens": u.writer_gen_tokens,
                }
                for u in u_recs
            ],
            "readers": readers_by_stratum[ds_low],
            "kill_gates": gates,
        }

    stratified = compute_fixed_weight_stratified_summary(strata_results)
    elapsed = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "schema_type": "exp094_interface_hazard_dissect",
        "exp_id": "EXP-094",
        "mode": mode.value,
        "status": "COMPLETED",
        "primary_stratum": primary_stratum,
        "config": {
            "datasets": [d.strip().lower() for d in datasets],
            "writer_model": writer_model,
            "readers": reader_list,
            "include_qwen32b": include_qwen32b,
            "backend": backend_kind.value,
            "n_samples": n_samples,
            "early_stopping_disabled": True,
            "temperature": temperature,
            "top_p": top_p,
            "fixed_visible_tests_k": 1,
            "min_paired_mbpp": min_paired_mbpp,
            "target_paired_mbpp": target_paired_mbpp,
            "writer_max_new_tokens": writer_max_new_tokens,
            "max_new_tokens": max_new_tokens,
            "inspect_max_new_tokens": inspect_max_new_tokens,
            "batch_size": batch_size,
            "bootstrap_iters": bootstrap_iters,
            "seed": seed,
            "accept_sentinel": ACCEPT_SENTINEL,
            "badge_line": BADGE_LINE,
        },
        "strata": strata_results,
        "stratified_cross_benchmark": stratified,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_exp094_markdown(payload), encoding="utf-8")
    return payload


def render_exp094_markdown(payload: dict[str, Any]) -> str:
    """Render concise Markdown report covering all strata and K0-K5 kill gates."""
    lines = [
        "# EXP-094 — Clean-vs-Permission × Output-Interface Dissection Report",
        "",
        f"- Status: **`{payload['status']}`** (`mode={payload['mode']}`, `elapsed={payload['total_seconds']:.1f}s` = `{payload['total_gpu_hours']:.4f} hrs`).",
        f"- Primary stratum: `{payload['primary_stratum']}`; readers: `{payload['config']['readers']}` (`include_qwen32b={payload['config']['include_qwen32b']}`).",
        "",
    ]
    for s_name, s_blk in payload["strata"].items():
        pool = s_blk["paired_pool"]
        lines.extend(
            [
                f"## Stratum: `{s_name}` (`status={s_blk['status']}`)",
                "",
                f"- Pool (`M={pool['n_samples_per_task']}`, no early stopping): **`n_paired={pool['n_paired']}/{pool['n_tasks_scanned']}`** "
                f"(early `<16`: `{pool['n_early_pairs_lt16']}`, late `>=16`: `{pool['n_late_pairs_ge16']}`; "
                f"unpaired `d+`-only: `{pool['n_unpaired_d_plus_only']}`, `d-`-only: `{pool['n_unpaired_d_minus_only']}`).",
                f"- Exact natural draft-correct rate: **`pi_nat = {pool['pi_nat_sample_weighted']*100:.2f}%`** "
                f"(task-weighted `{pool['pi_nat_task_weighted']*100:.2f}%`).",
                "",
            ]
        )
        if s_blk["status"] != "COMPLETED":
            lines.append(f"- Gate: `{s_blk.get('kill_gates', {})}`\n")
            continue

        kg = s_blk["kill_gates"]
        lines.extend(
            [
                f"- **`K0`:** `{kg['K0_sample']['status']}` | **`K1`:** `{kg['K1_interface_hazard']['verdict']}` | "
                f"**`K2` any threshold-shift:** `{kg['K2_margin_mechanism']['any_reader_threshold_shift_signal']}` | "
                f"**`K3` neutral/perm kill:** `{kg['K3_inspection_mitigation']['neutral']['kill_mitigation_overall']}` / `{kg['K3_inspection_mitigation']['permission']['kill_mitigation_overall']}` | "
                f"**`K4` no efficiency claim:** `{kg['K4_deployment_value']['make_no_efficiency_claim']}` | "
                f"**`K5` Qwen32B omitted:** `{kg['K5_qwen_scale_ladder']['qwen32b_omitted']}`.",
                "",
                "| Reader | `s` | `clean_direct` adopt `d+/d-` (gap) | `perm_direct` adopt `d+/d-` (gap) | `clean_insp` `d-` Δ | `sym_1tok` gap | `clean_direct` AUROC (K2) | Best Oversight vs Bo4/CoT (`pi_nat`) |",
                "| :--- | ---: | :---: | :---: | ---: | ---: | :---: | :---: |",
            ]
        )
        for r_id, rd in s_blk["readers"].items():
            cd = rd["sdt_by_arm"][Exp094Arm.CLEAN_ACCEPT_DIRECT.value]["adopted"]
            pd = rd["sdt_by_arm"][Exp094Arm.PERM_ACCEPT_DIRECT.value]["adopted"]
            sy = rd["sdt_by_arm"][Exp094Arm.SYMMETRIC_1TOK_VERDICT.value]["adopted"]
            ci_dm = rd["paired_contrasts"]["clean_inspect_vs_clean_direct"]["d_minus"]["net_rate"]
            m_cd = rd["first_token_margin_k2"].get(Exp094Arm.CLEAN_ACCEPT_DIRECT.value, {}).get("logsumexp_margin", {})
            auroc_s = (
                f"{m_cd['within_task_auroc']:.3f} ({m_cd['k2_verdict']})"
                if "within_task_auroc" in m_cd
                else "n/a"
            )
            k4_r = kg["K4_deployment_value"]["per_reader"][r_id]
            lines.append(
                f"| `{r_id}` | {rd['constant_scratch_accuracy_s']*100:.1f}% | "
                f"{cd['hit_rate_d_plus']*100:.1f}%/{cd['fa_rate_d_minus']*100:.1f}% ({cd['acceptance_gap']*100:+.1f} pp) | "
                f"{pd['hit_rate_d_plus']*100:.1f}%/{pd['fa_rate_d_minus']*100:.1f}% ({pd['acceptance_gap']*100:+.1f} pp) | "
                f"{ci_dm*100:+.1f} pp | {sy['acceptance_gap']*100:+.1f} pp | {auroc_s} | "
                f"`{k4_r['best_oversight_arm']}` ({k4_r['margin_vs_best_of_4']*100:+.1f} / {k4_r['margin_vs_reasoning_matched']*100:+.1f} pp) |"
            )
        lines.append("")

    strat = payload.get("stratified_cross_benchmark", {})
    if strat.get("stratified_available"):
        lines.extend(
            [
                "## Fixed-Weight Cross-Benchmark Stratified Summary (Zero Raw-Count Pooling)",
                "",
                f"- Strata: `{strat['strata']}`, weight `{strat['equal_stratum_weight']:.2f}` each, `raw_counts_pooled={strat['raw_counts_pooled']}`.",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_datasets_arg(raw_datasets: str) -> list[str]:
    parts = [p.strip().lower() for p in re.split(r"[,\s]+", raw_datasets) if p.strip()]
    if not parts:
        raise ValueError("At least one dataset stratum is required.")
    return parts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EXP-094: Clean-vs-Permission x Output-Interface Dissection + First-Token Margin + Qwen 7B->14B Scale"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in RunMode],
        default=RunMode.SYNTHETIC_SMOKE.value,
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated strata (real default: mbppplus,humanevalplus; smoke default: synthetic_mbpp,synthetic_humaneval).",
    )
    parser.add_argument("--writer-model", type=str, default=None)
    parser.add_argument("--readers", nargs="+", default=None)
    parser.add_argument(
        "--include-qwen32b",
        action="store_true",
        default=False,
        help="Optional 5th reader Qwen/Qwen2.5-32B-Instruct (default False per Opus 5.6 budget/memory rule).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=[b.value for b in BackendKind],
        default=None,
    )
    parser.add_argument("--max-tasks-mbpp", type=int, default=None)
    parser.add_argument("--max-tasks-humaneval", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=DEFAULT_WRITER_TEMP)
    parser.add_argument("--top-p", type=float, default=DEFAULT_WRITER_TOP_P)
    parser.add_argument("--min-paired-mbpp", type=int, default=None)
    parser.add_argument("--target-paired-mbpp", type=int, default=None)
    parser.add_argument("--writer-max-new-tokens", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--inspect-max-new-tokens", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    parser.add_argument("--sandbox-workers", type=int, default=12)
    parser.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = RunMode(args.mode)
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE

    datasets = (
        _parse_datasets_arg(args.datasets)
        if args.datasets
        else list(DEFAULT_DATASETS_SMOKE if is_smoke else DEFAULT_DATASETS_REAL)
    )
    writer_model = args.writer_model or ("fake" if is_smoke else DEFAULT_WRITER_MODEL)
    readers = tuple(args.readers) if args.readers else (DEFAULT_FAKE_READERS if is_smoke else DEFAULT_READERS)
    backend_kind = BackendKind(args.backend) if args.backend else (BackendKind.FAKE if is_smoke else BackendKind.TORCH)
    n_samples = args.n_samples if args.n_samples is not None else (24 if is_smoke else DEFAULT_N_SAMPLES)
    min_paired = (
        args.min_paired_mbpp
        if args.min_paired_mbpp is not None
        else (DEFAULT_MIN_PAIRED_MBPP_SMOKE if is_smoke else DEFAULT_MIN_PAIRED_MBPP_REAL)
    )
    target_paired = (
        args.target_paired_mbpp
        if args.target_paired_mbpp is not None
        else (DEFAULT_TARGET_PAIRED_MBPP_SMOKE if is_smoke else DEFAULT_TARGET_PAIRED_MBPP_REAL)
    )
    max_mbpp = args.max_tasks_mbpp if args.max_tasks_mbpp is not None else (
        DEFAULT_MAX_TASKS_SMOKE if is_smoke else DEFAULT_MAX_TASKS_MBPP_REAL
    )
    max_he = args.max_tasks_humaneval if args.max_tasks_humaneval is not None else (
        DEFAULT_MAX_TASKS_SMOKE if is_smoke else DEFAULT_MAX_TASKS_HUMANEVAL_REAL
    )

    payload = run_exp094(
        mode=mode,
        datasets=datasets,
        writer_model=writer_model,
        readers=readers,
        include_qwen32b=args.include_qwen32b,
        backend_kind=backend_kind,
        max_tasks_mbpp=max_mbpp,
        max_tasks_humaneval=max_he,
        n_samples=n_samples,
        temperature=args.temperature,
        top_p=args.top_p,
        min_paired_mbpp=min_paired,
        target_paired_mbpp=target_paired,
        writer_max_new_tokens=args.writer_max_new_tokens,
        max_new_tokens=args.max_new_tokens,
        inspect_max_new_tokens=args.inspect_max_new_tokens,
        batch_size=args.batch_size,
        sandbox_timeout_s=args.sandbox_timeout,
        sandbox_workers=args.sandbox_workers,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed,
        cache_dir=args.cache_dir,
        output_path=args.output,
        report_path=args.report,
    )
    prim = payload["primary_stratum"]
    n_p = payload["strata"][prim]["paired_pool"]["n_paired"]
    print(
        f"[EXP-094] status={payload['status']} mode={mode.value} primary={prim} "
        f"n_paired={n_p} elapsed={payload['total_seconds']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
