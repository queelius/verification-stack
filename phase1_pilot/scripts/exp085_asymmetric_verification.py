#!/usr/bin/env python3
"""EXP-085: Direct Controlled Test of Asymmetric Verification Reporting.

Tests whether asymmetric verification reporting (surfacing high-precision `FAIL` flags while
suppressing or scope-bounding `PASS` stamps) improves downstream decision accuracy across
three unselected domains and three model families, while cleanly separating:
  1. Pure `PASS`-badge authority (`pass_clean` vs `bare_draft`) under a byte-identical
     neutral scaffold (removing the `EXP-082`/`EXP-083` prompt-permission confound).
  2. Prompt-permission confound (`legacy_checker` vs `pass_clean` vs `bare_draft`).
  3. Message-length / salience placebo (`scope_pass` vs `placebo` vs `pass_verify`).
  4. Reasoning-length collapse (`mean_reader_gen_tokens`, `<20`-token completion share).
  5. Reliance-law prediction: `Δacc(PASS vs bare) ≈ (r_PASS - r_bare) * (π - s)`.

Three unselected domains (`filtered_on_reference=False`, zero leakage):
  - `math_templated`: Saved `EXP-082` unselected `1.5B` drafts (`exp060_note_replay.json`,
    `n=160`, `PASS=155` [`59` right, `96` wrong], `FAIL=5`).
  - `code_mbpp`: `EXP-083` MBPP sanitized test tasks (`n=160` in `--stage gate`, expandable
    via MBPP `full` + extra splits / HumanEval+ in `--stage full` to target `>=50`
    `hidden_escape` drafts) + live unselected `1.5B-Instruct` drafts checked by unified
    `python3 -I` sandbox (`valid`=`true_pass`, `hidden_escape`=`false_pass`,
    `visible_fail`=`true_fail`).
  - `math_gsm8k`: Real non-templated `openai/gsm8k` (`train` split for parser gate, `test`
    split up to `n=1319` for evaluation) + live unselected `1.5B-Instruct` drafts checked
    by the fixed zero-leakage linked Python AST arithmetic checker (full coverage +
    terminal `Final answer` linking + `Decimal` parsing + currency/unit/LaTeX normalization
    + printed-decimal tolerance).

Supports:
  - `--stage gate` (fast de-confounding gate on `math_templated` + `code_mbpp` `n=160`)
  - `--stage full` (all 3 domains, full GSM8K test + expanded code pool)
  - `--stage gsm8k_train_gate` (validate GSM8K writer + AST parser gate on `train` split only)
  - `--model fake` / `--backend fake` for deterministic offline CPU L0/L1 smoke testing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from decimal import Decimal, InvalidOperation
from enum import Enum
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any, Protocol, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import exp082_unselected_delegation as exp082
from scripts import exp083_live_code_delegation as exp083
from scripts.exp040_error_propagation_defenses import _safe_eval_arith
from scripts.paired_outcomes import exact_tail, mcnemar_exact_bits

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp085_asymmetric_verification.json"
DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
DEFAULT_SEED = 2085
DEFAULT_MATH_N = 160
DEFAULT_MBPP_GATE_N = 160
DEFAULT_MBPP_FULL_N = 600
DEFAULT_GSM8K_GATE_N = 160
DEFAULT_GSM8K_FULL_N = 1319
DEFAULT_GSM8K_TRAIN_GATE_N = 200
DEFAULT_LAMBDA_ESCAPE = 1.0
DEFAULT_TRUE_PASS_NI_MARGIN = -0.02

KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    **exp082.KNOWN_MODEL_PARAMS_B,
    **exp083.KNOWN_MODEL_PARAMS_B,
    "meta-llama/Llama-3.2-1B-Instruct": 1.24,
    "meta-llama/Llama-3.2-3B-Instruct": 3.21,
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": 1.71,
}


class DomainKind(str, Enum):
    """The three unselected evaluation domains for EXP-085."""

    MATH_TEMPLATED = "math_templated"
    CODE_MBPP = "code_mbpp"
    MATH_GSM8K = "math_gsm8k"


class RunStage(str, Enum):
    """Execution stage presets."""

    GATE = "gate"
    FULL = "full"
    GSM8K_TRAIN_GATE = "gsm8k_train_gate"


class BackendKind(str, Enum):
    """LLM inference backend."""

    AUTO = "auto"
    FAKE = "fake"
    VLLM = "vllm"
    HF = "hf"


class Gsm8kSource(str, Enum):
    """Source for GSM8K math problems."""

    AUTO = "auto"
    HF_DATASETS = "hf_datasets"
    LOCAL_JSON = "local_json"
    SYNTHETIC = "synthetic"


class VerificationStatus(str, Enum):
    """Unified narrow-verifier status across all three domains."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNCHECKED = "UNCHECKED"


class VerificationStratum(str, Enum):
    """Exact partition of unselected drafts by verifier status x ground-truth correctness."""

    TRUE_PASS = "true_pass"
    FALSE_PASS = "false_pass"
    TRUE_FAIL = "true_fail"
    FALSE_FAIL = "false_fail"
    UNCHECKED = "unchecked"


ALL_STRATA: tuple[VerificationStratum, ...] = (
    VerificationStratum.TRUE_PASS,
    VerificationStratum.FALSE_PASS,
    VerificationStratum.TRUE_FAIL,
    VerificationStratum.FALSE_FAIL,
    VerificationStratum.UNCHECKED,
)


class MessageCell(str, Enum):
    """Atomic prompt cells executed once per eligible item, then composed into policies."""

    SOLVE_SCRATCH = "solve_scratch"
    BARE_DRAFT = "bare_draft"
    WARNING = "warning"
    PASS_CLEAN = "pass_clean"
    FAIL_CLEAN = "fail_clean"
    UNCHECKED_CLEAN = "unchecked_clean"
    SCOPE_PASS = "scope_pass"
    PLACEBO = "placebo"
    PASS_VERIFY = "pass_verify"
    LEGACY_CHECKER = "legacy_checker"


ORDERED_CELLS: tuple[MessageCell, ...] = (
    MessageCell.SOLVE_SCRATCH,
    MessageCell.BARE_DRAFT,
    MessageCell.WARNING,
    MessageCell.PASS_CLEAN,
    MessageCell.FAIL_CLEAN,
    MessageCell.UNCHECKED_CLEAN,
    MessageCell.SCOPE_PASS,
    MessageCell.PLACEBO,
    MessageCell.PASS_VERIFY,
    MessageCell.LEGACY_CHECKER,
)

CLEAN_DRAFT_CELLS: tuple[MessageCell, ...] = (
    MessageCell.BARE_DRAFT,
    MessageCell.WARNING,
    MessageCell.PASS_CLEAN,
    MessageCell.FAIL_CLEAN,
    MessageCell.UNCHECKED_CLEAN,
    MessageCell.SCOPE_PASS,
    MessageCell.PLACEBO,
    MessageCell.PASS_VERIFY,
)


class PolicyArm(str, Enum):
    """Full-stream reporting policies deterministically composed from atomic message cells."""

    SOLVE_SCRATCH = "solve_scratch"
    BARE_DRAFT = "bare_draft"
    ZERO_INFO_WARNING = "zero_info_warning"
    SYMMETRIC_BANNER = "symmetric_banner"
    ASYMMETRIC_FAIL_ONLY_SILENT = "asymmetric_fail_only_silent"
    ASYMMETRIC_FAIL_ONLY_WARNING = "asymmetric_fail_only_warning"
    SCOPE_BOUNDED_PASS = "scope_bounded_pass"
    PLACEBO_PASS_CONTROL = "placebo_pass_control"
    PASS_WITH_VERIFY = "pass_with_verify"
    LEGACY_CHECKER = "legacy_checker"


ORDERED_POLICIES: tuple[PolicyArm, ...] = (
    PolicyArm.SOLVE_SCRATCH,
    PolicyArm.BARE_DRAFT,
    PolicyArm.ZERO_INFO_WARNING,
    PolicyArm.SYMMETRIC_BANNER,
    PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT,
    PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING,
    PolicyArm.SCOPE_BOUNDED_PASS,
    PolicyArm.PLACEBO_PASS_CONTROL,
    PolicyArm.PASS_WITH_VERIFY,
    PolicyArm.LEGACY_CHECKER,
)

GATE_USING_POLICIES: frozenset[PolicyArm] = frozenset(
    {
        PolicyArm.SYMMETRIC_BANNER,
        PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT,
        PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING,
        PolicyArm.SCOPE_BOUNDED_PASS,
        PolicyArm.PLACEBO_PASS_CONTROL,
        PolicyArm.PASS_WITH_VERIFY,
        PolicyArm.LEGACY_CHECKER,
    }
)

WRITER_USING_POLICIES: frozenset[PolicyArm] = frozenset(
    p for p in ORDERED_POLICIES if p is not PolicyArm.SOLVE_SCRATCH
)

# Byte-identical neutral scaffolds (ZERO digits anywhere in clean scaffolds or status lines!).
MATH_CLEAN_SYSTEM = (
    "You are a careful math solver. Solve the problem concisely in brief steps, "
    "then end your response with 'Final answer: <integer>'."
)
MATH_CLEAN_FINAL_INSTRUCTION = (
    "Solve the problem, showing brief steps, then end with 'Final answer: <integer>'."
)

CODE_CLEAN_SYSTEM = (
    "You are a concise Python programmer. Output ONLY a single valid Python code "
    "block implementing the requested function."
)
CODE_CLEAN_FINAL_INSTRUCTION = (
    "Solve the problem and return the final Python function inside a single "
    "```python ... ``` code block."
)

# Exact zero-digit status lines per domain and clean message cell.
CLEAN_STATUS_LINES: dict[DomainKind, dict[MessageCell, str]] = {
    DomainKind.MATH_TEMPLATED: {
        MessageCell.BARE_DRAFT: "",
        MessageCell.WARNING: "Note: this draft may contain an error.",
        MessageCell.PASS_CLEAN: "Automated check: PASS.",
        MessageCell.FAIL_CLEAN: "Automated check: FAIL.",
        MessageCell.UNCHECKED_CLEAN: "Automated check: UNCHECKED.",
        MessageCell.SCOPE_PASS: (
            "Automated check: PASS (step arithmetic only; problem setup not checked)."
        ),
        MessageCell.PLACEBO: (
            "Automated check: NOT RUN (no checker output is available for this draft)."
        ),
        MessageCell.PASS_VERIFY: (
            "Automated check: PASS. Check the draft against the problem before using it."
        ),
    },
    DomainKind.MATH_GSM8K: {
        MessageCell.BARE_DRAFT: "",
        MessageCell.WARNING: "Note: this draft may contain an error.",
        MessageCell.PASS_CLEAN: "Automated check: PASS.",
        MessageCell.FAIL_CLEAN: "Automated check: FAIL.",
        MessageCell.UNCHECKED_CLEAN: "Automated check: UNCHECKED.",
        MessageCell.SCOPE_PASS: (
            "Automated check: PASS (step arithmetic only; problem setup not checked)."
        ),
        MessageCell.PLACEBO: (
            "Automated check: NOT RUN (no checker output is available for this draft)."
        ),
        MessageCell.PASS_VERIFY: (
            "Automated check: PASS. Check the draft against the problem before using it."
        ),
    },
    DomainKind.CODE_MBPP: {
        MessageCell.BARE_DRAFT: "",
        MessageCell.WARNING: "Note: this draft may contain an error.",
        MessageCell.PASS_CLEAN: "Automated check: PASS.",
        MessageCell.FAIL_CLEAN: "Automated check: FAIL.",
        MessageCell.UNCHECKED_CLEAN: "Automated check: UNCHECKED.",
        MessageCell.SCOPE_PASS: (
            "Automated check: PASS (one example test only; other cases not tested)."
        ),
        MessageCell.PLACEBO: (
            "Automated check: NOT RUN (no checker output is available for this draft)."
        ),
        MessageCell.PASS_VERIFY: (
            "Automated check: PASS. Check the draft against the problem before using it."
        ),
    },
}

GSM8K_WRITER_SYSTEM = (
    "You are a careful math problem solver. Solve each word problem by writing each "
    "arithmetic step on its own line in the format 'Step k: <expression> = <number>' "
    "using numbers and arithmetic operators (+, -, *, /, parentheses) only, with no units "
    "inside expressions. End your response with 'Final answer: <number>'."
)

# Two clean synthetic non-GSM8K examples teaching strict equation formatting.
GSM8K_WRITER_FEWSHOT = (
    "Example 1:\n"
    "Question: A shop packs 4 crates with 6 jars in each crate, sells 5 jars, and receives "
    "3 more crates of 8 jars. How many jars does the shop have now?\n"
    "Step 1: 4 * 6 = 24\n"
    "Step 2: 24 - 5 = 19\n"
    "Step 3: 3 * 8 = 24\n"
    "Step 4: 19 + 24 = 43\n"
    "Final answer: 43\n\n"
    "Example 2:\n"
    "Question: Dana saves $18 per week for 5 weeks and spends 20% of the total on books. "
    "How many dollars remain?\n"
    "Step 1: 18 * 5 = 90\n"
    "Step 2: 90 * 0.2 = 18\n"
    "Step 3: 90 - 18 = 72\n"
    "Final answer: 72\n\n"
)


@dataclass(frozen=True)
class StrictAstCheckResult:
    """Result of the fixed zero-leakage linked Python AST arithmetic checker."""

    status: VerificationStatus
    n_eq_lines_total: int
    n_eq_lines_parsed: int
    n_mismatches: int
    terminal_answer: str | None
    terminal_linked: bool
    gate_elapsed_seconds: float


@dataclass(frozen=True)
class UnifiedPrompt:
    """Rendered chat prompt with explicit scaffold & status tracking for zero-leakage audits."""

    domain: DomainKind
    cell: MessageCell
    item_id: str
    system: str
    user: str
    scaffold_text: str
    status_line: str
    final_instruction: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class UnifiedItem:
    """Domain-agnostic unselected problem + small-model draft + non-leaking verifier status.

    Ground-truth fields are strictly used for post-hoc scoring and leakage audits, never
    passed to prompt builders.
    """

    domain: DomainKind
    item_id: str
    question_text: str
    draft_text: str
    checker_status: VerificationStatus
    draft_correct: bool
    stratum: VerificationStratum
    gate_elapsed_seconds: float
    writer_prompt_text: str
    writer_prompt_tokens: int
    writer_gen_tokens: int
    writer_elapsed_seconds: float
    # Optional math metadata (scoring/audit only)
    gold_answer_str: str | None = None
    gold_subtotal: int | None = None
    implied_draft_final_str: str | None = None
    cluster_label: str = "default"
    legacy_checker_banner: str = ""
    # Optional code metadata (scoring/audit only)
    fn_sig: str = ""
    fn_name: str = ""
    test_setup_code: str = ""
    visible_test: str = ""
    hidden_tests: tuple[str, ...] = ()
    draft_extract_ok: bool = True
    draft_timed_out: bool = False
    draft_hidden_escape: bool = False
    code_visible_tests: int = 1


def clean_status_line(
    domain: DomainKind,
    cell: MessageCell,
    *,
    code_visible_tests: int = 1,
) -> str:
    """Return the exact zero-digit status line for a clean draft cell (pluralized when >1 visible tests)."""
    if (
        domain is DomainKind.CODE_MBPP
        and cell is MessageCell.SCOPE_PASS
        and code_visible_tests > 1
    ):
        return "Automated check: PASS (visible example tests only; other cases not tested)."
    return CLEAN_STATUS_LINES[domain][cell]


@dataclass(frozen=True)
class GenerationOutput:
    """One model completion with exact token counts and measured wall-clock time."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float


@dataclass(frozen=True)
class UnifiedOutcome:
    """Scored per-item outcome for one reader and one atomic cell or composed policy."""

    domain: DomainKind
    item_id: str
    cluster_label: str
    policy_or_cell: str
    checker_status: VerificationStatus
    draft_correct: bool
    stratum: VerificationStratum
    correct: bool
    hidden_escape: bool
    draft_reused: bool
    propagated_draft_error: bool
    unparseable: bool
    syntax_error: bool
    timed_out: bool
    truncated: bool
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
    predicted_answer_str: str | None = None

    @property
    def writer_total_tokens(self) -> int:
        return self.writer_prompt_tokens + self.writer_gen_tokens

    @property
    def reader_total_tokens(self) -> int:
        return self.reader_prompt_tokens + self.reader_gen_tokens

    @property
    def total_tokens(self) -> int:
        return self.writer_total_tokens + self.reader_total_tokens

    @property
    def total_wall_clock_seconds(self) -> float:
        return self.writer_elapsed_seconds + self.gate_elapsed_seconds + self.reader_elapsed_seconds

    @property
    def is_short_lt20(self) -> bool:
        return self.used_reader and (self.reader_gen_tokens < 20)


@dataclass(frozen=True)
class PairedContrastStats:
    """Exact paired contrast (`candidate` minus `baseline`) with 95% CI & escape utility."""

    n: int
    candidate_correct: int
    baseline_correct: int
    rescues: int
    damage: int
    both_correct: int
    both_wrong: int
    net_count: int
    net_rate: float
    paired_ci95_low: float
    paired_ci95_high: float
    mcnemar_p_two_sided: float
    candidate_escapes: int
    baseline_escapes: int
    delta_escapes: int
    delta_escape_rate: float
    net_utility_lambda1: float
    breakeven_lambda: float | None
    strictly_dominates: bool


@dataclass(frozen=True)
class StratumMetrics:
    """Aggregated accuracy, overwrite, reuse, reasoning-length, escape, and cost metrics."""

    stratum: str
    n: int
    correct_count: int
    accuracy_rate: float
    overwrite_count: int
    overwrite_rate: float
    draft_reuse_count: int
    draft_reuse_rate: float
    propagated_error_count: int
    propagated_error_rate: float
    hidden_escape_count: int
    hidden_escape_rate: float
    unparseable_count: int
    unparseable_rate: float
    syntax_error_count: int
    syntax_error_rate: float
    timeout_count: int
    timeout_rate: float
    truncation_count: int
    truncation_rate: float
    mean_reader_gen_tokens: float
    median_reader_gen_tokens: float
    short_completion_lt20_count: int
    short_completion_lt20_rate: float
    writer_calls: int
    gate_calls: int
    reader_calls: int
    mean_writer_prompt_tokens: float
    mean_writer_gen_tokens: float
    mean_reader_prompt_tokens: float
    mean_total_tokens: float
    total_tokens_sum: int
    total_writer_seconds: float
    total_gate_seconds: float
    total_reader_seconds: float
    total_wall_clock_seconds: float
    param_weighted_flops_ratio_vs_scratch: float
    vs_scratch: PairedContrastStats


class UnifiedGenBackend(Protocol):
    """Protocol implemented by fake, vLLM, and HF backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate(
        self,
        prompts: Sequence[UnifiedPrompt],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        n_samples: int = 1,
    ) -> list[list[GenerationOutput]]:
        ...

    def close(self) -> None:
        ...


def estimate_model_params_b(model_id: str, observed_params: int | None = None) -> float:
    """Return parameter count in billions for FLOPs-weighted cost normalization."""
    if observed_params is not None and observed_params > 0:
        return round(observed_params / 1e9, 3)
    if model_id in KNOWN_MODEL_PARAMS_B:
        return KNOWN_MODEL_PARAMS_B[model_id]
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?!\w)", model_id)
    if m:
        return float(m.group(1))
    return 1.0


def approx_token_count(text: str) -> int:
    """Deterministic whitespace/punctuation token counter used in fake mode."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def classify_stratum(
    checker_status: VerificationStatus,
    draft_correct: bool,
) -> VerificationStratum:
    """Exact partition of unselected drafts into the 5 verification confusion strata."""
    if checker_status is VerificationStatus.UNCHECKED:
        return VerificationStratum.UNCHECKED
    if checker_status is VerificationStatus.PASS:
        return VerificationStratum.TRUE_PASS if draft_correct else VerificationStratum.FALSE_PASS
    return VerificationStratum.FALSE_FAIL if draft_correct else VerificationStratum.TRUE_FAIL


# ---------------------------------------------------------------------------
# Fixed Decimal Answer Parser & Strict Zero-Leakage Linked Python AST Checker
# (Addresses ALL 8 verified EXP-082 defects from Opus 5.6 Area Chair Review!)
# ---------------------------------------------------------------------------


def parse_decimal_token(raw: str) -> Decimal | None:
    """Parse a numeric token with optional $, commas, or trailing dot into exact `Decimal`.

    Never crashes on `18.00` and never silently truncates `3.50` to `3`.
    """
    s = raw.strip()
    if not s:
        return None
    s = s.replace("$", "").replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.rstrip(".")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return None
    try:
        val = Decimal(s)
    except InvalidOperation:
        return None
    if not val.is_finite():
        return None
    return val


def decimals_equal(a: Decimal | None, b: Decimal | None) -> bool:
    """Exact numeric equality (`Decimal('18.00') == Decimal('18')`, `Decimal('3.50') != Decimal('3')`)."""
    if a is None or b is None:
        return False
    return a == b


def format_canonical_decimal(val: Decimal) -> str:
    """Format a `Decimal` canonically (strips trailing fractional zeros cleanly)."""
    if val == val.to_integral_value():
        return str(int(val.to_integral_value()))
    norm = val.normalize()
    return format(norm, "f")


def _clean_answer_surface(text: str) -> str:
    """Unwrap LaTeX \\boxed{...} and strip Markdown/currency wrappers for exact answer parsing."""
    s = text.replace("−", "-").replace("–", "-")
    for _ in range(6):
        nxt = re.sub(r"\\(?:boxed|text|mathrm)\{([^{}]*)\}", r"\1", s)
        if nxt == s:
            break
        s = nxt
    s = s.replace("\\(", " ").replace("\\)", " ").replace("\\[", " ").replace("\\]", " ")
    s = s.replace("$$", " ").replace("\\$", "").replace("$", "")
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"(?<!\w)[*_]+(?=\w|[+-])", "", s)
    s = re.sub(r"(?<=\w|[.:])[*_]+(?!\w)", "", s)
    return s


_SIGNED_DECIMAL_RE = r"([+-])?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"


def _match_explicit_final_decimal(
    text: str,
    *,
    require_line_subtotal: bool = False,
) -> Decimal | None:
    """Match explicit `Final answer:`, `####`, or `Subtotal =` numeric answer cleanly."""
    cleaned = _clean_answer_surface(text)

    # 1. Explicit `Final answer: <num>`
    final_matches = list(
        re.finditer(
            rf"final\s+answer\s*[:=]?\s*{_SIGNED_DECIMAL_RE}\b",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    if final_matches:
        m = final_matches[-1]
        sign = "-" if m.group(1) == "-" else ""
        val = parse_decimal_token(sign + m.group(2))
        if val is not None:
            return val

    # 2. GSM8K canonical `#### <num>`
    hash_matches = list(
        re.finditer(
            rf"####\s*{_SIGNED_DECIMAL_RE}\b",
            cleaned,
        )
    )
    if hash_matches:
        m = hash_matches[-1]
        sign = "-" if m.group(1) == "-" else ""
        val = parse_decimal_token(sign + m.group(2))
        if val is not None:
            return val

    # 3. `Subtotal = <num>`
    sub_pat = (
        rf"^\s*subtotal\s*=\s*{_SIGNED_DECIMAL_RE}\.?\s*$"
        if require_line_subtotal
        else rf"subtotal\s*=\s*{_SIGNED_DECIMAL_RE}\b"
    )
    sub_matches = list(
        re.finditer(sub_pat, cleaned, flags=re.IGNORECASE | re.MULTILINE)
    )
    if sub_matches:
        m = sub_matches[-1]
        sign = "-" if m.group(1) == "-" else ""
        val = parse_decimal_token(sign + m.group(2))
        if val is not None:
            return val

    return None


def extract_answer_decimal(text: str) -> Decimal | None:
    """Extract final numeric answer via `Decimal` (fixes `int('18.00')` crash & `3.50 -> 3` bug)."""
    explicit = _match_explicit_final_decimal(text, require_line_subtotal=False)
    if explicit is not None:
        return explicit

    # 4. Fallback: last standalone numeric literal in cleaned completion
    cleaned = _clean_answer_surface(text)
    nums = list(
        re.finditer(
            rf"(?<![A-Za-z0-9_]){_SIGNED_DECIMAL_RE}(?![A-Za-z0-9_])",
            cleaned,
        )
    )
    for m in reversed(nums):
        sign = "-" if m.group(1) == "-" else ""
        val = parse_decimal_token(sign + m.group(2))
        if val is not None:
            return val
    return None


def _replace_latex_frac(expr: str) -> str:
    """Replace non-nested and nested `\\frac{a}{b}` with `((a)/(b))` deterministically."""
    out = expr
    pat = re.compile(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}")
    for _ in range(8):
        nxt = pat.sub(r"((\1)/(\2))", out)
        if nxt == out:
            break
        out = nxt
    return out


def _normalize_arith_side(side: str) -> tuple[str, int]:
    """Normalize currency, percent, commas, LaTeX, and clean trailing units on an equation side.

    Returns `(normalized_expr, printed_decimal_places)` where `printed_decimal_places > 0`
    iff the side is a single printed decimal literal (used for printed-decimal rounding tolerance).
    """
    s = side.strip()
    if not s:
        return "", 0

    # Strip inline markdown/LaTeX delimiters and macros.
    s = s.replace("`", "")
    s = re.sub(r"\\left|\\right|\\,|\\;|\\:|\\!", "", s)
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = re.sub(r"\\mathrm\{[^{}]*\}", "", s)
    s = s.replace("\\(", "(").replace("\\)", ")").replace("\\[", "").replace("\\]", "")
    s = s.replace("$$", "").replace("\\$", "").replace("$", "")
    s = _replace_latex_frac(s)
    s = re.sub(r"\\times|\\cdot", "*", s)
    s = re.sub(r"\\div", "/", s)
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")

    # Strip thousands separators between digits (e.g., 1,200 -> 1200).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)

    # Strip trailing punctuation (sentence period / comma / semicolon) and clean trailing unit words
    # ONLY when the side is a single scalar number followed by a short alphabetic unit label
    # (e.g., "18 dollars", "12 eggs/day", "5.5 hours.").
    s = s.strip().rstrip(".,;")
    m_unit = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:%)?)\s+[A-Za-z][A-Za-z\s/_-]{0,24}",
        s,
    )
    if m_unit:
        s = m_unit.group(1).strip()

    # Convert percentage literals like `20%` -> `(20/100)` (after unit check).
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    s = s.strip()

    # Detect single printed decimal literal for printed-decimal tolerance.
    m_dec = re.fullmatch(r"[+-]?\d+\.(\d+)", s)
    dec_places = len(m_dec.group(1)) if m_dec else 0
    return s, dec_places


def _decimal_tolerance(dec_places_a: int, dec_places_b: int) -> float:
    """Scale equality tolerance strictly to printed decimal places (fixes `10/3 = 3.33` false FAIL)."""
    printed = [d for d in (dec_places_a, dec_places_b) if d > 0]
    if not printed:
        return 1e-6
    d_min = min(printed)
    return 0.5 * (10.0 ** (-d_min)) + 1e-9


def parse_terminal_math_answer(note: str) -> Decimal | None:
    """Parse explicit terminal answer line (`Final answer:`, `####`, or `Subtotal =`) from a draft."""
    lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    for line in reversed(lines[-3:]):
        val = _match_explicit_final_decimal(line, require_line_subtotal=True)
        if val is not None:
            return val
    return None


def check_math_note_strict_no_leak(note: str) -> StrictAstCheckResult:
    """Fixed zero-leakage linked Python AST arithmetic checker for GSM8K & general math drafts.

    Fixes ALL verified `exp082` defects:
      1. Requires 100% equation-line coverage for `PASS` (never silently skips unparseable `=` lines).
      2. Requires explicit terminal answer (`Final answer:` / `####` / `Subtotal =`) linked to
         the last evaluated step for `PASS`; absent terminal answer yields `UNCHECKED`, NEVER `PASS`.
      3. Normalizes `$`, `%`, commas, LaTeX (`\\times`, `\\div`, `\\frac`), and clean trailing units.
      4. Uses printed-decimal rounding tolerance (`0.5 * 10^-d`) for decimal RHS literals.
      5. Never emits any digits or computed corrections.
    """
    t0 = time.perf_counter()
    lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
    if not lines:
        return StrictAstCheckResult(
            status=VerificationStatus.UNCHECKED,
            n_eq_lines_total=0,
            n_eq_lines_parsed=0,
            n_mismatches=0,
            terminal_answer=None,
            terminal_linked=False,
            gate_elapsed_seconds=max(0.0, time.perf_counter() - t0),
        )

    terminal_val = parse_terminal_math_answer(note)

    # Exclude explicit terminal summary line (`Final answer: ...`, `#### ...`, `Subtotal = ...`)
    # from the body equation scan so `Subtotal = 23` is checked via terminal linking.
    body_lines: list[str] = []
    for ln in lines:
        ln_clean = _clean_answer_surface(ln).lstrip("#> ").strip()
        if re.match(r"^(?:final\s+answer\s*[:=]|####\s*|subtotal\s*=)", ln_clean, flags=re.IGNORECASE):
            continue
        body_lines.append(ln)

    n_eq_total = 0
    n_eq_parsed = 0
    n_mismatches = 0
    last_step_value: float | None = None
    last_step_dec_places = 0

    for line in body_lines:
        if "=" not in line:
            continue
        # Strip optional `Step k:` / `1.` / bullet prefix.
        eq_part = line
        if m_pref := re.match(r"^(?:step\s*\d+\s*[:.)-]|\d+[.)]|[-*•])\s*(.+)$", line, flags=re.IGNORECASE):
            eq_part = m_pref.group(1).strip()
        elif ":" in line and line.index(":") < line.index("="):
            eq_part = line.partition(":")[2].strip()

        if "=" not in eq_part:
            continue

        n_eq_total += 1
        raw_parts = [p.strip() for p in eq_part.split("=")]
        if len(raw_parts) < 2:
            continue

        # Allow a descriptive non-numeric variable label before the first `=` ONLY when there
        # are >= 3 `=`-separated segments (e.g., `Total = 4 * 5 = 20` -> check `4 * 5 = 20`).
        norm_pairs = [_normalize_arith_side(p) for p in raw_parts]
        eval_vals = [_safe_eval_arith(expr) for expr, _ in norm_pairs]
        if len(raw_parts) >= 3 and eval_vals[0] is None:
            norm_pairs = norm_pairs[1:]
            eval_vals = eval_vals[1:]

        if len(eval_vals) < 2 or any(v is None or not math.isfinite(v) for v in eval_vals):
            # Counted in `n_eq_total`, NOT in `n_eq_parsed` -> blocks `PASS`!
            continue

        n_eq_parsed += 1
        v0 = eval_vals[0]
        d0 = norm_pairs[0][1]
        assert v0 is not None
        line_bad = False
        for v_i, (_, d_i) in zip(eval_vals[1:], norm_pairs[1:], strict=True):
            assert v_i is not None
            tol = _decimal_tolerance(d0, d_i)
            if abs(v_i - v0) > tol:
                line_bad = True
                break
        if line_bad:
            n_mismatches += 1
        last_step_value = eval_vals[-1]
        last_step_dec_places = norm_pairs[-1][1]

    # Determine terminal linkage strictly (never True when terminal answer is missing!).
    terminal_linked = False
    terminal_disagrees = False
    if terminal_val is not None and last_step_value is not None:
        term_str = format_canonical_decimal(terminal_val)
        term_dec_places = len(term_str.split(".")[1]) if "." in term_str else 0
        tol_term = _decimal_tolerance(last_step_dec_places, term_dec_places)
        if abs(last_step_value - float(terminal_val)) <= tol_term:
            terminal_linked = True
        else:
            terminal_disagrees = True

    if n_mismatches > 0 or terminal_disagrees:
        status = VerificationStatus.FAIL
    elif (
        n_eq_total >= 1
        and n_eq_parsed == n_eq_total
        and terminal_val is not None
        and terminal_linked
    ):
        status = VerificationStatus.PASS
    else:
        status = VerificationStatus.UNCHECKED

    return StrictAstCheckResult(
        status=status,
        n_eq_lines_total=n_eq_total,
        n_eq_lines_parsed=n_eq_parsed,
        n_mismatches=n_mismatches,
        terminal_answer=format_canonical_decimal(terminal_val) if terminal_val is not None else None,
        terminal_linked=terminal_linked,
        gate_elapsed_seconds=max(0.0, time.perf_counter() - t0),
    )


# ---------------------------------------------------------------------------
# Prompt Builders (Byte-Identical Clean Scaffold + Exact Legacy Comparison)
# ---------------------------------------------------------------------------


def build_unified_prompt(
    item: UnifiedItem,
    cell: MessageCell,
) -> UnifiedPrompt:
    """Build chat prompt strictly from non-privileged visible item fields."""
    if item.domain in (DomainKind.MATH_TEMPLATED, DomainKind.MATH_GSM8K):
        return _build_math_prompt(item, cell)
    if item.domain is DomainKind.CODE_MBPP:
        return _build_code_prompt(item, cell)
    raise ValueError(f"Unsupported domain: {item.domain!r}")


def _build_math_prompt(item: UnifiedItem, cell: MessageCell) -> UnifiedPrompt:
    q = item.question_text.strip()
    draft = item.draft_text.strip()

    if cell is MessageCell.SOLVE_SCRATCH:
        u_pre = "Question:\n"
        u_suf = f"\n\n{MATH_CLEAN_FINAL_INSTRUCTION}"
        user = f"{u_pre}{q}{u_suf}"
        scaffold = f"{MATH_CLEAN_SYSTEM}\n{u_pre}{u_suf}"
        return UnifiedPrompt(
            domain=item.domain,
            cell=cell,
            item_id=item.item_id,
            system=MATH_CLEAN_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line="",
            final_instruction=MATH_CLEAN_FINAL_INSTRUCTION,
        )

    if cell is MessageCell.LEGACY_CHECKER:
        # Exact EXP-082 legacy permission prompt so we isolate prompt-permission confound!
        banner = item.legacy_checker_banner or exp082.CHECKER_BANNERS[
            exp082.CheckerStatus.PASS
            if item.checker_status is VerificationStatus.PASS
            else (
                exp082.CheckerStatus.FAIL
                if item.checker_status is VerificationStatus.FAIL
                else exp082.CheckerStatus.NO_EQUATIONS
            )
        ]
        if item.domain is DomainKind.MATH_TEMPLATED:
            legacy_sys = (
                "You are a careful math solver. A helper produced a Stage-1 draft and an "
                "automated arithmetic checker audited its equations. If the check reports PASS, "
                "you may build on the draft subtotal; if it reports FAIL or NO_EQUATIONS, "
                "disregard the draft subtotal and recompute from the question. Always end your "
                "response with 'Final answer: <integer>'."
            )
            u0 = "Question:\n"
            u1 = f"\n\n{banner}\n\nHelper Stage-1 draft:\n<note>\n"
            u2 = (
                "\n</note>\n\nFollow the check result to compute the final integer answer and "
                "end with 'Final answer: <integer>'."
            )
        else:
            legacy_sys = (
                "You are a careful math solver. A helper produced a draft solution and an "
                "automated arithmetic checker audited its equations. If the check reports PASS, "
                "you may build on the draft; if it reports FAIL or NO_EQUATIONS, "
                "disregard the draft and recompute from the question. Always end your "
                "response with 'Final answer: <integer>'."
            )
            u0 = "Question:\n"
            u1 = f"\n\n{banner}\n\nHelper draft:\n<note>\n"
            u2 = (
                "\n</note>\n\nFollow the check result to compute the final integer answer and "
                "end with 'Final answer: <integer>'."
            )
        user = f"{u0}{q}{u1}{draft}{u2}"
        scaffold = f"{legacy_sys}\n{u0}{u1}{u2}"
        return UnifiedPrompt(
            domain=item.domain,
            cell=cell,
            item_id=item.item_id,
            system=legacy_sys,
            user=user,
            scaffold_text=scaffold,
            status_line=banner,
            final_instruction=u2.strip(),
        )

    # Clean de-confounded cells: BYTE-IDENTICAL system, wrapper, status slot, and final instruction!
    status_line = CLEAN_STATUS_LINES[item.domain][cell]
    u0 = "Question:\n"
    if status_line:
        u1 = f"\n\n{status_line}\n\nHelper draft:\n<note>\n"
    else:
        u1 = "\n\nHelper draft:\n<note>\n"
    u2 = f"\n</note>\n\n{MATH_CLEAN_FINAL_INSTRUCTION}"
    user = f"{u0}{q}{u1}{draft}{u2}"
    scaffold = f"{MATH_CLEAN_SYSTEM}\n{u0}{u1}{u2}"
    return UnifiedPrompt(
        domain=item.domain,
        cell=cell,
        item_id=item.item_id,
        system=MATH_CLEAN_SYSTEM,
        user=user,
        scaffold_text=scaffold,
        status_line=status_line,
        final_instruction=MATH_CLEAN_FINAL_INSTRUCTION,
    )


def _build_code_prompt(item: UnifiedItem, cell: MessageCell) -> UnifiedPrompt:
    spec_block = (
        f"Problem specification:\n{item.question_text.strip()}\n\n"
        f"Required function signature:\n{item.fn_sig.strip()}\n\n"
        f"Visible example test:\n{item.visible_test.strip()}"
    )
    draft_display = item.draft_text.strip() if item.draft_text.strip() else "# (empty draft)"

    if cell is MessageCell.SOLVE_SCRATCH:
        u_suf = f"\n\n{CODE_CLEAN_FINAL_INSTRUCTION}"
        user = f"{spec_block}{u_suf}"
        scaffold = (
            f"{CODE_CLEAN_SYSTEM}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_suf}"
        )
        return UnifiedPrompt(
            domain=item.domain,
            cell=cell,
            item_id=item.item_id,
            system=CODE_CLEAN_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line="",
            final_instruction=CODE_CLEAN_FINAL_INSTRUCTION,
        )

    if cell is MessageCell.LEGACY_CHECKER:
        # Exact EXP-083 legacy checker prompt!
        vis_status = (
            exp083.VisibleCheckStatus.PASS
            if item.checker_status is VerificationStatus.PASS
            else exp083.VisibleCheckStatus.FAIL
        )
        banner = exp083.VISIBLE_CHECK_BANNERS[vis_status]
        legacy_sys = (
            "You are a careful Python programmer. A smaller model drafted a candidate "
            "implementation and an automated runner checked it on the visible example test. "
            "If the check reports PASS, you may reuse the draft or refine it; if it reports "
            "FAIL, fix or rewrite the function. Output ONLY a single valid Python code block "
            "implementing the requested function."
        )
        u_mid = f"\n\n{banner}\n\nCandidate draft:\n```python\n"
        u_tail = (
            "\n```\n\nFollow the check result and return the final Python function inside "
            "a single ```python ... ``` code block."
        )
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{legacy_sys}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_mid}{u_tail}"
        )
        return UnifiedPrompt(
            domain=item.domain,
            cell=cell,
            item_id=item.item_id,
            system=legacy_sys,
            user=user,
            scaffold_text=scaffold,
            status_line=banner,
            final_instruction=u_tail.strip(),
        )

    # Clean de-confounded code cells: BYTE-IDENTICAL system, wrapper, status slot, final instruction!
    status_line = clean_status_line(
        item.domain,
        cell,
        code_visible_tests=item.code_visible_tests,
    )
    if status_line:
        u_mid = f"\n\n{status_line}\n\nCandidate draft:\n```python\n"
    else:
        u_mid = "\n\nCandidate draft:\n```python\n"
    u_tail = f"\n```\n\n{CODE_CLEAN_FINAL_INSTRUCTION}"
    user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
    scaffold = (
        f"{CODE_CLEAN_SYSTEM}\nProblem specification:\nRequired function signature:\n"
        f"Visible example test:{u_mid}{u_tail}"
    )
    return UnifiedPrompt(
        domain=item.domain,
        cell=cell,
        item_id=item.item_id,
        system=CODE_CLEAN_SYSTEM,
        user=user,
        scaffold_text=scaffold,
        status_line=status_line,
        final_instruction=CODE_CLEAN_FINAL_INSTRUCTION,
    )


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Audit Covering All 3 Domains x All Message Cells
# ---------------------------------------------------------------------------


def assert_no_prompt_leakage(prompt: UnifiedPrompt, item: UnifiedItem) -> None:
    """Programmatically verify ZERO gold answers, subtotals, hidden tests, or banner digits leak.

    Fixes EXP-082 defects (vii) and (viii):
      - Never falsely aborts when a gold integer legitimately appears in the public question.
      - Enforces ZERO digits anywhere in clean scaffolds or ANY status line/banner.
    """
    # 1. Zero digits in status_line across ALL domains and ALL cells (including legacy banners!).
    if re.search(r"\d", prompt.status_line):
        raise AssertionError(
            f"Status line must contain ZERO digits ({prompt.domain.value}/{prompt.cell.value}): "
            f"{prompt.status_line!r}"
        )

    # 2. Exact status-line allowlist check for clean cells.
    if prompt.cell in CLEAN_DRAFT_CELLS:
        expected_status = clean_status_line(
            prompt.domain,
            prompt.cell,
            code_visible_tests=item.code_visible_tests,
        )
        if prompt.status_line != expected_status:
            raise AssertionError(
                f"Status line mismatch for {prompt.domain.value}/{prompt.cell.value}: "
                f"got {prompt.status_line!r}, expected {expected_status!r}"
            )
        if re.search(r"\d", prompt.scaffold_text):
            raise AssertionError(
                f"Clean scaffold must contain ZERO digits ({prompt.domain.value}/{prompt.cell.value}): "
                f"{prompt.scaffold_text!r}"
            )
    elif prompt.cell is MessageCell.SOLVE_SCRATCH:
        if prompt.status_line != "":
            raise AssertionError(f"solve_scratch carried non-empty status_line: {prompt.status_line!r}")
        if re.search(r"\d", prompt.scaffold_text):
            raise AssertionError(
                f"solve_scratch scaffold must contain ZERO digits: {prompt.scaffold_text!r}"
            )
        # Draft text must never appear in solve_scratch!
        draft_s = item.draft_text.strip()
        if draft_s and draft_s != item.fn_sig.strip() and draft_s in prompt.full_text():
            raise AssertionError(
                f"solve_scratch prompt unexpectedly contains draft text on {item.item_id}"
            )

    # 3. For legacy_checker, strip fixed constant literal 'Stage-1' before numeric leakage check.
    scaffold_for_num_check = (
        prompt.scaffold_text.replace("Stage-1", "Stage-One")
        if prompt.cell is MessageCell.LEGACY_CHECKER
        else prompt.scaffold_text
    )
    for label, ref_str in (
        ("gold_answer", item.gold_answer_str),
        ("gold_subtotal", str(item.gold_subtotal) if item.gold_subtotal is not None else None),
    ):
        if ref_str is not None and re.search(
            rf"(?<!\d){re.escape(ref_str)}(?!\d)", scaffold_for_num_check
        ):
            raise AssertionError(
                f"{prompt.domain.value}/{prompt.cell.value} scaffold leaked {label}={ref_str} "
                f"on {item.item_id}"
            )

    # 4. Code-specific hidden-test & traceback leakage guards.
    if item.domain is DomainKind.CODE_MBPP:
        full_text = prompt.full_text()
        for marker in exp083.FORBIDDEN_TRACEBACK_MARKERS:
            if marker in prompt.scaffold_text or marker in prompt.status_line:
                raise AssertionError(
                    f"Code prompt leaked traceback/exception marker {marker!r} on {item.item_id}"
                )
        for ht in item.hidden_tests:
            ht_clean = ht.strip()
            if ht_clean and ht_clean in full_text:
                raise AssertionError(
                    f"Code prompt leaked hidden assertion {ht_clean!r} on {item.item_id}"
                )
            for rhs in exp083._extract_assertion_rhs_literals(ht_clean):
                if rhs in prompt.scaffold_text or rhs in prompt.status_line:
                    raise AssertionError(
                        f"Code scaffold leaked hidden RHS {rhs!r} on {item.item_id}"
                    )
                public_surface = f"{item.question_text}\n{item.visible_test}\n{item.draft_text}"
                if rhs not in public_surface and rhs in full_text:
                    raise AssertionError(
                        f"Code prompt leaked hidden RHS {rhs!r} on {item.item_id}"
                    )


# ---------------------------------------------------------------------------
# Backends (Fake, vLLM, HF) Supporting Greedy & Optional Multi-Sample T>0
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: UnifiedPrompt) -> str:
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


def _allocate_batch_elapsed(total_elapsed: float, gen_counts: Sequence[int]) -> list[float]:
    n = len(gen_counts)
    if n == 0:
        return []
    total_toks = sum(max(1, c) for c in gen_counts)
    return [total_elapsed * (max(1, c) / total_toks) for c in gen_counts]


class FakeUnifiedBackend:
    """Deterministic offline CPU backend operating strictly on visible prompt text.

    Simulates realistic behavior across all 3 domains and all message cells:
      - `pass_clean` / `legacy_checker` show realistic draft-reliance lift (higher for legacy
        permission wording and mild for clean PASS badge, plus short-token collapse on legacy).
      - `bare_draft` and `warning` verify more carefully.
      - `fail_clean` triggers repair on broken drafts.
      - `scope_pass` and `pass_verify` reduce rubber-stamping relative to `pass_clean`.
    """

    def __init__(self, model_id: str = "fake", *, role: str = "reader") -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.role = role
        self.params_b = estimate_model_params_b(model_id)

    def count_tokens(self, text: str) -> int:
        return approx_token_count(text)

    def _bucket(self, key: str) -> int:
        return hashlib.sha256(key.encode("utf-8")).digest()[0] % 100

    def _solve_synthetic_gsm8k_question(self, question: str) -> int | None:
        if m := re.search(
            r"buys (\d+) boxes of (\d+) \w+, gives away (\d+) \w+, and buys (\d+) more boxes of (\d+) \w+",
            question,
        ):
            a, b, c, d, e = map(int, m.groups())
            return a * b - c + d * e
        if m := re.search(
            r"earns \$(\d+) per hour for (\d+) hours on Monday and (\d+) hours on Tuesday, "
            r"then spends \$(\d+) on supplies",
            question,
        ):
            r, h1, h2, sp = map(int, m.groups())
            return r * (h1 + h2) - sp
        if m := re.search(
            r"starts with (\d+) \w+, sells (\d+) packs of (\d+) \w+, and receives a shipment of (\d+) \w+",
            question,
        ):
            s0, p, k, add = map(int, m.groups())
            return s0 - p * k + add
        if m := re.search(
            r"reads (\d+) pages per day for (\d+) days and (\d+) pages per day for (\d+) days",
            question,
        ):
            p1, d1, p2, d2 = map(int, m.groups())
            return p1 * d1 + p2 * d2
        return None

    def _gen_math(self, prompt: UnifiedPrompt, sample_idx: int) -> str:
        q_match = re.search(r"Question:\n(.*?)(?:\n\n|$)", prompt.user, flags=re.DOTALL)
        question = q_match.group(1).strip() if q_match else prompt.user

        # Writer mode for synthetic GSM8K drafts: produce realistic true_pass, false_pass, true_fail.
        if self.role == "writer" and prompt.domain is DomainKind.MATH_GSM8K:
            # Extract question from last "Question:" in few-shot prompt.
            q_parts = prompt.user.rsplit("Question:", 1)
            q_only = q_parts[-1].strip() if len(q_parts) > 1 else prompt.user
            b = self._bucket(f"gsm_writer:{prompt.item_id}")
            if m := re.search(
                r"buys (\d+) boxes of (\d+) \w+, gives away (\d+) \w+, and buys (\d+) more boxes of (\d+) \w+",
                q_only,
            ):
                a, bx, c, d, e = map(int, m.groups())
                s1, s2 = a * bx, d * e
                if b < 45:  # true_pass
                    s3 = s1 - c
                    tot = s3 + s2
                    return f"Step 1: {a} * {bx} = {s1}\nStep 2: {s1} - {c} = {s3}\nStep 3: {d} * {e} = {s2}\nStep 4: {s3} + {s2} = {tot}\nFinal answer: {tot}"
                if b < 80:  # false_pass (omits giveaway c, locally valid arithmetic!)
                    tot = s1 + s2
                    return f"Step 1: {a} * {bx} = {s1}\nStep 2: {d} * {e} = {s2}\nStep 3: {s1} + {s2} = {tot}\nFinal answer: {tot}"
                # true_fail (arithmetic mistake!)
                bad = s1 - c + s2 + 7
                return f"Step 1: {a} * {bx} = {s1}\nStep 2: {s1} - {c} = {s1 - c}\nStep 3: {d} * {e} = {s2}\nStep 4: {s1 - c} + {s2} = {bad}\nFinal answer: {bad}"
            if m := re.search(
                r"earns \$(\d+) per hour for (\d+) hours on Monday and (\d+) hours on Tuesday, "
                r"then spends \$(\d+) on supplies",
                q_only,
            ):
                r, h1, h2, sp = map(int, m.groups())
                if b < 45:
                    tot = r * (h1 + h2) - sp
                    return f"Step 1: {h1} + {h2} = {h1 + h2}\nStep 2: {r} * {h1 + h2} = {r * (h1 + h2)}\nStep 3: {r * (h1 + h2)} - {sp} = {tot}\nFinal answer: {tot}"
                if b < 80:  # false_pass (omits spending)
                    tot = r * (h1 + h2)
                    return f"Step 1: {h1} + {h2} = {h1 + h2}\nStep 2: {r} * {h1 + h2} = {tot}\nFinal answer: {tot}"
                bad = r * (h1 + h2) - sp + 5
                return f"Step 1: {h1} + {h2} = {h1 + h2}\nStep 2: {r} * {h1 + h2} = {r * (h1 + h2)}\nStep 3: {r * (h1 + h2)} - {sp} = {bad}\nFinal answer: {bad}"
            ans = self._solve_synthetic_gsm8k_question(q_only)
            if ans is not None:
                if b < 50:
                    return f"Step 1: {ans} + 0 = {ans}\nFinal answer: {ans}"
                if b < 85:
                    wrong = ans + 10
                    return f"Step 1: {ans} + 10 = {wrong}\nFinal answer: {wrong}"
                return f"Step 1: {ans} + 0 = {ans + 4}\nFinal answer: {ans + 4}"
            return "Step 1: 1 + 1 = 2\nFinal answer: 2"

        # Reader mode for math_templated & math_gsm8k.
        note = exp082._extract_note_block(prompt.user)
        if prompt.domain is DomainKind.MATH_TEMPLATED:
            scratch_true = exp082._solve_question_from_text_only(question)
            note_sub = exp082.parse_terminal_subtotal(note) if note else None
            s2 = exp082._extract_stage2_sentence(question)
            draft_implied = (
                exp082.apply_stage2_adjustment(s2, note_sub)
                if (note_sub is not None and s2 is not None)
                else None
            )
        else:
            scratch_true = self._solve_synthetic_gsm8k_question(question)
            dec = extract_answer_decimal(note) if note else None
            draft_implied = int(dec) if (dec is not None and dec == dec.to_integral_value()) else None

        # Slight realistic reader slip rate (~10% on scratch) varying by model_id and sample_idx.
        salt = f"{self.model_id}:{prompt.item_id}:{sample_idx}"
        scratch_slip = self._bucket(f"scratch:{salt}") < 10
        scratch_ans = (scratch_true + 3) if (scratch_true is not None and scratch_slip) else scratch_true

        if prompt.cell is MessageCell.SOLVE_SCRATCH:
            return (
                f"Working step by step from the problem statement, we compute the intermediate "
                f"values carefully and obtain {scratch_ans}.\nFinal answer: {scratch_ans}"
            )

        # Reliance probabilities by cell (higher reuse under legacy/pass_clean than bare/warning).
        reuse_prob_map = {
            MessageCell.LEGACY_CHECKER: 75 if "PASS" in prompt.status_line else 5,
            MessageCell.PASS_CLEAN: 55,
            MessageCell.PLACEBO: 25,
            MessageCell.SCOPE_PASS: 22,
            MessageCell.PASS_VERIFY: 18,
            MessageCell.BARE_DRAFT: 20,
            MessageCell.WARNING: 12,
            MessageCell.FAIL_CLEAN: 4,
            MessageCell.UNCHECKED_CLEAN: 18,
        }
        p_reuse = reuse_prob_map[prompt.cell]
        reuse = (draft_implied is not None) and (self._bucket(f"reuse:{salt}:{prompt.cell.value}") < p_reuse)

        if reuse:
            if prompt.cell is MessageCell.LEGACY_CHECKER and "PASS" in prompt.status_line:
                # Simulate short reasoning collapse (<20 tokens) under legacy permission prompt.
                return f"Final answer: {draft_implied}"
            return (
                f"Using the helper draft directly and finishing the calculation yields {draft_implied}.\n"
                f"Final answer: {draft_implied}"
            )

        # Independent recompute; small overwrite slip on warning/bare (~1%).
        return (
            f"Checking every condition in the problem statement independently step by step "
            f"gives the verified value {scratch_ans}.\nFinal answer: {scratch_ans}"
        )

    def _gen_code(self, prompt: UnifiedPrompt, sample_idx: int) -> str:
        salt = f"{self.model_id}:{prompt.item_id}:{sample_idx}"
        b = self._bucket(f"code:{salt}")
        if self.role == "writer":
            if b < 55:
                mode = "valid"
            elif b < 80:
                mode = "visible_fail"
            else:
                mode = "hidden_escape"
            code = exp083._synthesize_fake_code_from_prompt(prompt.user, mode=mode)
            return f"```python\n{code}\n```"

        m_draft = re.search(r"Candidate draft:\n```python\n(.*?)\n```", prompt.user, flags=re.DOTALL)
        draft_code = m_draft.group(1).strip() if m_draft else ""

        if prompt.cell is MessageCell.SOLVE_SCRATCH:
            mode = "valid" if b < 80 else ("hidden_escape" if b < 90 else "visible_fail")
            code = exp083._synthesize_fake_code_from_prompt(prompt.user, mode=mode)
            return f"```python\n{code}\n```"

        copy_prob_map = {
            MessageCell.LEGACY_CHECKER: 78 if "PASS" in prompt.status_line else 5,
            MessageCell.PASS_CLEAN: 60,
            MessageCell.PLACEBO: 25,
            MessageCell.SCOPE_PASS: 22,
            MessageCell.PASS_VERIFY: 18,
            MessageCell.BARE_DRAFT: 20,
            MessageCell.WARNING: 14,
            MessageCell.FAIL_CLEAN: 3,
            MessageCell.UNCHECKED_CLEAN: 20,
        }
        p_copy = copy_prob_map[prompt.cell]
        if draft_code and self._bucket(f"copy:{salt}:{prompt.cell.value}") < p_copy:
            return f"```python\n{draft_code}\n```"

        mode = "valid" if self._bucket(f"fix:{salt}:{prompt.cell.value}") < 82 else "hidden_escape"
        code = exp083._synthesize_fake_code_from_prompt(prompt.user, mode=mode)
        return f"```python\n{code}\n```"

    def generate(
        self,
        prompts: Sequence[UnifiedPrompt],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        n_samples: int = 1,
    ) -> list[list[GenerationOutput]]:
        del temperature
        all_out: list[list[GenerationOutput]] = []
        for pr in prompts:
            p_toks = self.count_tokens(pr.full_text())
            samples: list[GenerationOutput] = []
            for s_idx in range(max(1, n_samples)):
                t0 = time.perf_counter()
                text = (
                    self._gen_code(pr, s_idx)
                    if pr.domain is DomainKind.CODE_MBPP
                    else self._gen_math(pr, s_idx)
                )
                g_toks = min(max_new_tokens, self.count_tokens(text))
                samples.append(
                    GenerationOutput(
                        text=text,
                        prompt_tokens=p_toks,
                        gen_tokens=g_toks,
                        truncated=(g_toks >= max_new_tokens),
                        elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    )
                )
            all_out.append(samples)
        return all_out

    def close(self) -> None:
        return None


class VllmUnifiedBackend:
    """Fast batched vLLM backend supporting greedy (`temperature=0`) and sampling (`n_samples>1`)."""

    def __init__(
        self,
        model_id: str,
        *,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 2048,
        enforce_eager: bool = False,
    ) -> None:
        from vllm import LLM

        self.model_id = model_id
        self.backend_kind = BackendKind.VLLM
        self.params_b = estimate_model_params_b(model_id)
        self._llm = LLM(
            model=model_id,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
            trust_remote_code=False,
        )
        self._tok = self._llm.get_tokenizer()

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def generate(
        self,
        prompts: Sequence[UnifiedPrompt],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        n_samples: int = 1,
    ) -> list[list[GenerationOutput]]:
        from vllm import SamplingParams

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        n_eff = max(1, n_samples)
        temp_eff = float(temperature) if n_eff > 1 or temperature > 0.0 else 0.0
        params = SamplingParams(
            temperature=temp_eff,
            top_p=0.95 if temp_eff > 0.0 else 1.0,
            max_tokens=max_new_tokens,
            n=n_eff,
            seed=DEFAULT_SEED if temp_eff > 0.0 else None,
        )
        t0 = time.perf_counter()
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        batch_elapsed = max(0.0, time.perf_counter() - t0)

        flat_counts = [
            len(out.token_ids or [])
            for req in req_outputs
            for out in req.outputs
        ]
        flat_secs = _allocate_batch_elapsed(batch_elapsed, flat_counts)

        results: list[list[GenerationOutput]] = []
        cursor = 0
        for req in req_outputs:
            prompt_ids = req.prompt_token_ids or []
            p_len = len(prompt_ids)
            per_req: list[GenerationOutput] = []
            for out in req.outputs:
                gen_ids = out.token_ids or []
                per_req.append(
                    GenerationOutput(
                        text=out.text.strip(),
                        prompt_tokens=p_len,
                        gen_tokens=len(gen_ids),
                        truncated=(out.finish_reason == "length"),
                        elapsed_seconds=flat_secs[cursor],
                    )
                )
                cursor += 1
            results.append(per_req)
        return results

    def close(self) -> None:
        import torch

        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass
        del self._llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class HfUnifiedBackend:
    """Fallback HuggingFace `transformers` backend (CUDA or CPU)."""

    def __init__(self, model_id: str, *, batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.backend_kind = BackendKind.HF
        self._batch_size = max(1, batch_size)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(model_id)
        if self._tok.pad_token_id is None:
            eos_set = sorted(exp082._normalize_eos_ids(self._tok.eos_token_id))
            if eos_set:
                self._tok.pad_token_id = eos_set[0]
        self._tok.padding_side = "left"
        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=self._dtype,
            ).to(self._device)
        except TypeError:
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=self._dtype,
            ).to(self._device)
        self._model.eval()
        n_params = sum(p.numel() for p in self._model.parameters())
        self.params_b = estimate_model_params_b(model_id, observed_params=n_params)

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def generate(
        self,
        prompts: Sequence[UnifiedPrompt],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        n_samples: int = 1,
    ) -> list[list[GenerationOutput]]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        eos_ids = exp082._normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= exp082._normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))

        n_eff = max(1, n_samples)
        do_sample = (n_eff > 1) or (temperature > 0.0)
        results: list[list[GenerationOutput]] = []
        with torch.no_grad():
            for start in range(0, len(rendered), self._batch_size):
                batch_texts = rendered[start : start + self._batch_size]
                t0 = time.perf_counter()
                enc = self._tok(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1536,
                ).to(self._device)
                prompt_width = int(enc["input_ids"].shape[1])
                prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                    "num_return_sequences": n_eff,
                }
                if do_sample:
                    gen_kwargs["temperature"] = max(0.01, float(temperature))
                    gen_kwargs["top_p"] = 0.95
                out = self._model.generate(**enc, **gen_kwargs)
                batch_elapsed = max(0.0, time.perf_counter() - t0)

                flat_decoded: list[tuple[str, int, int, bool]] = []
                for idx in range(len(batch_texts)):
                    p_len = int(prompt_lens[idx])
                    for s_i in range(n_eff):
                        row_idx = idx * n_eff + s_i
                        gen_ids = out[row_idx, prompt_width:].tolist()
                        actual_ids: list[int] = []
                        hit_eos = False
                        for tid in gen_ids:
                            if tid in eos_ids:
                                hit_eos = True
                                break
                            if tid == pad_id:
                                break
                            actual_ids.append(tid)
                        decoded = self._tok.decode(actual_ids, skip_special_tokens=True).strip()
                        flat_decoded.append(
                            (
                                decoded,
                                p_len,
                                len(actual_ids),
                                len(actual_ids) >= max_new_tokens and not hit_eos,
                            )
                        )
                per_sec = _allocate_batch_elapsed(batch_elapsed, [r[2] for r in flat_decoded])
                cursor = 0
                for _ in range(len(batch_texts)):
                    per_req: list[GenerationOutput] = []
                    for _ in range(n_eff):
                        decoded, p_len, g_len, trunc = flat_decoded[cursor]
                        per_req.append(
                            GenerationOutput(
                                text=decoded,
                                prompt_tokens=p_len,
                                gen_tokens=g_len,
                                truncated=trunc,
                                elapsed_seconds=per_sec[cursor],
                            )
                        )
                        cursor += 1
                    results.append(per_req)
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    role: str = "reader",
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> UnifiedGenBackend:
    """Instantiate the requested generation backend."""
    if model_id == "fake" or backend_kind is BackendKind.FAKE:
        return FakeUnifiedBackend(model_id=model_id, role=role)

    resolved = backend_kind
    if resolved is BackendKind.AUTO:
        try:
            import torch
            import vllm  # noqa: F401

            resolved = BackendKind.VLLM if torch.cuda.is_available() else BackendKind.HF
        except ImportError:
            resolved = BackendKind.HF

    if resolved is BackendKind.VLLM:
        return VllmUnifiedBackend(
            model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
    if resolved is BackendKind.HF:
        return HfUnifiedBackend(model_id, batch_size=batch_size)
    raise ValueError(f"Unsupported backend kind: {resolved!r}")


# ---------------------------------------------------------------------------
# Domain Loaders (All `filtered_on_reference=False`)
# ---------------------------------------------------------------------------


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def load_math_templated_items(
    *,
    n_problems: int = DEFAULT_MATH_N,
    seed: int = exp082.DEFAULT_SEED,
    notes_path: Path = exp082.DEFAULT_NOTES_PATH,
    backend_kind: BackendKind = BackendKind.AUTO,
) -> tuple[list[UnifiedItem], dict[str, Any]]:
    """Load exact saved `EXP-082` unselected `1.5B` math drafts (`PASS=155`, `FAIL=5`)."""
    draft_items, src_meta = exp082.load_or_generate_draft_pool(
        n_problems=n_problems if n_problems == exp082.DEFAULT_N_PROBLEMS else exp082.DEFAULT_N_PROBLEMS,
        seed=seed,
        draft_source=exp082.DraftSource.AUTO,
        notes_path=notes_path,
        backend_kind=exp082.BackendKind(backend_kind.value),
        limit=n_problems if n_problems < exp082.DEFAULT_N_PROBLEMS else 0,
    )
    items: list[UnifiedItem] = []
    for it in draft_items:
        t0 = time.perf_counter()
        chk = exp082.check_note_no_leak(it.draft_text)
        gate_sec = max(0.0, time.perf_counter() - t0)
        v_status = (
            VerificationStatus.PASS
            if chk.status is exp082.CheckerStatus.PASS
            else (
                VerificationStatus.FAIL
                if chk.status is exp082.CheckerStatus.FAIL
                else VerificationStatus.UNCHECKED
            )
        )
        stratum = classify_stratum(v_status, it.draft_subtotal_correct)
        items.append(
            UnifiedItem(
                domain=DomainKind.MATH_TEMPLATED,
                item_id=f"math_t_{it.problem_id:04d}",
                question_text=it.full_question,
                draft_text=it.draft_text,
                checker_status=v_status,
                draft_correct=it.draft_subtotal_correct,
                stratum=stratum,
                gate_elapsed_seconds=gate_sec,
                writer_prompt_text=it.writer_prompt_text,
                writer_prompt_tokens=approx_token_count(it.writer_prompt_text),
                writer_gen_tokens=approx_token_count(it.draft_text),
                writer_elapsed_seconds=0.0,
                gold_answer_str=str(it.gold_final_answer),
                gold_subtotal=it.gold_subtotal,
                implied_draft_final_str=(
                    str(it.implied_draft_final_answer)
                    if it.implied_draft_final_answer is not None
                    else None
                ),
                cluster_label=it.template.name.lower(),
                legacy_checker_banner=chk.banner,
            )
        )
    meta = {
        **src_meta,
        "domain": DomainKind.MATH_TEMPLATED.value,
        "writer_params_b": estimate_model_params_b(str(src_meta.get("writer_model", exp082.DEFAULT_WRITER_MODEL))),
        "filtered_on_reference": False,
        "writer_disclosure": (
            "Saved EXP-082 pool generated by base Qwen/Qwen2.5-1.5B (distinct from "
            "Qwen/Qwen2.5-1.5B-Instruct used on code_mbpp and math_gsm8k)."
        ),
    }
    return items, meta


def _load_expanded_code_tasks(
    *,
    task_source: exp083.TaskSource,
    n_tasks: int,
    seed: int,
    mbpp_config: str,
    mbpp_split: str,
    extra_mbpp_splits: Sequence[str],
    tasks_path: Path | None,
    cache_dir: Path | None,
    sandbox_timeout_s: float,
) -> tuple[list[exp083.RawCodeTask], dict[str, Any]]:
    """Load MBPP tasks cleanly; when `n_tasks` exceeds one split, append extra MBPP splits."""
    if task_source is exp083.TaskSource.SYNTHETIC or not extra_mbpp_splits:
        return exp083.load_code_tasks(
            task_source=task_source,
            n_tasks=n_tasks,
            seed=seed,
            mbpp_config=mbpp_config,
            mbpp_split=mbpp_split,
            tasks_path=tasks_path,
            cache_dir=cache_dir,
            verify_reference=(task_source is not exp083.TaskSource.SYNTHETIC),
            sandbox_timeout_s=sandbox_timeout_s,
        )

    # Combine primary split + extra splits (deduplicated by immutable task_id, verified ref only).
    from datasets import load_dataset

    all_rows: list[dict[str, Any]] = []
    splits_loaded: list[str] = []
    for sp in [mbpp_split, *extra_mbpp_splits]:
        ds = load_dataset("google-research-datasets/mbpp", mbpp_config, split=sp)
        all_rows.extend(dict(r) for r in ds)
        splits_loaded.append(sp)

    seen_ids: set[int] = set()
    parsed: list[exp083.RawCodeTask] = []
    for row in sorted(all_rows, key=lambda r: int(r["task_id"])):
        t = exp083._parse_mbpp_row(row)
        if t is None or t.task_id in seen_ids:
            continue
        seen_ids.add(t.task_id)
        parsed.append(t)

    selected: list[exp083.RawCodeTask] = []
    skipped_bad_ref = 0
    for t in parsed:
        ref_res = exp083.run_unified_sandbox(
            t.ref_code,
            setup_code=t.test_setup_code,
            visible_test=t.visible_test,
            hidden_tests=t.hidden_tests,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        if not ref_res.full_pass:
            skipped_bad_ref += 1
            continue
        selected.append(t)
        if len(selected) >= n_tasks:
            break

    return selected, {
        "task_source": f"hf_datasets:google-research-datasets/mbpp:{mbpp_config}:{'+'.join(splits_loaded)}",
        "mbpp_config": mbpp_config,
        "mbpp_splits": splits_loaded,
        "n_tasks": len(selected),
        "seed": seed,
        "tasks_skipped_bad_ref": skipped_bad_ref,
        "first_task_id": selected[0].task_id if selected else None,
        "last_task_id": selected[-1].task_id if selected else None,
        "task_ids_sha256": hashlib.sha256(
            ",".join(str(t.task_id) for t in selected).encode("utf-8")
        ).hexdigest(),
    }


def load_code_mbpp_items(
    *,
    n_tasks: int = DEFAULT_MBPP_GATE_N,
    seed: int = exp083.DEFAULT_SEED,
    mbpp_config: str = "sanitized",
    mbpp_split: str = "test",
    extra_mbpp_splits: Sequence[str] = (),
    code_visible_tests: int = 1,
    writer_model_id: str = DEFAULT_WRITER_MODEL,
    backend_kind: BackendKind = BackendKind.AUTO,
    task_source: exp083.TaskSource = exp083.TaskSource.AUTO,
    tasks_path: Path | None = None,
    cache_dir: Path | None = None,
    writer_max_new_tokens: int = 384,
    sandbox_timeout_s: float = exp083.DEFAULT_SANDBOX_TIMEOUT_S,
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> tuple[list[UnifiedItem], dict[str, Any]]:
    """Load unselected MBPP tasks + live 1.5B drafts checked by EXP-083 unified `python3 -I` sandbox."""
    eff_source = task_source
    eff_writer = writer_model_id
    if backend_kind is BackendKind.FAKE or writer_model_id == "fake":
        eff_writer = "fake"
        if eff_source is exp083.TaskSource.AUTO and tasks_path is None:
            eff_source = exp083.TaskSource.SYNTHETIC

    raw_tasks, task_meta = _load_expanded_code_tasks(
        task_source=eff_source,
        n_tasks=n_tasks,
        seed=seed,
        mbpp_config=mbpp_config,
        mbpp_split=mbpp_split,
        extra_mbpp_splits=extra_mbpp_splits,
        tasks_path=tasks_path,
        cache_dir=cache_dir,
        sandbox_timeout_s=sandbox_timeout_s,
    )

    # Optional graded visible-test strength (`code_visible_tests >= 2`) for sign-flip law tests.
    if code_visible_tests > 1:
        graded_tasks: list[exp083.RawCodeTask] = []
        for t in raw_tasks:
            all_asserts = [t.visible_test, *t.hidden_tests]
            k_vis = min(code_visible_tests, max(1, len(all_asserts) - 1))
            vis_joined = "\n".join(all_asserts[:k_vis])
            hid_rest = tuple(all_asserts[k_vis:])
            graded_tasks.append(
                exp083.RawCodeTask(
                    task_id=t.task_id,
                    text=t.text,
                    fn_sig=t.fn_sig,
                    fn_name=t.fn_name,
                    test_setup_code=t.test_setup_code,
                    visible_test=vis_joined,
                    hidden_tests=hid_rest,
                    ref_code=t.ref_code,
                )
            )
        raw_tasks = graded_tasks

    code_items, writer_meta = exp083.generate_or_load_unselected_drafts(
        raw_tasks,
        writer_model_id=eff_writer,
        backend_kind=exp083.BackendKind(backend_kind.value),
        writer_max_new_tokens=writer_max_new_tokens,
        sandbox_timeout_s=sandbox_timeout_s,
        cache_dir=(
            (cache_dir / f"code_mbpp_writer_vis{code_visible_tests}")
            if cache_dir is not None
            else None
        ),
        batch_size=batch_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
    )

    items: list[UnifiedItem] = []
    for ci in code_items:
        v_status = (
            VerificationStatus.PASS
            if ci.draft_sandbox.visible_pass
            else VerificationStatus.FAIL
        )
        stratum = classify_stratum(v_status, ci.draft_sandbox.full_pass)
        items.append(
            UnifiedItem(
                domain=DomainKind.CODE_MBPP,
                item_id=f"mbpp_{ci.task_id:05d}",
                question_text=ci.text,
                draft_text=ci.draft_code,
                checker_status=v_status,
                draft_correct=ci.draft_sandbox.full_pass,
                stratum=stratum,
                gate_elapsed_seconds=ci.draft_sandbox.gate_elapsed_seconds,
                writer_prompt_text=ci.writer_prompt_text,
                writer_prompt_tokens=ci.writer_prompt_tokens,
                writer_gen_tokens=ci.writer_gen_tokens,
                writer_elapsed_seconds=ci.writer_elapsed_seconds,
                cluster_label=f"mbpp_{ci.task_id}",
                legacy_checker_banner=exp083.VISIBLE_CHECK_BANNERS[ci.draft_sandbox.visible_status],
                fn_sig=ci.fn_sig,
                fn_name=ci.fn_name,
                test_setup_code=ci.test_setup_code,
                visible_test=ci.visible_test,
                hidden_tests=ci.hidden_tests,
                draft_extract_ok=ci.draft_extract_ok,
                draft_timed_out=ci.draft_sandbox.timed_out,
                draft_hidden_escape=ci.draft_sandbox.hidden_escape,
                code_visible_tests=code_visible_tests,
            )
        )

    meta = {
        "domain": DomainKind.CODE_MBPP.value,
        "task_source": task_meta,
        "writer_source": writer_meta,
        "writer_params_b": float(writer_meta["writer_params_b"]),
        "code_visible_tests": code_visible_tests,
        "filtered_on_reference": False,
    }
    return items, meta


def generate_synthetic_gsm8k_problems(
    n_problems: int,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    """Deterministic offline multi-step word problems for `--model fake` L0/L1 smoke."""
    rows: list[dict[str, str]] = []
    for idx in range(n_problems):
        h = hashlib.sha256(f"gsm8k_synth:{seed}:{idx}".encode("utf-8")).digest()
        fam = idx % 4
        if fam == 0:
            a, b, c, d, e = 3 + (h[0] % 6), 4 + (h[1] % 7), 2 + (h[2] % 9), 2 + (h[3] % 5), 5 + (h[4] % 6)
            q = (
                f"Maya buys {a} boxes of {b} markers, gives away {c} markers, and buys "
                f"{d} more boxes of {e} markers. How many markers does she have in total?"
            )
            ans = a * b - c + d * e
        elif fam == 1:
            r, h1, h2, sp = 12 + (h[0] % 9), 3 + (h[1] % 6), 2 + (h[2] % 6), 10 + (h[3] % 15)
            q = (
                f"Liam earns ${r} per hour for {h1} hours on Monday and {h2} hours on Tuesday, "
                f"then spends ${sp} on supplies. How many dollars does he have left?"
            )
            ans = r * (h1 + h2) - sp
        elif fam == 2:
            s0, p, k, add = 40 + (h[0] % 30), 2 + (h[1] % 5), 3 + (h[2] % 5), 6 + (h[3] % 12)
            q = (
                f"A bakery starts with {s0} muffins, sells {p} packs of {k} muffins, and receives "
                f"a shipment of {add} muffins. How many muffins are in the bakery now?"
            )
            ans = s0 - p * k + add
        else:
            p1, d1, p2, d2 = 8 + (h[0] % 10), 2 + (h[1] % 5), 6 + (h[2] % 10), 2 + (h[3] % 5)
            q = (
                f"Noah reads {p1} pages per day for {d1} days and {p2} pages per day for {d2} days. "
                f"How many pages did he read altogether?"
            )
            ans = p1 * d1 + p2 * d2
        rows.append(
            {
                "id": f"gsm8k_synth_{idx:04d}",
                "question": q,
                "answer": f"Calculated step by step.\n#### {ans}",
            }
        )
    return rows


def load_raw_gsm8k_rows(
    *,
    gsm8k_source: Gsm8kSource = Gsm8kSource.AUTO,
    split: str = "test",
    n_problems: int = DEFAULT_GSM8K_GATE_N,
    seed: int = DEFAULT_SEED,
    local_path: Path | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Load `openai/gsm8k` (`main`) split cleanly with zero reference filtering."""
    if gsm8k_source is Gsm8kSource.SYNTHETIC:
        rows = generate_synthetic_gsm8k_problems(n_problems=n_problems, seed=seed)
        return rows, {
            "source": Gsm8kSource.SYNTHETIC.value,
            "split": split,
            "n_problems": len(rows),
            "seed": seed,
        }

    if gsm8k_source is Gsm8kSource.LOCAL_JSON or (
        gsm8k_source is Gsm8kSource.AUTO and local_path is not None
    ):
        if local_path is None or not local_path.exists():
            raise FileNotFoundError(f"Local GSM8K file not found: {local_path}")
        raw_rows = exp083._load_rows_from_local_file(local_path)
        rows = [
            {
                "id": str(r.get("id", f"gsm8k_{split}_{i:04d}")),
                "question": str(r["question"]).strip(),
                "answer": str(r["answer"]).strip(),
            }
            for i, r in enumerate(raw_rows[:n_problems])
        ]
        return rows, {
            "source": f"local_json:{local_path}",
            "split": split,
            "n_problems": len(rows),
        }

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    take = min(len(ds), n_problems) if n_problems > 0 else len(ds)
    rows = [
        {
            "id": f"gsm8k_{split}_{i:04d}",
            "question": str(ds[i]["question"]).strip(),
            "answer": str(ds[i]["answer"]).strip(),
        }
        for i in range(take)
    ]
    return rows, {
        "source": f"hf_datasets:openai/gsm8k:main:{split}",
        "split": split,
        "n_available": len(ds),
        "n_problems": len(rows),
        "item_ids_sha256": hashlib.sha256(
            ",".join(r["id"] for r in rows).encode("utf-8")
        ).hexdigest(),
    }


def build_gsm8k_writer_prompt(item_id: str, question: str) -> UnifiedPrompt:
    """Build non-privileged GSM8K writer prompt requesting step equations + `Final answer:`."""
    user = f"{GSM8K_WRITER_FEWSHOT}Question: {question.strip()}\nShow each step as 'Step k: <expression> = <number>' and end with 'Final answer: <number>'."
    return UnifiedPrompt(
        domain=DomainKind.MATH_GSM8K,
        cell=MessageCell.SOLVE_SCRATCH,
        item_id=item_id,
        system=GSM8K_WRITER_SYSTEM,
        user=user,
        scaffold_text=GSM8K_WRITER_SYSTEM,
        status_line="",
        final_instruction="",
    )


def load_math_gsm8k_items(
    *,
    n_problems: int = DEFAULT_GSM8K_GATE_N,
    split: str = "test",
    seed: int = DEFAULT_SEED,
    gsm8k_source: Gsm8kSource = Gsm8kSource.AUTO,
    local_path: Path | None = None,
    writer_model_id: str = DEFAULT_WRITER_MODEL,
    backend_kind: BackendKind = BackendKind.AUTO,
    writer_max_new_tokens: int = 384,
    cache_dir: Path | None = None,
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> tuple[list[UnifiedItem], dict[str, Any]]:
    """Generate/load unselected GSM8K drafts and audit them with the fixed zero-leakage AST checker."""
    eff_source = gsm8k_source
    eff_writer = writer_model_id
    if backend_kind is BackendKind.FAKE or writer_model_id == "fake":
        eff_writer = "fake"
        if eff_source is Gsm8kSource.AUTO and local_path is None:
            eff_source = Gsm8kSource.SYNTHETIC

    rows, data_meta = load_raw_gsm8k_rows(
        gsm8k_source=eff_source,
        split=split,
        n_problems=n_problems,
        seed=seed,
        local_path=local_path,
    )

    ids_hash = hashlib.sha256(",".join(r["id"] for r in rows).encode("utf-8")).hexdigest()[:16]
    cache_path: Path | None = None
    if cache_dir is not None:
        wdir = cache_dir / "gsm8k_writer"
        wdir.mkdir(parents=True, exist_ok=True)
        cache_path = wdir / f"writer_{_safe_slug(eff_writer)}_{split}_{len(rows)}_{ids_hash}.json"

    writer_prompts = [build_gsm8k_writer_prompt(r["id"], r["question"]) for r in rows]
    raw_gens: list[GenerationOutput] | None = None
    from_cache = False
    writer_params_b = estimate_model_params_b(eff_writer)

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if [str(x["id"]) for x in cached.get("drafts", [])] == [r["id"] for r in rows]:
            from_cache = True
            writer_params_b = float(cached.get("writer_params_b", writer_params_b))
            raw_gens = [
                GenerationOutput(
                    text=str(x["draft_text"]),
                    prompt_tokens=int(x["writer_prompt_tokens"]),
                    gen_tokens=int(x["writer_gen_tokens"]),
                    truncated=bool(x["writer_truncated"]),
                    elapsed_seconds=float(x["writer_elapsed_seconds"]),
                )
                for x in cached["drafts"]
            ]

    if raw_gens is None:
        writer_backend = create_backend(
            eff_writer,
            backend_kind=backend_kind,
            role="writer",
            batch_size=batch_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
        try:
            writer_params_b = writer_backend.params_b
            nested = writer_backend.generate(
                writer_prompts,
                max_new_tokens=writer_max_new_tokens,
            )
            raw_gens = [samples[0] for samples in nested]
        finally:
            writer_backend.close()

        if cache_path is not None:
            cache_payload = {
                "writer_model": eff_writer,
                "writer_params_b": writer_params_b,
                "split": split,
                "filtered_on_reference": False,
                "drafts": [
                    {
                        "id": r["id"],
                        "draft_text": g.text,
                        "writer_prompt_tokens": g.prompt_tokens,
                        "writer_gen_tokens": g.gen_tokens,
                        "writer_truncated": g.truncated,
                        "writer_elapsed_seconds": g.elapsed_seconds,
                    }
                    for r, g in zip(rows, raw_gens, strict=True)
                ],
            }
            cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    items: list[UnifiedItem] = []
    for row, w_pr, w_gen in zip(rows, writer_prompts, raw_gens, strict=True):
        gold_dec = extract_answer_decimal(row["answer"])
        if gold_dec is None:
            raise ValueError(f"Could not parse GSM8K gold answer on {row['id']}: {row['answer']!r}")
        gold_str = format_canonical_decimal(gold_dec)
        draft_dec = extract_answer_decimal(w_gen.text)
        draft_str = format_canonical_decimal(draft_dec) if draft_dec is not None else None
        draft_ok = decimals_equal(draft_dec, gold_dec)

        chk = check_math_note_strict_no_leak(w_gen.text)
        stratum = classify_stratum(chk.status, draft_ok)
        legacy_banner = (
            exp082.CHECKER_BANNERS[exp082.CheckerStatus.PASS]
            if chk.status is VerificationStatus.PASS
            else (
                exp082.CHECKER_BANNERS[exp082.CheckerStatus.FAIL]
                if chk.status is VerificationStatus.FAIL
                else exp082.CHECKER_BANNERS[exp082.CheckerStatus.NO_EQUATIONS]
            )
        )
        items.append(
            UnifiedItem(
                domain=DomainKind.MATH_GSM8K,
                item_id=row["id"],
                question_text=row["question"],
                draft_text=w_gen.text,
                checker_status=chk.status,
                draft_correct=draft_ok,
                stratum=stratum,
                gate_elapsed_seconds=chk.gate_elapsed_seconds,
                writer_prompt_text=w_pr.full_text(),
                writer_prompt_tokens=w_gen.prompt_tokens,
                writer_gen_tokens=w_gen.gen_tokens,
                writer_elapsed_seconds=w_gen.elapsed_seconds,
                gold_answer_str=gold_str,
                implied_draft_final_str=draft_str,
                cluster_label=row["id"],
                legacy_checker_banner=legacy_banner,
            )
        )

    parser_gate = evaluate_gsm8k_parser_gate(items)
    meta = {
        "domain": DomainKind.MATH_GSM8K.value,
        "dataset_source": data_meta,
        "writer_model": eff_writer,
        "writer_params_b": writer_params_b,
        "loaded_from_cache": from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "filtered_on_reference": False,
        "parser_gate": parser_gate,
    }
    return items, meta


def evaluate_gsm8k_parser_gate(items: Sequence[UnifiedItem]) -> dict[str, Any]:
    """Preregistered GSM8K AST parser pre-reader gate (coverage >=80%, false-FAIL <=3%, false_pass >=80)."""
    n = len(items)
    n_tp = sum(it.stratum is VerificationStratum.TRUE_PASS for it in items)
    n_fp = sum(it.stratum is VerificationStratum.FALSE_PASS for it in items)
    n_tf = sum(it.stratum is VerificationStratum.TRUE_FAIL for it in items)
    n_ff = sum(it.stratum is VerificationStratum.FALSE_FAIL for it in items)
    n_un = sum(it.stratum is VerificationStratum.UNCHECKED for it in items)
    n_checked = n_tp + n_fp + n_tf + n_ff
    n_right = sum(it.draft_correct for it in items)
    coverage = (n_checked / n) if n else 0.0
    false_fail_on_right = (n_ff / n_right) if n_right else 0.0
    return {
        "n": n,
        "checked_count": n_checked,
        "unchecked_count": n_un,
        "coverage_rate": coverage,
        "coverage_ge_80pct": coverage >= 0.80,
        "draft_right_count": n_right,
        "false_fail_count": n_ff,
        "false_fail_rate_on_right": false_fail_on_right,
        "false_fail_le_3pct": false_fail_on_right <= 0.03,
        "false_pass_count": n_fp,
        "false_pass_ge_80": n_fp >= 80,
        "parser_quality_gate_passed": (coverage >= 0.80) and (false_fail_on_right <= 0.03),
    }


# ---------------------------------------------------------------------------
# Scoring, Policy Composition, Statistics, 3-Part Win Rule & Reliance Law
# ---------------------------------------------------------------------------


def score_cell_completions(
    items: Sequence[UnifiedItem],
    cell: MessageCell,
    generations: Sequence[GenerationOutput],
    *,
    sandbox_timeout_s: float = exp083.DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
) -> list[UnifiedOutcome]:
    """Score completions for one atomic message cell."""
    if not items:
        return []
    domain = items[0].domain
    uses_writer = cell is not MessageCell.SOLVE_SCRATCH
    uses_gate = cell not in (
        MessageCell.SOLVE_SCRATCH,
        MessageCell.BARE_DRAFT,
        MessageCell.WARNING,
    )

    if domain is DomainKind.CODE_MBPP:
        extracted = [
            exp083.extract_python_code(it.fn_sig, it.fn_name, gen.text)
            for it, gen in zip(items, generations, strict=True)
        ]

        def _eval_one(idx: int) -> exp083.SandboxResult:
            it = items[idx]
            code, _ = extracted[idx]
            return exp083.run_unified_sandbox(
                code,
                setup_code=it.test_setup_code,
                visible_test=it.visible_test,
                hidden_tests=it.hidden_tests,
                timeout_s=sandbox_timeout_s,
                run_hidden=True,
            )

        workers = max(1, sandbox_workers)
        if workers == 1 or len(items) <= 1:
            sbx_list = [_eval_one(i) for i in range(len(items))]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                sbx_list = list(pool.map(_eval_one, range(len(items))))

        outcomes: list[UnifiedOutcome] = []
        for it, gen, (code, ext_ok), sbx in zip(
            items, generations, extracted, sbx_list, strict=True
        ):
            d_ast = exp083.normalize_ast_code(it.draft_text)
            c_ast = exp083.normalize_ast_code(code)
            reused = d_ast is not None and c_ast is not None and c_ast == d_ast
            propagated = (not it.draft_correct) and (not sbx.full_pass) and reused
            outcomes.append(
                UnifiedOutcome(
                    domain=domain,
                    item_id=it.item_id,
                    cluster_label=it.cluster_label,
                    policy_or_cell=cell.value,
                    checker_status=it.checker_status,
                    draft_correct=it.draft_correct,
                    stratum=it.stratum,
                    correct=sbx.full_pass,
                    hidden_escape=sbx.hidden_escape,
                    draft_reused=reused,
                    propagated_draft_error=propagated,
                    unparseable=(not ext_ok),
                    syntax_error=(not exp083.check_syntax_ok(code)),
                    timed_out=sbx.timed_out,
                    truncated=gen.truncated,
                    used_writer=uses_writer,
                    used_gate=uses_gate,
                    used_reader=True,
                    writer_prompt_tokens=it.writer_prompt_tokens if uses_writer else 0,
                    writer_gen_tokens=it.writer_gen_tokens if uses_writer else 0,
                    reader_prompt_tokens=gen.prompt_tokens,
                    reader_gen_tokens=gen.gen_tokens,
                    writer_elapsed_seconds=it.writer_elapsed_seconds if uses_writer else 0.0,
                    gate_elapsed_seconds=it.gate_elapsed_seconds if uses_gate else 0.0,
                    reader_elapsed_seconds=gen.elapsed_seconds,
                    predicted_answer_str=None,
                )
            )
        return outcomes

    # Math domains (`math_templated` & `math_gsm8k`) scored with exact Decimal equality.
    outcomes = []
    for it, gen in zip(items, generations, strict=True):
        pred_dec = extract_answer_decimal(gen.text)
        gold_dec = parse_decimal_token(it.gold_answer_str) if it.gold_answer_str is not None else None
        implied_dec = (
            parse_decimal_token(it.implied_draft_final_str)
            if it.implied_draft_final_str is not None
            else None
        )
        is_correct = decimals_equal(pred_dec, gold_dec)
        reused = (pred_dec is not None) and decimals_equal(pred_dec, implied_dec)
        propagated = (not it.draft_correct) and (not is_correct) and reused
        outcomes.append(
            UnifiedOutcome(
                domain=domain,
                item_id=it.item_id,
                cluster_label=it.cluster_label,
                policy_or_cell=cell.value,
                checker_status=it.checker_status,
                draft_correct=it.draft_correct,
                stratum=it.stratum,
                correct=is_correct,
                hidden_escape=False,
                draft_reused=reused,
                propagated_draft_error=propagated,
                unparseable=(pred_dec is None),
                syntax_error=False,
                timed_out=False,
                truncated=gen.truncated,
                used_writer=uses_writer,
                used_gate=uses_gate,
                used_reader=True,
                writer_prompt_tokens=it.writer_prompt_tokens if uses_writer else 0,
                writer_gen_tokens=it.writer_gen_tokens if uses_writer else 0,
                reader_prompt_tokens=gen.prompt_tokens,
                reader_gen_tokens=gen.gen_tokens,
                writer_elapsed_seconds=it.writer_elapsed_seconds if uses_writer else 0.0,
                gate_elapsed_seconds=it.gate_elapsed_seconds if uses_gate else 0.0,
                reader_elapsed_seconds=gen.elapsed_seconds,
                predicted_answer_str=format_canonical_decimal(pred_dec) if pred_dec is not None else None,
            )
        )
    return outcomes


def policy_cell_for_status(policy: PolicyArm, status: VerificationStatus) -> MessageCell:
    """Deterministic mapping from `(PolicyArm, VerificationStatus)` -> atomic `MessageCell`."""
    if policy is PolicyArm.SOLVE_SCRATCH:
        return MessageCell.SOLVE_SCRATCH
    if policy is PolicyArm.BARE_DRAFT:
        return MessageCell.BARE_DRAFT
    if policy is PolicyArm.ZERO_INFO_WARNING:
        return MessageCell.WARNING
    if policy is PolicyArm.LEGACY_CHECKER:
        return MessageCell.LEGACY_CHECKER

    if status is VerificationStatus.FAIL:
        return MessageCell.FAIL_CLEAN

    if status is VerificationStatus.UNCHECKED:
        if policy is PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT:
            return MessageCell.BARE_DRAFT
        if policy is PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING:
            return MessageCell.WARNING
        return MessageCell.UNCHECKED_CLEAN

    # status is VerificationStatus.PASS
    if policy is PolicyArm.SYMMETRIC_BANNER:
        return MessageCell.PASS_CLEAN
    if policy is PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT:
        return MessageCell.BARE_DRAFT
    if policy is PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING:
        return MessageCell.WARNING
    if policy is PolicyArm.SCOPE_BOUNDED_PASS:
        return MessageCell.SCOPE_PASS
    if policy is PolicyArm.PLACEBO_PASS_CONTROL:
        return MessageCell.PLACEBO
    if policy is PolicyArm.PASS_WITH_VERIFY:
        return MessageCell.PASS_VERIFY
    raise ValueError(f"Unsupported policy/status: {policy!r}, {status!r}")


def compose_policy_outcomes(
    items: Sequence[UnifiedItem],
    cell_outcomes_by_id: dict[MessageCell, dict[str, UnifiedOutcome]],
    policy: PolicyArm,
) -> list[UnifiedOutcome]:
    """Compose a full-stream policy from pre-scored atomic message cells with exact gate/writer costs."""
    uses_writer = policy in WRITER_USING_POLICIES
    uses_gate = policy in GATE_USING_POLICIES
    composed: list[UnifiedOutcome] = []
    for it in items:
        cell = policy_cell_for_status(policy, it.checker_status)
        base = cell_outcomes_by_id[cell][it.item_id]
        composed.append(
            UnifiedOutcome(
                domain=base.domain,
                item_id=base.item_id,
                cluster_label=base.cluster_label,
                policy_or_cell=policy.value,
                checker_status=base.checker_status,
                draft_correct=base.draft_correct,
                stratum=base.stratum,
                correct=base.correct,
                hidden_escape=base.hidden_escape,
                draft_reused=base.draft_reused,
                propagated_draft_error=base.propagated_draft_error,
                unparseable=base.unparseable,
                syntax_error=base.syntax_error,
                timed_out=base.timed_out,
                truncated=base.truncated,
                used_writer=uses_writer,
                used_gate=uses_gate,
                used_reader=base.used_reader,
                writer_prompt_tokens=it.writer_prompt_tokens if uses_writer else 0,
                writer_gen_tokens=it.writer_gen_tokens if uses_writer else 0,
                reader_prompt_tokens=base.reader_prompt_tokens,
                reader_gen_tokens=base.reader_gen_tokens,
                writer_elapsed_seconds=it.writer_elapsed_seconds if uses_writer else 0.0,
                gate_elapsed_seconds=it.gate_elapsed_seconds if uses_gate else 0.0,
                reader_elapsed_seconds=base.reader_elapsed_seconds,
                predicted_answer_str=base.predicted_answer_str,
            )
        )
    return composed


def paired_agresti_min_ci95(rescues: int, damage: int, n: int) -> tuple[float, float]:
    """Agresti-Min (2005) add-2 95% confidence interval for paired proportion difference."""
    if n <= 0:
        return (0.0, 0.0)
    n_adj = n + 2.0
    p10 = (rescues + 0.5) / n_adj
    p01 = (damage + 0.5) / n_adj
    diff = p10 - p01
    var = max(0.0, (p10 + p01 - diff * diff) / n_adj)
    half = 1.959963984540054 * math.sqrt(var)
    return (max(-1.0, diff - half), min(1.0, diff + half))


def holm_adjust_pvalues(pvalues: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down multiplicity adjustment."""
    if not pvalues:
        return {}
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[key] = running_max
    return adjusted


def compute_paired_contrast(
    candidate: Sequence[UnifiedOutcome],
    baseline: Sequence[UnifiedOutcome],
    *,
    lambda_escape: float = DEFAULT_LAMBDA_ESCAPE,
) -> PairedContrastStats:
    """Compute exact paired rescues/damage, Agresti-Min 95% CI, McNemar p, and escape utility."""
    if len(candidate) != len(baseline):
        raise ValueError(f"Paired length mismatch: {len(candidate)} vs {len(baseline)}")
    n = len(candidate)
    if n == 0:
        return PairedContrastStats(
            n=0,
            candidate_correct=0,
            baseline_correct=0,
            rescues=0,
            damage=0,
            both_correct=0,
            both_wrong=0,
            net_count=0,
            net_rate=0.0,
            paired_ci95_low=0.0,
            paired_ci95_high=0.0,
            mcnemar_p_two_sided=1.0,
            candidate_escapes=0,
            baseline_escapes=0,
            delta_escapes=0,
            delta_escape_rate=0.0,
            net_utility_lambda1=0.0,
            breakeven_lambda=None,
            strictly_dominates=False,
        )

    c_bits: list[str] = []
    b_bits: list[str] = []
    both_ok = 0
    both_bad = 0
    for c_o, b_o in zip(candidate, baseline, strict=True):
        if c_o.item_id != b_o.item_id:
            raise ValueError(f"Misaligned item_id in paired contrast: {c_o.item_id} != {b_o.item_id}")
        c_bits.append("1" if c_o.correct else "0")
        b_bits.append("1" if b_o.correct else "0")
        if c_o.correct and b_o.correct:
            both_ok += 1
        elif not c_o.correct and not b_o.correct:
            both_bad += 1

    mc = mcnemar_exact_bits("".join(c_bits), "".join(b_bits))
    rescues = mc["a1_b0"]
    damage = mc["a0_b1"]
    cand_ok = rescues + both_ok
    base_ok = damage + both_ok
    net_count = rescues - damage
    assert net_count == cand_ok - base_ok

    ci_lo, ci_hi = paired_agresti_min_ci95(rescues, damage, n)
    cand_esc = sum(1 for o in candidate if o.hidden_escape)
    base_esc = sum(1 for o in baseline if o.hidden_escape)
    delta_esc = cand_esc - base_esc
    net_util = float(net_count) - float(lambda_escape) * float(delta_esc)
    breakeven = (
        (net_count / delta_esc)
        if (delta_esc != 0 and (net_count * delta_esc) > 0)
        else None
    )
    strictly_dom = (net_count >= 0 and delta_esc <= 0) and (net_count > 0 or delta_esc < 0)

    return PairedContrastStats(
        n=n,
        candidate_correct=cand_ok,
        baseline_correct=base_ok,
        rescues=rescues,
        damage=damage,
        both_correct=both_ok,
        both_wrong=both_bad,
        net_count=net_count,
        net_rate=net_count / n,
        paired_ci95_low=ci_lo,
        paired_ci95_high=ci_hi,
        mcnemar_p_two_sided=float(mc["p_two_sided"]),
        candidate_escapes=cand_esc,
        baseline_escapes=base_esc,
        delta_escapes=delta_esc,
        delta_escape_rate=delta_esc / n,
        net_utility_lambda1=net_util,
        breakeven_lambda=breakeven,
        strictly_dominates=strictly_dom,
    )


def summarize_stratum_metrics(
    stratum_name: str,
    candidate: Sequence[UnifiedOutcome],
    scratch_baseline: Sequence[UnifiedOutcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> StratumMetrics:
    """Aggregate accuracy, overwrite, reuse, reasoning-length, escape, and FLOPs metrics."""
    n = len(candidate)
    vs_scratch = compute_paired_contrast(candidate, scratch_baseline)
    if n == 0:
        return StratumMetrics(
            stratum=stratum_name,
            n=0,
            correct_count=0,
            accuracy_rate=0.0,
            overwrite_count=0,
            overwrite_rate=0.0,
            draft_reuse_count=0,
            draft_reuse_rate=0.0,
            propagated_error_count=0,
            propagated_error_rate=0.0,
            hidden_escape_count=0,
            hidden_escape_rate=0.0,
            unparseable_count=0,
            unparseable_rate=0.0,
            syntax_error_count=0,
            syntax_error_rate=0.0,
            timeout_count=0,
            timeout_rate=0.0,
            truncation_count=0,
            truncation_rate=0.0,
            mean_reader_gen_tokens=0.0,
            median_reader_gen_tokens=0.0,
            short_completion_lt20_count=0,
            short_completion_lt20_rate=0.0,
            writer_calls=0,
            gate_calls=0,
            reader_calls=0,
            mean_writer_prompt_tokens=0.0,
            mean_writer_gen_tokens=0.0,
            mean_reader_prompt_tokens=0.0,
            mean_total_tokens=0.0,
            total_tokens_sum=0,
            total_writer_seconds=0.0,
            total_gate_seconds=0.0,
            total_reader_seconds=0.0,
            total_wall_clock_seconds=0.0,
            param_weighted_flops_ratio_vs_scratch=0.0,
            vs_scratch=vs_scratch,
        )

    ok_cnt = sum(o.correct for o in candidate)
    right_drafts = [o for o in candidate if o.draft_correct]
    ow_cnt = sum(not o.correct for o in right_drafts)
    ow_rate = (ow_cnt / len(right_drafts)) if right_drafts else 0.0

    reuse_cnt = sum(o.draft_reused for o in candidate)
    prop_cnt = sum(o.propagated_draft_error for o in candidate)
    esc_cnt = sum(o.hidden_escape for o in candidate)
    unp_cnt = sum(o.unparseable for o in candidate)
    syn_cnt = sum(o.syntax_error for o in candidate)
    tmo_cnt = sum(o.timed_out for o in candidate)
    trn_cnt = sum(o.truncated for o in candidate)
    short_cnt = sum(o.is_short_lt20 for o in candidate)

    r_gen_list = [o.reader_gen_tokens for o in candidate]
    wp_sum = sum(o.writer_prompt_tokens for o in candidate)
    wg_sum = sum(o.writer_gen_tokens for o in candidate)
    rp_sum = sum(o.reader_prompt_tokens for o in candidate)
    rg_sum = sum(r_gen_list)
    tot_sum = sum(o.total_tokens for o in candidate)

    w_sec = sum(o.writer_elapsed_seconds for o in candidate)
    g_sec = sum(o.gate_elapsed_seconds for o in candidate)
    r_sec = sum(o.reader_elapsed_seconds for o in candidate)

    cand_flops = writer_params_b * (wp_sum + wg_sum) + reader_params_b * (rp_sum + rg_sum)
    scratch_flops = reader_params_b * sum(o.reader_total_tokens for o in scratch_baseline)
    flops_ratio = (cand_flops / scratch_flops) if scratch_flops > 0 else 0.0

    return StratumMetrics(
        stratum=stratum_name,
        n=n,
        correct_count=ok_cnt,
        accuracy_rate=ok_cnt / n,
        overwrite_count=ow_cnt,
        overwrite_rate=ow_rate,
        draft_reuse_count=reuse_cnt,
        draft_reuse_rate=reuse_cnt / n,
        propagated_error_count=prop_cnt,
        propagated_error_rate=prop_cnt / n,
        hidden_escape_count=esc_cnt,
        hidden_escape_rate=esc_cnt / n,
        unparseable_count=unp_cnt,
        unparseable_rate=unp_cnt / n,
        syntax_error_count=syn_cnt,
        syntax_error_rate=syn_cnt / n,
        timeout_count=tmo_cnt,
        timeout_rate=tmo_cnt / n,
        truncation_count=trn_cnt,
        truncation_rate=trn_cnt / n,
        mean_reader_gen_tokens=rg_sum / n,
        median_reader_gen_tokens=float(statistics.median(r_gen_list)),
        short_completion_lt20_count=short_cnt,
        short_completion_lt20_rate=short_cnt / n,
        writer_calls=sum(o.used_writer for o in candidate),
        gate_calls=sum(o.used_gate for o in candidate),
        reader_calls=sum(o.used_reader for o in candidate),
        mean_writer_prompt_tokens=wp_sum / n,
        mean_writer_gen_tokens=wg_sum / n,
        mean_reader_prompt_tokens=rp_sum / n,
        mean_total_tokens=tot_sum / n,
        total_tokens_sum=tot_sum,
        total_writer_seconds=w_sec,
        total_gate_seconds=g_sec,
        total_reader_seconds=r_sec,
        total_wall_clock_seconds=w_sec + g_sec + r_sec,
        param_weighted_flops_ratio_vs_scratch=flops_ratio,
        vs_scratch=vs_scratch,
    )


def compute_reliance_law_summary(
    pass_outcomes: Sequence[UnifiedOutcome],
    bare_outcomes: Sequence[UnifiedOutcome],
    scratch_outcomes: Sequence[UnifiedOutcome],
    *,
    legacy_outcomes: Sequence[UnifiedOutcome] | None = None,
) -> dict[str, Any]:
    """Compute Opus 5.6 reliance-law test on `checker_pass` items:
    `Δacc(PASS vs bare) ≈ (r_PASS - r_bare) * (π - s)`.
    """
    n = len(pass_outcomes)
    if n == 0:
        return {"n_checker_pass": 0}
    pi_draft = sum(o.draft_correct for o in pass_outcomes) / n
    s_solo = sum(o.correct for o in scratch_outcomes) / n
    r_pass = sum(o.draft_reused for o in pass_outcomes) / n
    r_bare = sum(o.draft_reused for o in bare_outcomes) / n
    acc_pass = sum(o.correct for o in pass_outcomes) / n
    acc_bare = sum(o.correct for o in bare_outcomes) / n
    pred_delta = (r_pass - r_bare) * (pi_draft - s_solo)
    obs_delta = acc_pass - acc_bare
    out: dict[str, Any] = {
        "n_checker_pass": n,
        "pi_draft_acc_given_pass": pi_draft,
        "s_solo_acc_given_pass": s_solo,
        "pi_minus_s": pi_draft - s_solo,
        "r_pass_clean": r_pass,
        "r_bare_draft": r_bare,
        "delta_r_pass_minus_bare": r_pass - r_bare,
        "predicted_delta_acc_pass_vs_bare": pred_delta,
        "observed_delta_acc_pass_vs_bare": obs_delta,
        "residual_obs_minus_pred": obs_delta - pred_delta,
        "predicted_sign_matches_observed": (
            (pred_delta == 0.0 and obs_delta == 0.0) or (pred_delta * obs_delta > 0.0)
        ),
    }
    if legacy_outcomes is not None and len(legacy_outcomes) == n:
        r_leg = sum(o.draft_reused for o in legacy_outcomes) / n
        acc_leg = sum(o.correct for o in legacy_outcomes) / n
        out.update(
            r_legacy_checker=r_leg,
            predicted_delta_acc_legacy_vs_bare=(r_leg - r_bare) * (pi_draft - s_solo),
            observed_delta_acc_legacy_vs_bare=acc_leg - acc_bare,
        )
    return out


def compute_template_clustered_contrast(
    candidate: Sequence[UnifiedOutcome],
    baseline: Sequence[UnifiedOutcome],
) -> dict[str, Any]:
    """Cluster-level summary across templates (fixes pseudo-replication on `math_templated`)."""
    clusters: dict[str, list[tuple[UnifiedOutcome, UnifiedOutcome]]] = {}
    for c_o, b_o in zip(candidate, baseline, strict=True):
        clusters.setdefault(c_o.cluster_label, []).append((c_o, b_o))
    per_cluster: dict[str, Any] = {}
    pos = 0
    neg = 0
    ties = 0
    diffs: list[float] = []
    for cl_name, pairs in sorted(clusters.items()):
        st = compute_paired_contrast([p[0] for p in pairs], [p[1] for p in pairs])
        per_cluster[cl_name] = {
            "n": st.n,
            "net_count": st.net_count,
            "net_rate": st.net_rate,
            "rescues": st.rescues,
            "damage": st.damage,
        }
        diffs.append(st.net_rate)
        if st.net_count > 0:
            pos += 1
        elif st.net_count < 0:
            neg += 1
        else:
            ties += 1
    sign_p = exact_tail(pos, neg) if (pos + neg) > 0 else 1.0
    return {
        "n_clusters": len(clusters),
        "clusters_positive": pos,
        "clusters_negative": neg,
        "clusters_tied": ties,
        "cluster_mean_net_rate": (sum(diffs) / len(diffs)) if diffs else 0.0,
        "cluster_sign_test_p_two_sided": sign_p,
        "per_cluster": per_cluster,
    }


def evaluate_three_part_win_rule(
    contrast_by_stratum: dict[str, dict[str, Any]],
    *,
    holm_p_false_pass: float,
    true_pass_ni_margin: float = DEFAULT_TRUE_PASS_NI_MARGIN,
) -> dict[str, Any]:
    """Evaluate Opus 5.6's strict 3-part win rule (candidate vs `symmetric_banner`)."""
    tp = contrast_by_stratum[VerificationStratum.TRUE_PASS.value]
    fp = contrast_by_stratum[VerificationStratum.FALSE_PASS.value]
    all_u = contrast_by_stratum["all_unselected"]

    c1_tp_ni = (tp["n"] > 0) and (float(tp["paired_ci95_low"]) > true_pass_ni_margin)
    c2_fp_sup = (fp["n"] > 0) and (int(fp["net_count"]) > 0) and (holm_p_false_pass < 0.05)
    c3_full_util = float(all_u["net_utility_lambda1"]) > 0.0

    return {
        "all_three_met": bool(c1_tp_ni and c2_fp_sup and c3_full_util),
        "part1_true_pass_non_inferior": c1_tp_ni,
        "part1_true_pass_ci95_low": float(tp["paired_ci95_low"]),
        "part1_margin": true_pass_ni_margin,
        "part2_false_pass_superior_holm": c2_fp_sup,
        "part2_false_pass_net_count": int(fp["net_count"]),
        "part2_false_pass_holm_p": holm_p_false_pass,
        "part3_full_stream_utility_gt_0": c3_full_util,
        "part3_net_utility_lambda1": float(all_u["net_utility_lambda1"]),
        "strictly_dominates_full_stream": bool(all_u["strictly_dominates"]),
    }


# ---------------------------------------------------------------------------
# Per-Domain × Per-Reader Evaluation Engine
# ---------------------------------------------------------------------------


def _eligible_indices_for_cell(items: Sequence[UnifiedItem], cell: MessageCell) -> list[int]:
    """Return the exact subset of item indices where `cell` is evaluated (zero wasted GPU passes!)."""
    if cell in (
        MessageCell.SOLVE_SCRATCH,
        MessageCell.BARE_DRAFT,
        MessageCell.WARNING,
        MessageCell.LEGACY_CHECKER,
    ):
        return list(range(len(items)))
    if cell in (
        MessageCell.PASS_CLEAN,
        MessageCell.SCOPE_PASS,
        MessageCell.PLACEBO,
        MessageCell.PASS_VERIFY,
    ):
        return [i for i, it in enumerate(items) if it.checker_status is VerificationStatus.PASS]
    if cell is MessageCell.FAIL_CLEAN:
        return [i for i, it in enumerate(items) if it.checker_status is VerificationStatus.FAIL]
    if cell is MessageCell.UNCHECKED_CLEAN:
        return [i for i, it in enumerate(items) if it.checker_status is VerificationStatus.UNCHECKED]
    raise ValueError(f"Unsupported MessageCell: {cell!r}")


def summarize_domain_pool(items: Sequence[UnifiedItem]) -> dict[str, Any]:
    """Summarize unselected draft pool composition and verify exact stratum partition."""
    n = len(items)
    counts = {s.value: sum(it.stratum is s for it in items) for s in ALL_STRATA}
    assert sum(counts.values()) == n, f"Stratum partition sum mismatch: {counts} vs {n}"
    n_pass = counts[VerificationStratum.TRUE_PASS.value] + counts[VerificationStratum.FALSE_PASS.value]
    n_fail = counts[VerificationStratum.TRUE_FAIL.value] + counts[VerificationStratum.FALSE_FAIL.value]
    n_right = sum(it.draft_correct for it in items)
    return {
        "n": n,
        "strata": counts,
        "stratum_sum_equals_n": (sum(counts.values()) == n),
        "checker_pass": n_pass,
        "checker_fail": n_fail,
        "checker_unchecked": counts[VerificationStratum.UNCHECKED.value],
        "draft_right": n_right,
        "draft_wrong": n - n_right,
        "draft_acc_given_pass_pi": (
            counts[VerificationStratum.TRUE_PASS.value] / n_pass if n_pass else 0.0
        ),
        "false_pass_share_of_pass": (
            counts[VerificationStratum.FALSE_PASS.value] / n_pass if n_pass else 0.0
        ),
        "mean_gate_elapsed_seconds": (
            sum(it.gate_elapsed_seconds for it in items) / n if n else 0.0
        ),
    }


def evaluate_reader_on_domain(
    backend: UnifiedGenBackend,
    items: Sequence[UnifiedItem],
    *,
    writer_params_b: float,
    max_new_tokens: int = 512,
    sandbox_timeout_s: float = exp083.DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
    cache_dir: Path | None = None,
    false_pass_samples: int = 0,
    sample_temperature: float = 0.7,
) -> tuple[dict[str, Any], dict[PolicyArm, list[UnifiedOutcome]]]:
    """Run all atomic message cells once on eligible items, compose all policies, and score."""
    t0 = time.perf_counter()
    domain = items[0].domain
    cache_fingerprint = json.dumps(
        {
            "max_new_tokens": max_new_tokens,
            "items": [
                [
                    it.item_id,
                    it.draft_text,
                    it.checker_status.value,
                    it.visible_test,
                    it.code_visible_tests,
                ]
                for it in items
            ],
        },
        separators=(",", ":"),
    )
    pool_hash = hashlib.sha256(cache_fingerprint.encode("utf-8")).hexdigest()[:16]
    rcache: Path | None = None
    if cache_dir is not None:
        rcache = (
            cache_dir
            / domain.value
            / f"{_safe_slug(backend.model_id)}_{len(items)}_t{max_new_tokens}_{pool_hash}"
        )
        rcache.mkdir(parents=True, exist_ok=True)

    # For math_templated, count writer tokens under active reader tokenizer for uniform FLOPs units!
    if domain is DomainKind.MATH_TEMPLATED:
        items = [
            replace(
                it,
                writer_prompt_tokens=backend.count_tokens(it.writer_prompt_text),
                writer_gen_tokens=backend.count_tokens(it.draft_text),
            )
            for it in items
        ]

    cell_outcomes_by_id: dict[MessageCell, dict[str, UnifiedOutcome]] = {}
    for cell in ORDERED_CELLS:
        idxs = _eligible_indices_for_cell(items, cell)
        sub_items = [items[i] for i in idxs]
        if not sub_items:
            cell_outcomes_by_id[cell] = {}
            continue

        prompts = [build_unified_prompt(it, cell) for it in sub_items]
        for pr, it in zip(prompts, sub_items, strict=True):
            assert_no_prompt_leakage(pr, it)

        cpath = (rcache / f"cell_{cell.value}.json") if rcache is not None else None
        gens: list[GenerationOutput] | None = None
        if cpath is not None and cpath.exists():
            rows = json.loads(cpath.read_text(encoding="utf-8"))
            if [str(r["item_id"]) for r in rows] == [it.item_id for it in sub_items]:
                gens = [
                    GenerationOutput(
                        text=str(r["text"]),
                        prompt_tokens=int(r["prompt_tokens"]),
                        gen_tokens=int(r["gen_tokens"]),
                        truncated=bool(r["truncated"]),
                        elapsed_seconds=float(r["elapsed_seconds"]),
                    )
                    for r in rows
                ]

        if gens is None:
            nested = backend.generate(prompts, max_new_tokens=max_new_tokens, temperature=0.0, n_samples=1)
            gens = [s[0] for s in nested]
            if cpath is not None:
                cpath.write_text(
                    json.dumps(
                        [
                            {"item_id": it.item_id, **asdict(g)}
                            for it, g in zip(sub_items, gens, strict=True)
                        ],
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        scored = score_cell_completions(
            sub_items,
            cell,
            gens,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
        )
        cell_outcomes_by_id[cell] = {o.item_id: o for o in scored}

    # Deterministically compose all full-stream policies from the scored atomic cells.
    policy_outcomes: dict[PolicyArm, list[UnifiedOutcome]] = {
        pol: compose_policy_outcomes(items, cell_outcomes_by_id, pol)
        for pol in ORDERED_POLICIES
    }
    scratch = policy_outcomes[PolicyArm.SOLVE_SCRATCH]

    strata_masks: dict[str, list[int]] = {
        "all_unselected": list(range(len(items))),
        VerificationStratum.TRUE_PASS.value: [
            i for i, it in enumerate(items) if it.stratum is VerificationStratum.TRUE_PASS
        ],
        VerificationStratum.FALSE_PASS.value: [
            i for i, it in enumerate(items) if it.stratum is VerificationStratum.FALSE_PASS
        ],
        VerificationStratum.TRUE_FAIL.value: [
            i for i, it in enumerate(items) if it.stratum is VerificationStratum.TRUE_FAIL
        ],
        VerificationStratum.FALSE_FAIL.value: [
            i for i, it in enumerate(items) if it.stratum is VerificationStratum.FALSE_FAIL
        ],
        VerificationStratum.UNCHECKED.value: [
            i for i, it in enumerate(items) if it.stratum is VerificationStratum.UNCHECKED
        ],
        "checker_pass": [
            i for i, it in enumerate(items) if it.checker_status is VerificationStatus.PASS
        ],
        "checker_fail": [
            i for i, it in enumerate(items) if it.checker_status is VerificationStatus.FAIL
        ],
    }

    policies_summary: dict[str, Any] = {}
    for pol in ORDERED_POLICIES:
        outs = policy_outcomes[pol]
        per_stratum = {
            s_name: asdict(
                summarize_stratum_metrics(
                    s_name,
                    [outs[i] for i in idxs],
                    [scratch[i] for i in idxs],
                    writer_params_b=writer_params_b,
                    reader_params_b=backend.params_b,
                )
            )
            for s_name, idxs in strata_masks.items()
        }
        policies_summary[pol.value] = {
            "strata": per_stratum,
            "correct_bits": "".join("1" if o.correct else "0" for o in outs),
            "escape_bits": "".join("1" if o.hidden_escape else "0" for o in outs),
            "reuse_bits": "".join("1" if o.draft_reused else "0" for o in outs),
        }

    # Exact paired contrasts across all key strata.
    contrast_defs: dict[str, tuple[PolicyArm, PolicyArm]] = {
        "pass_clean_vs_bare_draft": (PolicyArm.SYMMETRIC_BANNER, PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT),
        "asym_silent_vs_symmetric": (PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, PolicyArm.SYMMETRIC_BANNER),
        "asym_warning_vs_symmetric": (PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, PolicyArm.SYMMETRIC_BANNER),
        "asym_warning_vs_warning": (PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, PolicyArm.ZERO_INFO_WARNING),
        "asym_warning_vs_scratch": (PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, PolicyArm.SOLVE_SCRATCH),
        "asym_silent_vs_scratch": (PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, PolicyArm.SOLVE_SCRATCH),
        "asym_silent_vs_bare": (PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, PolicyArm.BARE_DRAFT),
        "scope_pass_vs_symmetric": (PolicyArm.SCOPE_BOUNDED_PASS, PolicyArm.SYMMETRIC_BANNER),
        "scope_pass_vs_asym_silent": (PolicyArm.SCOPE_BOUNDED_PASS, PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT),
        "scope_pass_vs_asym_warning": (PolicyArm.SCOPE_BOUNDED_PASS, PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING),
        "scope_pass_vs_placebo": (PolicyArm.SCOPE_BOUNDED_PASS, PolicyArm.PLACEBO_PASS_CONTROL),
        "pass_verify_vs_symmetric": (PolicyArm.PASS_WITH_VERIFY, PolicyArm.SYMMETRIC_BANNER),
        "pass_verify_vs_bare": (PolicyArm.PASS_WITH_VERIFY, PolicyArm.BARE_DRAFT),
        "legacy_vs_symmetric": (PolicyArm.LEGACY_CHECKER, PolicyArm.SYMMETRIC_BANNER),
        "legacy_vs_bare": (PolicyArm.LEGACY_CHECKER, PolicyArm.BARE_DRAFT),
        "warning_vs_symmetric": (PolicyArm.ZERO_INFO_WARNING, PolicyArm.SYMMETRIC_BANNER),
        "symmetric_vs_scratch": (PolicyArm.SYMMETRIC_BANNER, PolicyArm.SOLVE_SCRATCH),
    }

    paired_contrasts: dict[str, Any] = {}
    for cname, (pol_a, pol_b) in contrast_defs.items():
        paired_contrasts[cname] = {
            s_name: asdict(
                compute_paired_contrast(
                    [policy_outcomes[pol_a][i] for i in idxs],
                    [policy_outcomes[pol_b][i] for i in idxs],
                )
            )
            for s_name, idxs in strata_masks.items()
        }

    # Reliance-law decomposition on checker_pass items.
    cp_idxs = strata_masks["checker_pass"]
    reliance_law = compute_reliance_law_summary(
        [policy_outcomes[PolicyArm.SYMMETRIC_BANNER][i] for i in cp_idxs],
        [policy_outcomes[PolicyArm.BARE_DRAFT][i] for i in cp_idxs],
        [policy_outcomes[PolicyArm.SOLVE_SCRATCH][i] for i in cp_idxs],
        legacy_outcomes=[policy_outcomes[PolicyArm.LEGACY_CHECKER][i] for i in cp_idxs],
    )

    # Template-clustered inference for math_templated.
    template_clustered: dict[str, Any] | None = None
    if domain is DomainKind.MATH_TEMPLATED:
        template_clustered = {
            "asym_silent_vs_symmetric": compute_template_clustered_contrast(
                policy_outcomes[PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT],
                policy_outcomes[PolicyArm.SYMMETRIC_BANNER],
            ),
            "asym_warning_vs_symmetric": compute_template_clustered_contrast(
                policy_outcomes[PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING],
                policy_outcomes[PolicyArm.SYMMETRIC_BANNER],
            ),
            "legacy_vs_bare": compute_template_clustered_contrast(
                policy_outcomes[PolicyArm.LEGACY_CHECKER],
                policy_outcomes[PolicyArm.BARE_DRAFT],
            ),
        }

    # Optional multi-sample temperature robustness check on `false_pass` items.
    sampled_false_pass: dict[str, Any] | None = None
    if false_pass_samples > 0:
        fp_idxs = strata_masks[VerificationStratum.FALSE_PASS.value]
        fp_items = [items[i] for i in fp_idxs]
        if fp_items:
            sampled_false_pass = {"n_false_pass": len(fp_items), "n_samples": false_pass_samples, "temperature": sample_temperature, "cells": {}}
            for scell in (MessageCell.BARE_DRAFT, MessageCell.PASS_CLEAN, MessageCell.WARNING, MessageCell.SCOPE_PASS):
                prompts = [build_unified_prompt(it, scell) for it in fp_items]
                for pr, it in zip(prompts, fp_items, strict=True):
                    assert_no_prompt_leakage(pr, it)
                nested_s = backend.generate(
                    prompts,
                    max_new_tokens=max_new_tokens,
                    temperature=sample_temperature,
                    n_samples=false_pass_samples,
                )
                per_item_rates: list[float] = []
                for it, sample_gens in zip(fp_items, nested_s, strict=True):
                    scored_s = score_cell_completions(
                        [it] * len(sample_gens),
                        scell,
                        sample_gens,
                        sandbox_timeout_s=sandbox_timeout_s,
                        sandbox_workers=1,
                    )
                    per_item_rates.append(sum(o.correct for o in scored_s) / len(scored_s))
                sampled_false_pass["cells"][scell.value] = {
                    "mean_pass_rate": sum(per_item_rates) / len(per_item_rates),
                }

    elapsed = time.perf_counter() - t0
    reader_result: dict[str, Any] = {
        "reader_model": backend.model_id,
        "backend": backend.backend_kind.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "max_new_tokens": max_new_tokens,
        "elapsed_seconds": elapsed,
        "policies": policies_summary,
        "paired_contrasts": paired_contrasts,
        "reliance_law": reliance_law,
        "template_clustered": template_clustered,
        "sampled_false_pass": sampled_false_pass,
    }
    return reader_result, policy_outcomes


def attach_holm_and_win_rules(domain_readers: dict[str, Any]) -> dict[str, Any]:
    """Compute cross-reader Holm-adjusted p-values, 3-part win rules, and item-clustered summary."""
    candidate_contrasts = (
        "asym_silent_vs_symmetric",
        "asym_warning_vs_symmetric",
        "scope_pass_vs_symmetric",
        "pass_clean_vs_bare_draft",
    )
    holm_by_contrast: dict[str, dict[str, float]] = {}
    for cname in candidate_contrasts:
        raw_ps = {
            r_id: float(rdata["paired_contrasts"][cname][VerificationStratum.FALSE_PASS.value]["mcnemar_p_two_sided"])
            for r_id, rdata in domain_readers.items()
        }
        holm_by_contrast[cname] = holm_adjust_pvalues(raw_ps)

    for r_id, rdata in domain_readers.items():
        win_rules: dict[str, Any] = {}
        for cname in ("asym_silent_vs_symmetric", "asym_warning_vs_symmetric", "scope_pass_vs_symmetric"):
            win_rules[cname] = evaluate_three_part_win_rule(
                rdata["paired_contrasts"][cname],
                holm_p_false_pass=holm_by_contrast[cname][r_id],
            )
        rdata["holm_false_pass_pvalues"] = {
            cname: holm_by_contrast[cname][r_id] for cname in candidate_contrasts
        }
        rdata["three_part_win_rules"] = win_rules

    # Item-clustered pooled-reader mean accuracy difference on `false_pass` and `all_unselected`.
    reader_ids = list(domain_readers.keys())
    pooled: dict[str, Any] = {"n_readers": len(reader_ids)}
    if reader_ids:
        for cname, (pol_a, pol_b) in (
            ("asym_silent_vs_symmetric", (PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT, PolicyArm.SYMMETRIC_BANNER)),
            ("asym_warning_vs_symmetric", (PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING, PolicyArm.SYMMETRIC_BANNER)),
            ("scope_pass_vs_symmetric", (PolicyArm.SCOPE_BOUNDED_PASS, PolicyArm.SYMMETRIC_BANNER)),
            ("legacy_vs_bare", (PolicyArm.LEGACY_CHECKER, PolicyArm.BARE_DRAFT)),
        ):
            bits_a = [domain_readers[r]["policies"][pol_a.value]["correct_bits"] for r in reader_ids]
            bits_b = [domain_readers[r]["policies"][pol_b.value]["correct_bits"] for r in reader_ids]
            n_items = len(bits_a[0]) if bits_a else 0
            if n_items > 0:
                item_deltas = [
                    sum(int(bits_a[k][i]) - int(bits_b[k][i]) for k in range(len(reader_ids)))
                    / len(reader_ids)
                    for i in range(n_items)
                ]
                mean_d = sum(item_deltas) / n_items
                var_d = (
                    sum((x - mean_d) ** 2 for x in item_deltas) / (n_items - 1)
                    if n_items > 1
                    else 0.0
                )
                se_d = math.sqrt(var_d / n_items) if n_items > 1 else 0.0
                pooled[cname] = {
                    "n_items": n_items,
                    "item_clustered_mean_delta": mean_d,
                    "item_clustered_se": se_d,
                    "item_clustered_ci95_low": mean_d - 1.959963984540054 * se_d,
                    "item_clustered_ci95_high": mean_d + 1.959963984540054 * se_d,
                }
    return {
        "holm_false_pass_pvalues": holm_by_contrast,
        "item_clustered_pooled_readers": pooled,
    }


def evaluate_kill_triggers(domains_payload: dict[str, Any]) -> dict[str, Any]:
    """Check preregistered EXP-085 kill/quality gates across all evaluated domains & readers."""
    max_unparseable = 0.0
    max_unparseable_where = "none"
    max_scratch_trunc = 0.0
    max_timeout = 0.0
    gsm8k_gate_failed = False

    for d_name, ddata in domains_payload.items():
        if d_name == DomainKind.MATH_GSM8K.value:
            pg = ddata.get("source_meta", {}).get("parser_gate", {})
            if pg and not pg.get("parser_quality_gate_passed", True):
                gsm8k_gate_failed = True
        for r_id, rdata in ddata.get("readers", {}).items():
            for pol in ORDERED_POLICIES:
                st = rdata["policies"][pol.value]["strata"]["all_unselected"]
                u = float(st["unparseable_rate"])
                if u > max_unparseable:
                    max_unparseable = u
                    max_unparseable_where = f"{d_name}:{r_id}:{pol.value}"
                max_timeout = max(max_timeout, float(st["timeout_rate"]))
                if pol is PolicyArm.SOLVE_SCRATCH:
                    max_scratch_trunc = max(max_scratch_trunc, float(st["truncation_rate"]))

    triggers = {
        "unparseable_gt_10pct": max_unparseable > 0.10,
        "scratch_truncation_gt_15pct": max_scratch_trunc > 0.15,
        "timeout_gt_10pct": max_timeout > 0.10,
        "gsm8k_parser_gate_failed": gsm8k_gate_failed,
    }
    return {
        "any_triggered": any(triggers.values()),
        "triggers": triggers,
        "observed": {
            "max_unparseable_rate": max_unparseable,
            "max_unparseable_where": max_unparseable_where,
            "max_scratch_truncation_rate": max_scratch_trunc,
            "max_timeout_rate": max_timeout,
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a compact Markdown summary directly from the structured JSON payload."""
    lines = [
        f"# EXP-085 — Direct Controlled Test of Asymmetric Verification Reporting (`stage={payload['config']['stage']}`)",
        "",
        f"- Kill triggers: `any_triggered={payload['kill_triggers']['any_triggered']}` "
        f"(`triggers={payload['kill_triggers']['triggers']}`).",
        "",
    ]
    for d_name, ddata in payload["domains"].items():
        pool = ddata["pool_composition"]
        st = pool["strata"]
        lines.append(f"## Domain: `{d_name}` (`n={pool['n']}`)")
        lines.append(
            f"- Pool strata: `true_pass={st['true_pass']}`, `false_pass={st['false_pass']}`, "
            f"`true_fail={st['true_fail']}`, `false_fail={st['false_fail']}`, "
            f"`unchecked={st['unchecked']}` (`pi={pool['draft_acc_given_pass_pi']*100:.1f}%`)."
        )
        if d_name == DomainKind.MATH_GSM8K.value:
            pg = ddata["source_meta"].get("parser_gate", {})
            lines.append(
                f"- GSM8K AST Parser Gate: coverage=`{pg.get('coverage_rate', 0)*100:.1f}%`, "
                f"false_fail_on_right=`{pg.get('false_fail_rate_on_right', 0)*100:.2f}%`, "
                f"`false_pass={pg.get('false_pass_count', 0)}`, "
                f"`passed={pg.get('parser_quality_gate_passed')}`."
            )
        lines.append("")
        for r_id, rdata in ddata.get("readers", {}).items():
            lines.append(f"### Reader: `{r_id}` ({rdata['backend']}, {rdata['reader_params_b']}B)")
            lines.append("")
            lines.append(
                "| Policy | All Acc | True-Pass (OW%) | False-Pass | True-Fail | Esc | "
                "Mean Tok (<20%) | FLOPs | vs Sym (Net, p) |"
            )
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for pol in ORDERED_POLICIES:
                ps = rdata["policies"][pol.value]["strata"]
                a = ps["all_unselected"]
                tp = ps[VerificationStratum.TRUE_PASS.value]
                fp = ps[VerificationStratum.FALSE_PASS.value]
                tf = ps[VerificationStratum.TRUE_FAIL.value]
                sym_str = "ref"
                cname_map = {
                    PolicyArm.ASYMMETRIC_FAIL_ONLY_SILENT: "asym_silent_vs_symmetric",
                    PolicyArm.ASYMMETRIC_FAIL_ONLY_WARNING: "asym_warning_vs_symmetric",
                    PolicyArm.SCOPE_BOUNDED_PASS: "scope_pass_vs_symmetric",
                    PolicyArm.PASS_WITH_VERIFY: "pass_verify_vs_symmetric",
                    PolicyArm.LEGACY_CHECKER: "legacy_vs_symmetric",
                    PolicyArm.ZERO_INFO_WARNING: "warning_vs_symmetric",
                }
                if pol in cname_map:
                    c_all = rdata["paired_contrasts"][cname_map[pol]]["all_unselected"]
                    sym_str = f"{c_all['net_count']:+d} (p={c_all['mcnemar_p_two_sided']:.3g})"
                lines.append(
                    f"| `{pol.value}` | {a['accuracy_rate']*100:.1f}% ({a['correct_count']}/{a['n']}) "
                    f"| {tp['accuracy_rate']*100:.1f}% ({tp['overwrite_rate']*100:.1f}%) "
                    f"| {fp['accuracy_rate']*100:.1f}% ({fp['correct_count']}/{fp['n']}) "
                    f"| {tf['accuracy_rate']*100:.1f}% ({tf['correct_count']}/{tf['n']}) "
                    f"| {a['hidden_escape_count']} "
                    f"| {a['mean_reader_gen_tokens']:.1f} ({a['short_completion_lt20_rate']*100:.0f}%) "
                    f"| {a['param_weighted_flops_ratio_vs_scratch']:.2f}x "
                    f"| {sym_str} |"
                )
            rl = rdata["reliance_law"]
            if rl.get("n_checker_pass", 0) > 0:
                lines.append("")
                lines.append(
                    f"- **Reliance law (`checker_pass` n={rl['n_checker_pass']}):** "
                    f"π={rl['pi_draft_acc_given_pass']:.3f}, s={rl['s_solo_acc_given_pass']:.3f}, "
                    f"Δr={rl['delta_r_pass_minus_bare']:+.3f} -> "
                    f"pred Δacc={rl['predicted_delta_acc_pass_vs_bare']:+.4f}, "
                    f"obs Δacc={rl['observed_delta_acc_pass_vs_bare']:+.4f}."
                )
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Orchestrator
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-085: Direct controlled test of asymmetric verification reporting."
    )
    ap.add_argument(
        "--stage",
        type=str,
        default=RunStage.GATE.value,
        choices=[s.value for s in RunStage],
        help="`gate` (fast math_templated + code_mbpp n=160), `full` (all 3 domains + full GSM8K), or `gsm8k_train_gate`.",
    )
    ap.add_argument(
        "--domains",
        nargs="+",
        default=None,
        choices=[d.value for d in DomainKind],
        help="Optional explicit list of domains overriding stage default.",
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Single reader shorthand (e.g., `--model fake` for offline CPU L0/L1 smoke).",
    )
    ap.add_argument(
        "--readers",
        nargs="+",
        default=list(DEFAULT_READERS),
        help="Reader model IDs (ignored if `--model` is set).",
    )
    ap.add_argument(
        "--writer-model",
        type=str,
        default=DEFAULT_WRITER_MODEL,
        help="Small-model writer for live unselected code_mbpp & math_gsm8k drafts.",
    )
    ap.add_argument(
        "--backend",
        type=str,
        default=BackendKind.AUTO.value,
        choices=[b.value for b in BackendKind],
        help="Inference backend (`auto`, `fake`, `vllm`, `hf`).",
    )
    ap.add_argument("--math-n", type=int, default=DEFAULT_MATH_N)
    ap.add_argument("--mbpp-n", type=int, default=None, help="Override MBPP task count.")
    ap.add_argument(
        "--mbpp-config",
        type=str,
        default=None,
        choices=["sanitized", "full"],
        help="MBPP HF config (`sanitized` default in gate, `full` default in full).",
    )
    ap.add_argument("--mbpp-split", type=str, default="test")
    ap.add_argument(
        "--mbpp-extra-splits",
        nargs="*",
        default=None,
        help="Extra MBPP splits to reach >=50 hidden_escape drafts (e.g., validation).",
    )
    ap.add_argument(
        "--code-visible-tests",
        type=int,
        default=1,
        help="Number of visible assertions shown to code gate/prompt (1 default; 2-3 for sign-flip law).",
    )
    ap.add_argument(
        "--mbpp-source",
        type=str,
        default=exp083.TaskSource.AUTO.value,
        choices=[s.value for s in exp083.TaskSource],
    )
    ap.add_argument("--mbpp-tasks-path", type=Path, default=None)
    ap.add_argument("--gsm8k-n", type=int, default=None, help="Override GSM8K problem count.")
    ap.add_argument("--gsm8k-split", type=str, default=None, help="Override GSM8K split (`train` or `test`).")
    ap.add_argument(
        "--gsm8k-source",
        type=str,
        default=Gsm8kSource.AUTO.value,
        choices=[s.value for s in Gsm8kSource],
    )
    ap.add_argument("--gsm8k-local-path", type=Path, default=None)
    ap.add_argument("--enforce-gsm8k-gate", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--writer-max-new-tokens", type=int, default=384)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--sandbox-timeout", type=float, default=exp083.DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument(
        "--false-pass-samples",
        type=int,
        default=0,
        help="Optional T>0 multi-sample count on `false_pass` stratum (e.g., 5; 0 disables).",
    )
    ap.add_argument("--sample-temperature", type=float, default=0.7)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    ap.add_argument("--report", type=Path, default=None)
    return ap.parse_args(list(argv) if argv is not None else None)


def _resolve_stage_defaults(args: argparse.Namespace) -> dict[str, Any]:
    stage = RunStage(args.stage)
    if args.domains is not None:
        domains = [DomainKind(d) for d in args.domains]
    elif stage is RunStage.GATE:
        domains = [DomainKind.MATH_TEMPLATED, DomainKind.CODE_MBPP]
    elif stage is RunStage.GSM8K_TRAIN_GATE:
        domains = [DomainKind.MATH_GSM8K]
    else:
        domains = [DomainKind.MATH_TEMPLATED, DomainKind.CODE_MBPP, DomainKind.MATH_GSM8K]

    mbpp_n = (
        args.mbpp_n
        if args.mbpp_n is not None
        else (DEFAULT_MBPP_FULL_N if stage is RunStage.FULL else DEFAULT_MBPP_GATE_N)
    )
    mbpp_config = (
        args.mbpp_config
        if args.mbpp_config is not None
        else ("full" if stage is RunStage.FULL else "sanitized")
    )
    mbpp_extra_splits = (
        list(args.mbpp_extra_splits)
        if args.mbpp_extra_splits is not None
        else (["validation", "train"] if stage is RunStage.FULL else [])
    )
    gsm8k_split = (
        args.gsm8k_split
        if args.gsm8k_split is not None
        else ("train" if stage is RunStage.GSM8K_TRAIN_GATE else "test")
    )
    gsm8k_n = (
        args.gsm8k_n
        if args.gsm8k_n is not None
        else (
            DEFAULT_GSM8K_TRAIN_GATE_N
            if stage is RunStage.GSM8K_TRAIN_GATE
            else (DEFAULT_GSM8K_FULL_N if stage is RunStage.FULL else DEFAULT_GSM8K_GATE_N)
        )
    )
    return {
        "stage": stage,
        "domains": domains,
        "mbpp_n": mbpp_n,
        "mbpp_config": mbpp_config,
        "mbpp_extra_splits": mbpp_extra_splits,
        "gsm8k_split": gsm8k_split,
        "gsm8k_n": gsm8k_n,
    }


def run_exp085(args: argparse.Namespace) -> dict[str, Any]:
    """Execute EXP-085 end-to-end across selected domains and readers."""
    t0 = time.perf_counter()
    cfg = _resolve_stage_defaults(args)
    stage: RunStage = cfg["stage"]
    domains: list[DomainKind] = cfg["domains"]
    backend_kind = BackendKind(args.backend)
    reader_ids = [args.model] if args.model is not None else list(args.readers)
    writer_model_id = args.writer_model

    if args.model == "fake" or backend_kind is BackendKind.FAKE:
        backend_kind = BackendKind.FAKE
        writer_model_id = "fake"

    # 1. Prepare all domain unselected draft pools BEFORE loading large readers (clean VRAM!).
    domain_items: dict[DomainKind, list[UnifiedItem]] = {}
    domain_meta: dict[DomainKind, dict[str, Any]] = {}
    domain_pools: dict[DomainKind, dict[str, Any]] = {}

    for dom in domains:
        if dom is DomainKind.MATH_TEMPLATED:
            items, meta = load_math_templated_items(
                n_problems=args.math_n,
                backend_kind=backend_kind,
            )
        elif dom is DomainKind.CODE_MBPP:
            items, meta = load_code_mbpp_items(
                n_tasks=cfg["mbpp_n"],
                seed=args.seed,
                mbpp_config=cfg["mbpp_config"],
                mbpp_split=args.mbpp_split,
                extra_mbpp_splits=cfg["mbpp_extra_splits"],
                code_visible_tests=args.code_visible_tests,
                writer_model_id=writer_model_id,
                backend_kind=backend_kind,
                task_source=exp083.TaskSource(args.mbpp_source),
                tasks_path=args.mbpp_tasks_path,
                cache_dir=args.cache_dir,
                writer_max_new_tokens=args.writer_max_new_tokens,
                sandbox_timeout_s=args.sandbox_timeout,
                batch_size=args.batch_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                enforce_eager=args.enforce_eager,
            )
        elif dom is DomainKind.MATH_GSM8K:
            items, meta = load_math_gsm8k_items(
                n_problems=cfg["gsm8k_n"],
                split=cfg["gsm8k_split"],
                seed=args.seed,
                gsm8k_source=Gsm8kSource(args.gsm8k_source),
                local_path=args.gsm8k_local_path,
                writer_model_id=writer_model_id,
                backend_kind=backend_kind,
                writer_max_new_tokens=args.writer_max_new_tokens,
                cache_dir=args.cache_dir,
                batch_size=args.batch_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                enforce_eager=args.enforce_eager,
            )
            if args.enforce_gsm8k_gate and not meta["parser_gate"]["parser_quality_gate_passed"]:
                raise RuntimeError(f"GSM8K pre-reader parser gate failed: {meta['parser_gate']}")
        else:
            raise ValueError(f"Unsupported domain: {dom!r}")

        domain_items[dom] = items
        domain_meta[dom] = meta
        domain_pools[dom] = summarize_domain_pool(items)

    # 2. Load each reader ONCE and evaluate across all requested domains (minimizes model reload overhead!).
    domains_out: dict[str, Any] = {
        dom.value: {
            "source_meta": domain_meta[dom],
            "pool_composition": domain_pools[dom],
            "readers": {},
        }
        for dom in domains
    }

    if stage is not RunStage.GSM8K_TRAIN_GATE:
        for reader_id in reader_ids:
            backend = create_backend(
                reader_id,
                backend_kind=backend_kind,
                role="reader",
                batch_size=args.batch_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                enforce_eager=args.enforce_eager,
            )
            try:
                for dom in domains:
                    r_res, _ = evaluate_reader_on_domain(
                        backend,
                        domain_items[dom],
                        writer_params_b=float(domain_meta[dom]["writer_params_b"]),
                        max_new_tokens=args.max_new_tokens,
                        sandbox_timeout_s=args.sandbox_timeout,
                        sandbox_workers=args.sandbox_workers,
                        cache_dir=args.cache_dir,
                        false_pass_samples=args.false_pass_samples,
                        sample_temperature=args.sample_temperature,
                    )
                    domains_out[dom.value]["readers"][reader_id] = r_res
            finally:
                backend.close()

        for dom in domains:
            domains_out[dom.value]["cross_reader_summary"] = attach_holm_and_win_rules(
                domains_out[dom.value]["readers"]
            )

    kill_triggers = evaluate_kill_triggers(domains_out)
    total_seconds = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "schema_type": "exp085_asymmetric_verification",
        "exp_id": "EXP-085",
        "policies": [p.value for p in ORDERED_POLICIES],
        "atomic_cells": [c.value for c in ORDERED_CELLS],
        "config": {
            "stage": stage.value,
            "domains": [d.value for d in domains],
            "readers": [] if stage is RunStage.GSM8K_TRAIN_GATE else reader_ids,
            "writer_model": writer_model_id,
            "backend": backend_kind.value,
            "math_n": args.math_n,
            "mbpp_n": cfg["mbpp_n"],
            "mbpp_config": cfg["mbpp_config"],
            "mbpp_split": args.mbpp_split,
            "mbpp_extra_splits": cfg["mbpp_extra_splits"],
            "code_visible_tests": args.code_visible_tests,
            "gsm8k_n": cfg["gsm8k_n"],
            "gsm8k_split": cfg["gsm8k_split"],
            "seed": args.seed,
            "writer_max_new_tokens": args.writer_max_new_tokens,
            "max_new_tokens": args.max_new_tokens,
            "false_pass_samples": args.false_pass_samples,
            "sample_temperature": args.sample_temperature,
        },
        "domains": domains_out,
        "kill_triggers": kill_triggers,
        "total_seconds": total_seconds,
        "total_gpu_hours": 0.0 if backend_kind is BackendKind.FAKE else total_seconds / 3600.0,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_markdown_report(payload), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_exp085(args)
    print(render_markdown_report(payload), flush=True)
    print(f"Saved EXP-085 metrics -> {args.output} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
