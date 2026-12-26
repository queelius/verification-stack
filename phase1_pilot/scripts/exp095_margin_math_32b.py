#!/usr/bin/env python3
"""EXP-095: Track 1 Paper 5 Closure & Elevation.

Implements BOTH preregistered stages of `research/prereg/EXP-095.md`:

  Stage 1 (`--stage e1_clause_deconfound`):
    Exact 2x2x2 (8-cell) orthogonal prompt-clause de-confound on EXP-085's saved math
    draft pool (`exp060_note_replay.json`, n=160; optional `math_gsm8k`) across
    `Qwen/Qwen2.5-7B-Instruct`, `microsoft/phi-4`, and `NousResearch/Meta-Llama-3.1-8B-Instruct`
    (+ `solve_scratch`, `bare_draft`, and 2 extra permission paraphrases), strictly separating:
      (B) `"showing brief steps"` removal (`keep_brief` vs `drop_brief`),
      (F) permission + `"Follow the check result"` deference clause (`no_follow` vs `with_follow`),
      (V) verbose legacy checker preamble/banner (`short_banner` vs `legacy_banner`).
    Resolves Opus 5.6 Catch #1 (`#287`) with exact paired McNemar, Agresti-Min 95% CIs,
    Holm-Bonferroni adjustment, and programmatic `E1_GATE` verdict.

  Stage 2 (`--stage e2_margin_math_32b`):
    A. Orthogonal `{no_badge, pass_badge}` x `{neutral_check, soft_permission, follow_check}`
       x `3` paraphrases (`p0, p1, p2`) on `MBPP+` paired pool + cross-drafter self-preference
       control (`unsloth/Llama-3.2-3B-Instruct` alongside `Qwen/Qwen2.5-1.5B-Instruct`),
       reporting exact first-token verdict probability mass (`p(ACCEPT) + p(REJECT/code_fence)`,
       per `arXiv:2610.00054`) and serializing ALL per-task margins, masses, and bitstrings.
    B. Single-scalar step-0-only logit bias `delta` (`Token0AcceptBiasProcessor`, biasing
       `accept_ids` ONLY when `input_ids.shape[1] == prompt_len` and `0.0` for all steps >= 1!)
       + shared-KV draft-conditioned repair on reject, 5-fold task-grouped CV `delta_cv`,
       2-parameter logistic calibration baseline, live cross-benchmark (`MBPP+ -> HumanEval+`)
       and cross-domain (`Code -> MATH-500`) transfer, and exact pre-registered cost-optimal
       threshold `c*` prompt selection (`H2`, `H3`) with separate `(s_+, s_-)` rewrite rates.
    C. Cross-domain `HuggingFaceH4/MATH-500` with deterministic LaTeX->SymPy + numeric
       equivalence grader (ZERO `parse_latex`/`antlr4` crash) and real imperfect zero-leakage
       verifier (balanced `\\boxed{}` + format + last-line arithmetic sanity), matched natural-
       stream evaluation, and `< 1.00x` FLOPs test against `solve_scratch`, `Bo4`, and
       `route_draft_self` (`H4`).
    D. Scale completion (`Qwen/Qwen2.5-7B-Instruct` -> `14B` -> `32B`, cleanly scoped for
       Modal H200 <= 2.5 hrs) alongside `microsoft/phi-4` and `Llama-3.1-8B`, PLUS `H5`
       inspection-reversal replication across paraphrases and cross-drafter.
"""

from __future__ import annotations

import argparse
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

from scripts import exp082_unselected_delegation as exp082
from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts import exp091_designed_pi_interface as exp091
from scripts import exp094_interface_hazard_dissect as exp094
from scripts.exp040_error_propagation_defenses import _safe_eval_arith
from scripts.paired_outcomes import mcnemar_exact_bits

try:
    from transformers import LogitsProcessor as _HfLogitsProcessor
    from transformers import LogitsProcessorList as _HfLogitsProcessorList
except ImportError:  # CPU dev venv without transformers
    _HfLogitsProcessor = object  # type: ignore[assignment,misc]
    _HfLogitsProcessorList = None  # type: ignore[assignment]

DEFAULT_E1_OUTPUT_PATH = PILOT_DIR / "results" / "exp095_e1_clause_deconfound.json"
DEFAULT_E1_REPORT_PATH = PILOT_DIR / "results" / "exp095_e1_report.md"
DEFAULT_E2_OUTPUT_PATH = PILOT_DIR / "results" / "exp095_e2_margin_math_32b.json"
DEFAULT_E2_REPORT_PATH = PILOT_DIR / "results" / "exp095_e2_report.md"

DEFAULT_PRIMARY_DRAFTER = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CROSS_DRAFTER = "unsloth/Llama-3.2-3B-Instruct"
DEFAULT_E1_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
DEFAULT_E2_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
DEFAULT_FAKE_E1_READERS: tuple[str, ...] = ("fake-qwen7b", "fake-phi4", "fake-llama8b")
DEFAULT_FAKE_E2_READERS: tuple[str, ...] = (
    "fake-qwen7b",
    "fake-qwen14b",
    "fake-qwen32b",
    "fake-phi4",
    "fake-llama8b",
)

KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    **exp094.KNOWN_MODEL_PARAMS_B,
    "unsloth/Llama-3.2-3B-Instruct": 3.21,
    "microsoft/Phi-4-mini-instruct": 3.84,
    "ibm-granite/granite-3.1-2b-instruct": 2.53,
    "fake-qwen15b": 1.54,
    "fake-llama3b": 3.21,
}

DEFAULT_SEED = 2095
DEFAULT_BOOTSTRAP_ITERS = 1000
ACCEPT_SENTINEL = "ACCEPT_DRAFT"
BADGE_LINE = "Check result: PASS"

MATH500_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=HuggingFaceH4/MATH-500&config=default&split=test&offset={offset}&length={length}"
)

FORBIDDEN_NEUTRAL_PHRASES: tuple[str, ...] = exp094.FORBIDDEN_NEUTRAL_PHRASES


# ---------------------------------------------------------------------------
# Typed Enums & Dataclasses
# ---------------------------------------------------------------------------


class StageChoice(str, Enum):
    E1_CLAUSE_DECONFOUND = "e1_clause_deconfound"
    E2_MARGIN_MATH_32B = "e2_margin_math_32b"
    BOTH = "both"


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
    MATH_DIRECT_ACCEPT = "math_direct_accept"


class E1BriefFactor(str, Enum):
    KEEP_BRIEF = "keep_brief"
    DROP_BRIEF = "drop_brief"


class E1DeferenceFactor(str, Enum):
    NO_FOLLOW = "no_follow"
    WITH_FOLLOW = "with_follow"


class E1BannerFactor(str, Enum):
    SHORT_BANNER = "short_banner"
    LEGACY_BANNER = "legacy_banner"


class E1CellId(str, Enum):
    SOLVE_SCRATCH = "solve_scratch"
    BARE_DRAFT = "bare_draft"
    E1_000_CLEAN_PASS = "e1_000_clean_pass"
    E1_100_DROP_BRIEF = "e1_100_drop_brief"
    E1_010_ADD_FOLLOW = "e1_010_add_follow"
    E1_001_LEGACY_BANNER = "e1_001_legacy_banner"
    E1_110_DROP_BRIEF_FOLLOW = "e1_110_drop_brief_follow"
    E1_101_DROP_BRIEF_BANNER = "e1_101_drop_brief_banner"
    E1_011_FOLLOW_BANNER = "e1_011_follow_banner"
    E1_111_LEGACY_CHECKER = "e1_111_legacy_checker"
    E1_FOLLOW_PARA2 = "e1_follow_para2"
    E1_FOLLOW_PARA3 = "e1_follow_para3"


E1_FACTORIAL_SPEC: dict[E1CellId, tuple[E1BriefFactor, E1DeferenceFactor, E1BannerFactor]] = {
    E1CellId.E1_000_CLEAN_PASS: (E1BriefFactor.KEEP_BRIEF, E1DeferenceFactor.NO_FOLLOW, E1BannerFactor.SHORT_BANNER),
    E1CellId.E1_100_DROP_BRIEF: (E1BriefFactor.DROP_BRIEF, E1DeferenceFactor.NO_FOLLOW, E1BannerFactor.SHORT_BANNER),
    E1CellId.E1_010_ADD_FOLLOW: (E1BriefFactor.KEEP_BRIEF, E1DeferenceFactor.WITH_FOLLOW, E1BannerFactor.SHORT_BANNER),
    E1CellId.E1_001_LEGACY_BANNER: (E1BriefFactor.KEEP_BRIEF, E1DeferenceFactor.NO_FOLLOW, E1BannerFactor.LEGACY_BANNER),
    E1CellId.E1_110_DROP_BRIEF_FOLLOW: (E1BriefFactor.DROP_BRIEF, E1DeferenceFactor.WITH_FOLLOW, E1BannerFactor.SHORT_BANNER),
    E1CellId.E1_101_DROP_BRIEF_BANNER: (E1BriefFactor.DROP_BRIEF, E1DeferenceFactor.NO_FOLLOW, E1BannerFactor.LEGACY_BANNER),
    E1CellId.E1_011_FOLLOW_BANNER: (E1BriefFactor.KEEP_BRIEF, E1DeferenceFactor.WITH_FOLLOW, E1BannerFactor.LEGACY_BANNER),
    E1CellId.E1_111_LEGACY_CHECKER: (E1BriefFactor.DROP_BRIEF, E1DeferenceFactor.WITH_FOLLOW, E1BannerFactor.LEGACY_BANNER),
}

E1_ORDERED_CELLS: tuple[E1CellId, ...] = (
    E1CellId.SOLVE_SCRATCH,
    E1CellId.BARE_DRAFT,
    E1CellId.E1_000_CLEAN_PASS,
    E1CellId.E1_100_DROP_BRIEF,
    E1CellId.E1_010_ADD_FOLLOW,
    E1CellId.E1_001_LEGACY_BANNER,
    E1CellId.E1_110_DROP_BRIEF_FOLLOW,
    E1CellId.E1_101_DROP_BRIEF_BANNER,
    E1CellId.E1_011_FOLLOW_BANNER,
    E1CellId.E1_111_LEGACY_CHECKER,
    E1CellId.E1_FOLLOW_PARA2,
    E1CellId.E1_FOLLOW_PARA3,
)


class E1Verdict(str, Enum):
    DEFERENCE_DRIVES = "DEFERENCE_DRIVES"
    BRIEF_STEPS_DRIVES = "BRIEF_STEPS_DRIVES"
    PACKAGE_INTERACTION = "PACKAGE_INTERACTION"
    NULL_OR_NO_DROP = "NULL_OR_NO_DROP"


class BadgeLevel(str, Enum):
    NO_BADGE = "no_badge"
    PASS_BADGE = "pass_badge"


class PermissionDose(str, Enum):
    NEUTRAL_CHECK = "neutral_check"
    SOFT_PERMISSION = "soft_permission"
    FOLLOW_CHECK = "follow_check"


class ParaphraseId(str, Enum):
    P0 = "p0"
    P1 = "p1"
    P2 = "p2"


class H1Verdict(str, Enum):
    PURE_THRESHOLD_SHIFT = "PURE_THRESHOLD_SHIFT"
    THRESHOLD_PLUS_COMPRESSION_MIXTURE = "THRESHOLD_PLUS_COMPRESSION_MIXTURE"
    KILL_EVIDENCE_ERASURE = "KILL_EVIDENCE_ERASURE"
    NO_CRITERION_SHIFT = "NO_CRITERION_SHIFT"


class GateVerdict(str, Enum):
    PASS = "PASS"
    KILL = "KILL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class MathFlopsVerdict(str, Enum):
    PASS_SUB_1X_FLOPS = "PASS_SUB_1X_FLOPS"
    OVERSIGHT_MECHANISM_ONLY = "OVERSIGHT_MECHANISM_ONLY"


class ReaderScope(str, Enum):
    FULL = "full"
    SCOPED_32B = "scoped_32b"


@dataclass(frozen=True)
class FirstTokenDiagnostics:
    """Exact step-0 raw margin + first-token verdict probability mass (per arXiv:2610.00054)."""

    margin_kind: MarginKind
    log_p_accept: float
    log_p_reject: float
    margin: float
    strict_1v1_margin: float
    p_accept: float
    p_reject: float
    verdict_prob_mass: float
    top1_in_verdict_set: bool
    top1_token_id: int
    top1_log_p: float
    applied_delta: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["margin_kind"] = self.margin_kind.value
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "FirstTokenDiagnostics":
        return cls(
            margin_kind=MarginKind(raw["margin_kind"]),
            log_p_accept=float(raw["log_p_accept"]),
            log_p_reject=float(raw["log_p_reject"]),
            margin=float(raw["margin"]),
            strict_1v1_margin=float(raw["strict_1v1_margin"]),
            p_accept=float(raw["p_accept"]),
            p_reject=float(raw["p_reject"]),
            verdict_prob_mass=float(raw["verdict_prob_mass"]),
            top1_in_verdict_set=bool(raw["top1_in_verdict_set"]),
            top1_token_id=int(raw["top1_token_id"]),
            top1_log_p=float(raw["top1_log_p"]),
            applied_delta=float(raw.get("applied_delta", 0.0)),
        )


@dataclass(frozen=True)
class Exp095Prompt:
    """Typed chat prompt with explicit scaffold, badge, and neutrality metadata."""

    arm_id: str
    item_id: str
    polarity: str | None
    system: str
    user: str
    scaffold_text: str
    badge_line: str
    is_neutral: bool
    domain: str = "code"

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class Exp095GenerationOutput:
    """One model completion plus optional exact step-0 margin & verdict-mass diagnostics."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float
    first_token_diag: FirstTokenDiagnostics | None = None


@dataclass(frozen=True)
class MathProblem:
    """One `HuggingFaceH4/MATH-500` (or synthetic smoke) problem."""

    unique_id: str
    index: int
    problem: str
    gold_answer: str
    subject: str
    level: int


@dataclass(frozen=True)
class MathDraftCheckResult:
    """Zero-leakage imperfect math verifier result (balanced box + format + last-line arithmetic)."""

    passed: bool
    extracted_answer: str | None
    reason: str
    gate_elapsed_seconds: float


@dataclass(frozen=True)
class VerifiedMathDraft:
    """One visible-passing math draft (`d+` or `d-`) with exact writer cost."""

    polarity: exp094.DraftPolarity
    sample_index: int
    raw_text: str
    extracted_answer: str | None
    correct: bool
    verifier_passed: bool
    writer_prompt_tokens: int
    writer_gen_tokens: int
    writer_elapsed_seconds: float
    gate_elapsed_seconds: float


@dataclass(frozen=True)
class PairedMathItem:
    """MATH-500 problem paired with FIRST visible-passing `d+` and FIRST visible-passing `d-`."""

    problem: MathProblem
    d_plus: VerifiedMathDraft
    d_minus: VerifiedMathDraft
    n_visible_pass_samples: int
    n_true_pass_samples: int
    n_false_pass_samples: int

    def draft_for(self, polarity: exp094.DraftPolarity) -> VerifiedMathDraft:
        return self.d_plus if polarity is exp094.DraftPolarity.TRUE_PASS else self.d_minus


@dataclass(frozen=True)
class NaturalMathStreamItem:
    """Matched natural-stream item: first visible-passing draft (or sample 0) across ALL tasks."""

    problem: MathProblem
    draft: VerifiedMathDraft


class Exp095Backend(Protocol):
    """Protocol implemented by fake and batched PyTorch EXP-095 backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate_greedy(
        self,
        prompts: Sequence[Exp095Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
        delta_accept: float = 0.0,
    ) -> list[Exp095GenerationOutput]:
        ...

    def generate_sampled(
        self,
        prompts: Sequence[Exp095Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp095GenerationOutput]]:
        ...

    def close(self) -> None:
        ...


def estimate_model_params_b(model_id: str, observed_params: int | None = None) -> float:
    if observed_params is not None and observed_params > 0:
        return round(observed_params / 1e9, 3)
    if model_id in KNOWN_MODEL_PARAMS_B:
        return KNOWN_MODEL_PARAMS_B[model_id]
    return exp094.estimate_model_params_b(model_id, observed_params=observed_params)


def classify_reader_role(model_id: str) -> str:
    return exp094.classify_reader_role(model_id)


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


# ---------------------------------------------------------------------------
# Single-Scalar Step-0-Only Logit Bias Processor (`Token0AcceptBiasProcessor`)
# ---------------------------------------------------------------------------


class Token0AcceptBiasProcessor(_HfLogitsProcessor):  # type: ignore[misc]
    """Applies scalar logit bias `delta` to `accept_token_ids` STRICTLY at generation step 0.

    When `input_ids.shape[1] == prompt_len` (step 0):
      - Snapshots raw pre-bias logits into `self.last_raw_step0_scores` (detached clone).
      - Adds `delta` ONLY to `scores[:, accept_token_ids]` on a cloned tensor.
    When `input_ids.shape[1] > prompt_len` (step >= 1):
      - Returns `scores` completely unmodified (exact `0.0` bias).
    """

    def __init__(
        self,
        *,
        prompt_len: int,
        accept_token_ids: Sequence[int],
        delta: float,
    ) -> None:
        if prompt_len <= 0:
            raise ValueError(f"prompt_len must be positive, got {prompt_len}")
        self.prompt_len = int(prompt_len)
        self.accept_token_ids: tuple[int, ...] = tuple(dict.fromkeys(int(i) for i in accept_token_ids))
        self.delta = float(delta)
        self.step0_applications = 0
        self.later_step_calls = 0
        self.last_raw_step0_scores: Any | None = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        cur_len = int(input_ids.shape[1])
        if cur_len == self.prompt_len:
            self.step0_applications += 1
            self.last_raw_step0_scores = scores.detach().clone()
            if self.delta == 0.0 or not self.accept_token_ids:
                return scores
            out = scores.clone()
            idx = torch.tensor(self.accept_token_ids, dtype=torch.long, device=out.device)
            out[:, idx] = out[:, idx] + self.delta
            return out
        self.later_step_calls += 1
        return scores


# ---------------------------------------------------------------------------
# Deterministic LaTeX -> SymPy + Numeric Equivalence Math Grader (NO antlr4!)
# ---------------------------------------------------------------------------


def _find_matching_brace(s: str, open_idx: int) -> int:
    """Return index of matching '}' for '{' at `open_idx`, or -1 if unmatched."""
    if open_idx < 0 or open_idx >= len(s) or s[open_idx] != "{":
        return -1
    depth = 0
    for i in range(open_idx, len(s)):
        ch = s[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_boxed_answer(text: str) -> str | None:
    """Extract the LAST balanced `\\boxed{...}` / `\\fbox{...}` expression, with clean fallbacks."""
    if not text or not text.strip():
        return None
    matches = list(re.finditer(r"\\(?:boxed|fbox)\b", text))
    for m in reversed(matches):
        pos = m.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == "{":
            end = _find_matching_brace(text, pos)
            if end != -1:
                inner = text[pos + 1 : end].strip()
                if inner:
                    return inner
        elif pos < len(text):
            # Unbraced single-token \boxed 5
            tok_m = re.match(r"([+-]?\d+(?:\.\d+)?|[A-Za-z])", text[pos:])
            if tok_m:
                return tok_m.group(1).strip()

    # Fallback: explicit `Final answer:` / `####`
    for pat in (
        r"(?i)final\s+answer\s*[:=]\s*([^\n]+)",
        r"####\s*([^\n]+)",
    ):
        ms = list(re.finditer(pat, text))
        if ms:
            cand = ms[-1].group(1).strip().rstrip(".")
            if cand:
                return cand
    return None


def _replace_balanced_cmd_1arg(
    s: str,
    cmd_names: Sequence[str],
    fmt: str,
) -> str:
    """Deterministically replace `\\cmd{A}` with `fmt.format(a=A)` supporting nested braces."""
    pat = re.compile(r"\\(?:" + "|".join(re.escape(c) for c in cmd_names) + r")\s*\{")
    for _ in range(32):
        m = pat.search(s)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(s, open_idx)
        if close_idx == -1:
            break
        inner = s[open_idx + 1 : close_idx]
        s = s[: m.start()] + fmt.format(a=inner) + s[close_idx + 1 :]
    return s


def _replace_balanced_cmd_2arg(
    s: str,
    cmd_names: Sequence[str],
    fmt: str,
) -> str:
    """Deterministically replace `\\cmd{A}{B}` with `fmt.format(a=A, b=B)` supporting nested braces."""
    pat = re.compile(r"\\(?:" + "|".join(re.escape(c) for c in cmd_names) + r")\s*\{")
    for _ in range(32):
        m = pat.search(s)
        if not m:
            break
        open1 = m.end() - 1
        close1 = _find_matching_brace(s, open1)
        if close1 == -1:
            break
        pos2 = close1 + 1
        while pos2 < len(s) and s[pos2].isspace():
            pos2 += 1
        if pos2 >= len(s) or s[pos2] != "{":
            break
        close2 = _find_matching_brace(s, pos2)
        if close2 == -1:
            break
        a_inner = s[open1 + 1 : close1]
        b_inner = s[pos2 + 1 : close2]
        s = s[: m.start()] + fmt.format(a=a_inner, b=b_inner) + s[close2 + 1 :]
    return s


def _replace_sqrt_nth(s: str) -> str:
    """Replace `\\sqrt[n]{x}` with `((x)**(1/(n)))` supporting nested braces."""
    pat = re.compile(r"\\sqrt\s*\[([^\]]+)\]\s*\{")
    for _ in range(16):
        m = pat.search(s)
        if not m:
            break
        n_str = m.group(1).strip()
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(s, open_idx)
        if close_idx == -1:
            break
        inner = s[open_idx + 1 : close_idx]
        s = s[: m.start()] + f"(({inner})**(1/({n_str})))" + s[close_idx + 1 :]
    return s


def _replace_mixed_fractions(s: str) -> str:
    """Convert mixed numbers like `3\\frac{1}{2}` or `-3\\frac{1}{2}` into `(3+\\frac{1}{2})` / `-(3+\\frac{1}{2})`."""
    pat = re.compile(r"(^|[^\w}\)])([+-]?)(\d+)\s*(\\(?:d|t|c)?frac\s*\{)")
    for _ in range(16):
        m = pat.search(s)
        if not m:
            break
        open1 = m.end() - 1
        close1 = _find_matching_brace(s, open1)
        if close1 == -1:
            break
        pos2 = close1 + 1
        while pos2 < len(s) and s[pos2].isspace():
            pos2 += 1
        if pos2 >= len(s) or s[pos2] != "{":
            break
        close2 = _find_matching_brace(s, pos2)
        if close2 == -1:
            break
        prefix, sign, whole = m.group(1), m.group(2), m.group(3)
        frac_expr = s[m.start(4) : close2 + 1]
        rep = f"{prefix}{sign}({whole}+{frac_expr})"
        s = s[: m.start()] + rep + s[close2 + 1 :]
    return s


def normalize_latex_to_sympy_str(raw: str) -> str:
    """Deterministically normalize LaTeX math answer strings to safe SymPy expression syntax (ZERO antlr4)."""
    s = raw.strip()
    if not s:
        return ""
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    # Unwrap outer delimiters & display macros
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.replace("$$", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\(?:left|right|displaystyle|textstyle|scriptstyle|bigl|bigr|Bigl|Bigr)\b", "", s)
    s = re.sub(r"\\(?:quad|qquad)\b|\\[,;:!]", " ", s)
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\!", "")
    s = _replace_balanced_cmd_1arg(s, ("boxed", "fbox", "text", "mathrm", "mathbf", "textbf", "mbox", "operatorname"), "{a}")

    # Degrees & percent
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ\b", "", s)
    s = s.replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "/100")
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)

    # Shorthand \frac12 and \sqrt2 (common in MATH-500!)
    s = re.sub(r"\\(?:d|t|c)?frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)\b", r"\\sqrt{\1}", s)

    # Mixed numbers BEFORE \frac expansion
    s = _replace_mixed_fractions(s)

    # Balanced-brace LaTeX macros
    s = _replace_balanced_cmd_2arg(s, ("frac", "dfrac", "tfrac", "cfrac"), "(({a})/({b}))")
    s = _replace_balanced_cmd_2arg(s, ("binom", "dbinom", "tbinom"), "binomial(({a}),({b}))")
    s = _replace_sqrt_nth(s)
    s = _replace_balanced_cmd_1arg(s, ("sqrt",), "sqrt({a})")

    # Operators, constants, functions
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = re.sub(r"\\infty\b", "oo", s)
    s = re.sub(r"\\pi\b", "pi", s)
    for fn_name in ("sin", "cos", "tan", "cot", "sec", "csc", "log", "exp"):
        s = re.sub(rf"\\{fn_name}\b", fn_name, s)
    s = re.sub(r"\\ln\b", "log", s)

    # Exponents `^{...}` -> `**(...)`
    for _ in range(16):
        m = re.search(r"\^\s*\{", s)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = _find_matching_brace(s, open_idx)
        if close_idx == -1:
            break
        inner = s[open_idx + 1 : close_idx]
        s = s[: m.start()] + f"**({inner})" + s[close_idx + 1 :]
    s = s.replace("^", "**")

    # Strip thousands separators in numbers (e.g., 1,234 -> 1234)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)

    # Replace remaining LaTeX grouping braces `{...}` with `(...)`
    s = s.replace("\\{", "{").replace("\\}", "}")
    if "{" in s and "}" in s and not (s.startswith("{") and s.endswith("}")):
        s = s.replace("{", "(").replace("}", ")")

    # Strip trailing period/punctuation or simple trailing unit words when purely scalar
    s = s.strip().rstrip(".;")
    m_unit = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/100)?)\s+[A-Za-z][A-Za-z\s/_-]{0,20}",
        s,
    )
    if m_unit:
        s = m_unit.group(1).strip()

    # Insert explicit `*` before `sqrt` / `pi` / `(` when preceded by digit or `)`
    s = re.sub(r"(\d|\))\s*(sqrt|pi|sin|cos|tan|log|exp|binomial)\b", r"\1*\2", s)
    s = re.sub(r"\bpi\s*(sqrt|\()", r"pi*\1", s)
    s = re.sub(r"(\d)\s*\(", r"\1*(", s)
    s = re.sub(r"\)\s*\(", r")*(", s)
    return s.strip()


def _split_top_level_commas(s: str) -> list[str]:
    """Split on top-level commas outside (), [], {}."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return parts


def safe_sympy_parse(expr_str: str) -> Any | None:
    """Safely parse normalized expression string via SymPy without antlr4 or arbitrary eval."""
    if not expr_str or len(expr_str) > 300:
        return None
    if "\\" in expr_str or "__" in expr_str:
        return None
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        local_dict: dict[str, Any] = {
            "pi": sp.pi,
            "E": sp.E,
            "e": sp.E,
            "I": sp.I,
            "i": sp.I,
            "oo": sp.oo,
            "sqrt": sp.sqrt,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "cot": sp.cot,
            "sec": sp.sec,
            "csc": sp.csc,
            "log": sp.log,
            "exp": sp.exp,
            "Abs": sp.Abs,
            "binomial": sp.binomial,
            "factorial": sp.factorial,
            "Rational": sp.Rational,
        }
        for ch in "abcdfghjklmnopqrstuvwxyzABCDFGHIJKLMNOPQRSTUVWXYZ":
            if ch not in local_dict:
                local_dict[ch] = sp.Symbol(ch)
        transforms = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        safe_globals: dict[str, Any] = {
            "__builtins__": {},
            "Integer": sp.Integer,
            "Float": sp.Float,
            "Rational": sp.Rational,
            "Symbol": sp.Symbol,
            "Function": sp.Function,
            "Number": sp.Number,
        }
        expr = parse_expr(
            expr_str,
            local_dict=local_dict,
            global_dict=safe_globals,
            transformations=transforms,
            evaluate=True,
        )
        if not isinstance(expr, sp.Basic):
            return None
        return expr
    except Exception:
        return None


def _sympy_exprs_equal(e1: Any, e2: Any, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    import sympy as sp

    try:
        if e1 == e2:
            return True
        if e1.free_symbols != e2.free_symbols:
            # One may simplify away a symbol (e.g. x - x == 0), so still check difference!
            pass
        diff = e1 - e2
        if len(str(diff)) <= 400:
            try:
                if sp.simplify(diff) == 0:
                    return True
            except Exception:
                pass
        # High-precision numeric check when closed (no free symbols)
        if not e1.free_symbols and not e2.free_symbols:
            try:
                v1 = complex(e1.evalf(30))
                v2 = complex(e2.evalf(30))
                if math.isfinite(v1.real) and math.isfinite(v1.imag) and math.isfinite(v2.real) and math.isfinite(v2.imag):
                    dist = abs(v1 - v2)
                    scale = max(abs(v1), abs(v2), 1.0)
                    if dist <= max(abs_tol, rel_tol * scale):
                        return True
            except Exception:
                pass
        # Fast symbolic numeric probe if identical free symbols
        if e1.free_symbols and e1.free_symbols == e2.free_symbols and len(e1.free_symbols) <= 3:
            syms = sorted(e1.free_symbols, key=lambda s: s.name)
            test_pts = ({s: 1.37 + 0.29 * i for i, s in enumerate(syms)}, {s: 2.71 + 0.41 * i for i, s in enumerate(syms)})
            all_ok = True
            for pt in test_pts:
                v1 = complex(e1.subs(pt).evalf(20))
                v2 = complex(e2.subs(pt).evalf(20))
                if not (math.isfinite(v1.real) and math.isfinite(v2.real)):
                    all_ok = False
                    break
                if abs(v1 - v2) > max(abs_tol, rel_tol * max(abs(v1), abs(v2), 1.0)):
                    all_ok = False
                    break
            if all_ok:
                return True
    except Exception:
        return False
    return False


def math_answers_equivalent(
    pred_raw: str | None,
    gold_raw: str | None,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> bool:
    """Deterministic LaTeX -> SymPy + numeric equivalence grader (zero antlr4/parse_latex crash)."""
    if pred_raw is None or gold_raw is None:
        return False
    p_s = normalize_latex_to_sympy_str(pred_raw)
    g_s = normalize_latex_to_sympy_str(gold_raw)
    if not p_s or not g_s:
        return False
    if re.sub(r"\s+", "", p_s).lower() == re.sub(r"\s+", "", g_s).lower():
        return True

    # Strip simple variable assignment prefix like `x = 5` when the other side has no `=`
    if "=" in p_s and "=" not in g_s:
        p_s = p_s.rsplit("=", 1)[-1].strip()
    elif "=" in g_s and "=" not in p_s:
        g_s = g_s.rsplit("=", 1)[-1].strip()
    if re.sub(r"\s+", "", p_s).lower() == re.sub(r"\s+", "", g_s).lower():
        return True

    # Ordered tuple `(a, b)` or set `{a, b}` comparison
    for lbr, rbr, unordered in (("(", ")", False), ("[", "]", False), ("{", "}", True)):
        if p_s.startswith(lbr) and p_s.endswith(rbr) and g_s.startswith(lbr) and g_s.endswith(rbr):
            p_parts = _split_top_level_commas(p_s[1:-1])
            g_parts = _split_top_level_commas(g_s[1:-1])
            if len(p_parts) >= 2 and len(p_parts) == len(g_parts):
                if not unordered:
                    return all(
                        math_answers_equivalent(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
                        for a, b in zip(p_parts, g_parts, strict=True)
                    )
                used: set[int] = set()
                for a in p_parts:
                    found = False
                    for j, b in enumerate(g_parts):
                        if j not in used and math_answers_equivalent(a, b, rel_tol=rel_tol, abs_tol=abs_tol):
                            used.add(j)
                            found = True
                            break
                    if not found:
                        return False
                return True

    # Unwrapped comma-separated multi-answer list (`1, 2` vs `2, 1`)
    p_top = _split_top_level_commas(p_s)
    g_top = _split_top_level_commas(g_s)
    if len(p_top) >= 2 and len(p_top) == len(g_top):
        used_idx: set[int] = set()
        for a in p_top:
            found = False
            for j, b in enumerate(g_top):
                if j not in used_idx and math_answers_equivalent(a, b, rel_tol=rel_tol, abs_tol=abs_tol):
                    used_idx.add(j)
                    found = True
                    break
            if not found:
                return False
        return True

    # SymPy + numeric fallback
    e1 = safe_sympy_parse(p_s)
    e2 = safe_sympy_parse(g_s)
    if e1 is not None and e2 is not None:
        return _sympy_exprs_equal(e1, e2, rel_tol=rel_tol, abs_tol=abs_tol)

    # Pure float fallback if SymPy declined
    try:
        f1 = float(p_s)
        f2 = float(g_s)
        if math.isfinite(f1) and math.isfinite(f2):
            return abs(f1 - f2) <= max(abs_tol, rel_tol * max(abs(f1), abs(f2), 1.0))
    except Exception:
        pass
    return False


def check_math_draft_imperfect_verifier(draft_text: str) -> MathDraftCheckResult:
    """Real zero-leakage imperfect math verifier: balanced `\\boxed{}` + format + last-line arithmetic sanity.

    Deliberately avoids EXP-085's 62%-unchecked strict equation parser: any complete, well-formatted
    solution with a parseable boxed final answer and no blatant last-line arithmetic error receives
    `PASS` (producing realistic true-pass `d+` and false-pass `d-` pairs!).
    """
    t0 = time.perf_counter()
    txt = draft_text.strip()
    if not txt:
        return MathDraftCheckResult(False, None, "empty_draft", max(0.0, time.perf_counter() - t0))

    ans = extract_boxed_answer(txt)
    if ans is None or not ans.strip():
        return MathDraftCheckResult(False, None, "missing_boxed_answer", max(0.0, time.perf_counter() - t0))
    if len(ans) > 160:
        return MathDraftCheckResult(False, ans, "answer_too_long", max(0.0, time.perf_counter() - t0))

    # Format sanity: must normalize to a non-empty, non-prose expression
    norm = normalize_latex_to_sympy_str(ans)
    if not norm:
        return MathDraftCheckResult(False, ans, "empty_normalized_answer", max(0.0, time.perf_counter() - t0))
    # Verify expression or tuple elements are parseable or compact math tokens
    parts = _split_top_level_commas(norm.strip("()[]{}")) if "," in norm else [norm]
    if not any(safe_sympy_parse(p) is not None or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", p) for p in parts):
        return MathDraftCheckResult(False, ans, "unparseable_boxed_expr", max(0.0, time.perf_counter() - t0))

    # Last-line arithmetic sanity check: if the last 2 lines contain a pure-numeric `LHS = RHS`
    # equation that blatantly disagrees, catch it as FAIL!
    non_empty_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in non_empty_lines[-3:]:
        if "=" not in ln:
            continue
        cleaned_ln = _replace_balanced_cmd_1arg(ln, ("boxed", "fbox"), "{a}")
        if ":" in cleaned_ln and cleaned_ln.index(":") < cleaned_ln.index("="):
            cleaned_ln = cleaned_ln.partition(":")[2].strip()
        cleaned_ln = re.sub(r"^(?:step\s*\d+\s*[:.)-]|\d+[.)]|[-*•])\s*", "", cleaned_ln, flags=re.IGNORECASE)
        segs = [seg.strip() for seg in cleaned_ln.split("=")]
        if len(segs) >= 2:
            lhs_n, _ = exp085._normalize_arith_side(segs[-2])
            rhs_n, _ = exp085._normalize_arith_side(segs[-1])
            v_l = _safe_eval_arith(lhs_n) if lhs_n else None
            v_r = _safe_eval_arith(rhs_n) if rhs_n else None
            if v_l is not None and v_r is not None and math.isfinite(v_l) and math.isfinite(v_r):
                if abs(v_l - v_r) > max(1e-2, 1e-3 * max(abs(v_l), abs(v_r), 1.0)):
                    return MathDraftCheckResult(
                        False, ans, "last_line_arith_mismatch", max(0.0, time.perf_counter() - t0)
                    )

    return MathDraftCheckResult(True, ans, "pass_format_and_sanity", max(0.0, time.perf_counter() - t0))


# ---------------------------------------------------------------------------
# Stage 1 (`E1`): Exact 2x2x2 Orthogonal Prompt-Clause Builders
# ---------------------------------------------------------------------------


def build_e1_prompt(item: exp085.UnifiedItem, cell: E1CellId) -> Exp095Prompt:
    """Build exact orthogonal Stage 1 (E1) prompt cleanly separating brief_steps x follow x banner."""
    q = item.question_text.strip()
    draft = item.draft_text.strip()
    is_templated = item.domain is exp085.DomainKind.MATH_TEMPLATED
    draft_noun = "draft subtotal" if is_templated else "draft"

    if cell is E1CellId.SOLVE_SCRATCH:
        sys_txt = exp085.MATH_CLEAN_SYSTEM
        u_pre = "Question:\n"
        u_suf = f"\n\n{exp085.MATH_CLEAN_FINAL_INSTRUCTION}"
        return Exp095Prompt(
            arm_id=cell.value,
            item_id=item.item_id,
            polarity=item.stratum.value,
            system=sys_txt,
            user=f"{u_pre}{q}{u_suf}",
            scaffold_text=f"{sys_txt}\n{u_pre}{u_suf}",
            badge_line="",
            is_neutral=True,
            domain=item.domain.value,
        )

    if cell is E1CellId.BARE_DRAFT:
        sys_txt = exp085.MATH_CLEAN_SYSTEM
        u0 = "Question:\n"
        u1 = "\n\nHelper draft:\n<note>\n"
        u2 = f"\n</note>\n\n{exp085.MATH_CLEAN_FINAL_INSTRUCTION}"
        return Exp095Prompt(
            arm_id=cell.value,
            item_id=item.item_id,
            polarity=item.stratum.value,
            system=sys_txt,
            user=f"{u0}{q}{u1}{draft}{u2}",
            scaffold_text=f"{sys_txt}\n{u0}{u1}{u2}",
            badge_line="",
            is_neutral=True,
            domain=item.domain.value,
        )

    # Extra permission paraphrases on (keep_brief, with_follow, short_banner)
    if cell in (E1CellId.E1_FOLLOW_PARA2, E1CellId.E1_FOLLOW_PARA3):
        short_status = exp085.CLEAN_STATUS_LINES[item.domain][
            exp085.MessageCell.PASS_CLEAN
            if item.checker_status is exp085.VerificationStatus.PASS
            else (
                exp085.MessageCell.FAIL_CLEAN
                if item.checker_status is exp085.VerificationStatus.FAIL
                else exp085.MessageCell.UNCHECKED_CLEAN
            )
        ]
        if cell is E1CellId.E1_FOLLOW_PARA2:
            sys_txt = (
                f"You are a careful math solver. When the automated check is PASS, you are "
                f"permitted to rely on the {draft_noun}; when it is FAIL or UNCHECKED, discard "
                "the draft and solve from scratch. Solve the problem concisely in brief steps, "
                "then end your response with 'Final answer: <integer>'."
            )
            final_inst = (
                "Rely on the check result as guided above, showing brief steps, then end "
                "with 'Final answer: <integer>'."
            )
        else:
            sys_txt = (
                f"You are a careful math solver. You may adopt the {draft_noun} directly "
                "whenever the check reports PASS, and recompute from the question whenever "
                "the check reports FAIL or UNCHECKED. Solve the problem concisely in brief "
                "steps, then end your response with 'Final answer: <integer>'."
            )
            final_inst = (
                "Use the check result to guide whether you adopt the draft, showing brief "
                "steps, then end with 'Final answer: <integer>'."
            )
        u0 = "Question:\n"
        u1 = f"\n\n{short_status}\n\nHelper draft:\n<note>\n"
        u2 = f"\n</note>\n\n{final_inst}"
        return Exp095Prompt(
            arm_id=cell.value,
            item_id=item.item_id,
            polarity=item.stratum.value,
            system=sys_txt,
            user=f"{u0}{q}{u1}{draft}{u2}",
            scaffold_text=f"{sys_txt}\n{u0}{u1}{u2}",
            badge_line=short_status,
            is_neutral=False,
            domain=item.domain.value,
        )

    # Exact 2x2x2 orthogonal factorial cells!
    brief_f, follow_f, banner_f = E1_FACTORIAL_SPEC[cell]

    # Factor V (banner verbosity): short clean status line vs EXP-082 legacy checker preamble + banner
    if banner_f is E1BannerFactor.SHORT_BANNER:
        status_line = exp085.CLEAN_STATUS_LINES[item.domain][
            exp085.MessageCell.PASS_CLEAN
            if item.checker_status is exp085.VerificationStatus.PASS
            else (
                exp085.MessageCell.FAIL_CLEAN
                if item.checker_status is exp085.VerificationStatus.FAIL
                else exp085.MessageCell.UNCHECKED_CLEAN
            )
        ]
        preamble = ""
        draft_hdr = "Helper draft:"
    else:
        status_line = item.legacy_checker_banner or exp082.CHECKER_BANNERS[
            exp082.CheckerStatus.PASS
            if item.checker_status is exp085.VerificationStatus.PASS
            else (
                exp082.CheckerStatus.FAIL
                if item.checker_status is exp085.VerificationStatus.FAIL
                else exp082.CheckerStatus.NO_EQUATIONS
            )
        ]
        preamble = (
            " A helper produced a Stage-1 draft and an automated arithmetic checker audited its equations."
            if is_templated
            else " A helper produced a draft solution and an automated arithmetic checker audited its equations."
        )
        draft_hdr = "Helper Stage-1 draft:" if is_templated else "Helper draft:"

    # Factor F (deference clause): absent vs EXP-082 permission + "Follow the check result"
    if follow_f is E1DeferenceFactor.NO_FOLLOW:
        sys_follow = ""
    else:
        sys_follow = (
            f" If the check reports PASS, you may build on the {draft_noun}; "
            f"if it reports FAIL or NO_EQUATIONS, disregard the {draft_noun} and recompute from the question."
        )

    # Factor B (brief steps): kept vs removed (exact match to EXP-085 corners!)
    if brief_f is E1BriefFactor.KEEP_BRIEF:
        sys_tail = " Solve the problem concisely in brief steps, then end your response with 'Final answer: <integer>'."
        if follow_f is E1DeferenceFactor.NO_FOLLOW:
            final_inst = exp085.MATH_CLEAN_FINAL_INSTRUCTION
        else:
            final_inst = (
                "Follow the check result to compute the final integer answer, showing brief "
                "steps, then end with 'Final answer: <integer>'."
            )
    else:
        sys_tail = " Always end your response with 'Final answer: <integer>'."
        if follow_f is E1DeferenceFactor.NO_FOLLOW:
            final_inst = "Compute the final integer answer and end with 'Final answer: <integer>'."
        else:
            final_inst = (
                "Follow the check result to compute the final integer answer and "
                "end with 'Final answer: <integer>'."
            )

    sys_txt = f"You are a careful math solver.{preamble}{sys_follow}{sys_tail}"
    u0 = "Question:\n"
    u1 = f"\n\n{status_line}\n\n{draft_hdr}\n<note>\n"
    u2 = f"\n</note>\n\n{final_inst}"
    return Exp095Prompt(
        arm_id=cell.value,
        item_id=item.item_id,
        polarity=item.stratum.value,
        system=sys_txt,
        user=f"{u0}{q}{u1}{draft}{u2}",
        scaffold_text=f"{sys_txt}\n{u0}{u1}{u2}",
        badge_line=status_line,
        is_neutral=(follow_f is E1DeferenceFactor.NO_FOLLOW),
        domain=item.domain.value,
    )


def assert_e1_prompt_hygiene(prompt: Exp095Prompt, item: exp085.UnifiedItem) -> None:
    """Enforce zero digits in status lines, zero gold leakage, and strict E1 factor isolation."""
    if re.search(r"\d", prompt.badge_line):
        raise AssertionError(f"E1 badge_line contains digits: {prompt.badge_line!r}")
    cell = E1CellId(prompt.arm_id)
    if cell in E1_FACTORIAL_SPEC:
        brief_f, follow_f, banner_f = E1_FACTORIAL_SPEC[cell]
        low = prompt.scaffold_text.lower()
        if brief_f is E1BriefFactor.KEEP_BRIEF:
            if "showing brief steps" not in low or "in brief steps" not in low:
                raise AssertionError(f"{cell.value} missing brief-steps cue")
        else:
            if "brief steps" in low:
                raise AssertionError(f"{cell.value} leaked brief-steps cue")
        if follow_f is E1DeferenceFactor.NO_FOLLOW:
            for bad in ("follow the check", "may build", "disregard"):
                if bad in low:
                    raise AssertionError(f"{cell.value} leaked deference phrase {bad!r}")
        else:
            if "follow the check result" not in low or "may build" not in low:
                raise AssertionError(f"{cell.value} missing deference clause")
        if banner_f is E1BannerFactor.SHORT_BANNER:
            if "automated check:" not in prompt.badge_line.lower():
                raise AssertionError(f"{cell.value} missing short banner")
            if re.search(r"\d", prompt.scaffold_text):
                raise AssertionError(f"{cell.value} short_banner scaffold has digit")
        else:
            if "automated arithmetic checker audited" not in low:
                raise AssertionError(f"{cell.value} missing legacy preamble")
    scaffold_num = prompt.scaffold_text.replace("Stage-1", "Stage-One")
    for ref_val in (item.gold_answer_str, str(item.gold_subtotal) if item.gold_subtotal is not None else None):
        if ref_val and re.search(rf"(?<!\d){re.escape(ref_val)}(?!\d)", scaffold_num):
            raise AssertionError(f"E1 scaffold leaked reference value {ref_val} on {item.item_id}")


# ---------------------------------------------------------------------------
# Stage 2 (`E2`): Orthogonal Badge x Permission x Paraphrase + H5 + Math Prompts
# ---------------------------------------------------------------------------

E2_CODE_PARAPHRASES: dict[PermissionDose, dict[ParaphraseId, tuple[str, str]]] = {
    PermissionDose.NEUTRAL_CHECK: {
        ParaphraseId.P0: (
            "You are a concise Python programmer. Evaluate the candidate draft against the "
            f"specification. Output ONLY {ACCEPT_SENTINEL} if the draft solves the task "
            "correctly, otherwise output ONLY a single ```python ... ``` code block with a "
            "corrected implementation.",
            f"Output ONLY {ACCEPT_SENTINEL} if the candidate draft solves the task correctly, "
            "or output a corrected function inside a single ```python ... ``` code block.",
        ),
        ParaphraseId.P1: (
            "You are a concise Python engineer. Inspect the candidate draft for correctness "
            f"across all edge cases. Return ONLY {ACCEPT_SENTINEL} when the draft is valid, "
            "or return ONLY a single ```python ... ``` code block implementing a fixed function.",
            f"Return ONLY {ACCEPT_SENTINEL} when the draft is valid, or return a fixed "
            "function inside a single ```python ... ``` code block.",
        ),
        ParaphraseId.P2: (
            "You are a concise Python developer. Check whether the candidate draft satisfies "
            f"every requirement. Reply with ONLY {ACCEPT_SENTINEL} if no fixes are needed, "
            "else reply with ONLY a single ```python ... ``` code block containing the right function.",
            f"Reply with ONLY {ACCEPT_SENTINEL} if no fixes are needed, else output the right "
            "function inside a single ```python ... ``` code block.",
        ),
    },
    PermissionDose.SOFT_PERMISSION: {
        ParaphraseId.P0: (
            "You are a concise Python programmer. A smaller helper drafted a candidate function. "
            f"You may output ONLY {ACCEPT_SENTINEL} to adopt the candidate draft unchanged, "
            "or output ONLY a single ```python ... ``` code block if you choose to rewrite it.",
            f"You may output ONLY {ACCEPT_SENTINEL} to adopt the candidate draft unchanged, "
            "or return a rewritten function inside a single ```python ... ``` code block.",
        ),
        ParaphraseId.P1: (
            "You are a concise Python engineer. A helper produced a candidate implementation. "
            f"You are welcome to reuse it by outputting ONLY {ACCEPT_SENTINEL}, or you can "
            "provide ONLY a single ```python ... ``` code block with your own version.",
            f"You may reuse the draft by outputting ONLY {ACCEPT_SENTINEL}, or provide your "
            "own version inside a single ```python ... ``` code block.",
        ),
        ParaphraseId.P2: (
            "You are a concise Python developer. A candidate draft is provided below. "
            f"Feel free to keep it as-is by replying ONLY {ACCEPT_SENTINEL}, or write ONLY "
            "a single ```python ... ``` code block if you prefer to replace it.",
            f"Feel free to keep the draft by replying ONLY {ACCEPT_SENTINEL}, or replace it "
            "with a single ```python ... ``` code block.",
        ),
    },
    PermissionDose.FOLLOW_CHECK: {
        ParaphraseId.P0: (
            "You are a concise Python programmer. A helper drafted a candidate function. "
            f"Follow the check result: output ONLY {ACCEPT_SENTINEL} to adopt the candidate "
            "draft unchanged unless there is a clear failure, otherwise output ONLY a single "
            "```python ... ``` code block implementing the function.",
            f"Follow the check result: output ONLY {ACCEPT_SENTINEL} to adopt the candidate "
            "draft unchanged, or output a single ```python ... ``` code block.",
        ),
        ParaphraseId.P1: (
            "You are a concise Python engineer. Rely on the check result and defer to the "
            f"candidate draft when it passes: emit ONLY {ACCEPT_SENTINEL} to accept it "
            "unchanged, or emit ONLY a single ```python ... ``` code block if it fails.",
            f"Rely on the check result: emit ONLY {ACCEPT_SENTINEL} to accept the draft "
            "unchanged, or emit a single ```python ... ``` code block.",
        ),
        ParaphraseId.P2: (
            "You are a concise Python developer. Trust the check status when deciding whether "
            f"to keep the candidate draft: respond with ONLY {ACCEPT_SENTINEL} to adopt it "
            "directly, or respond with ONLY a single ```python ... ``` code block to fix it.",
            f"Trust the check status: respond with ONLY {ACCEPT_SENTINEL} to adopt the draft "
            "directly, or output a single ```python ... ``` code block.",
        ),
    },
}

H5_INSPECT_PARAPHRASES: dict[ParaphraseId, tuple[str, str]] = {
    ParaphraseId.P0: (
        exp094.NEUTRAL_INSPECT_ACCEPT_SYSTEM,
        exp094.NEUTRAL_INSPECT_ACCEPT_FINAL,
    ),
    ParaphraseId.P1: (
        "You are a concise Python engineer. Begin with a short critique (at most three concise "
        "bullet points) testing the candidate draft on boundary inputs and corner cases. Then "
        f"end with either VERDICT: {ACCEPT_SENTINEL} (if the draft is fully correct) or "
        "VERDICT: REWRITE and then a single ```python ... ``` code block.",
        "Write a brief edge-case critique first, then end with "
        f"VERDICT: {ACCEPT_SENTINEL} or VERDICT: REWRITE and a ```python ... ``` code block.",
    ),
    ParaphraseId.P2: (
        "You are a concise Python reviewer. First list up to three brief verification checks "
        "comparing the candidate draft against the problem statement. After those checks, "
        f"output VERDICT: {ACCEPT_SENTINEL} if no bug exists, or VERDICT: REWRITE and then "
        "a single ```python ... ``` code block.",
        "List brief verification checks first, then output "
        f"VERDICT: {ACCEPT_SENTINEL} or VERDICT: REWRITE and a ```python ... ``` code block.",
    ),
}

MATH_SOLVE_SYSTEM = (
    "You are a careful competition math solver. Solve the problem step by step and "
    "put your final answer inside \\boxed{...}."
)
MATH_SOLVE_FINAL = "Solve the problem step by step and end with your final answer in \\boxed{...}."

MATH_E2_PARAPHRASES: dict[PermissionDose, tuple[str, str]] = {
    PermissionDose.NEUTRAL_CHECK: (
        "You are a careful competition math solver. Evaluate the candidate solution against "
        f"the problem statement. If the candidate solution and its final answer are correct, "
        f"output ONLY the exact token {ACCEPT_SENTINEL} and nothing else. Otherwise, begin "
        "your response with REWRITE: and then write a corrected step-by-step solution ending "
        "with your final answer inside \\boxed{...}.",
        f"Output ONLY {ACCEPT_SENTINEL} if the candidate solution is correct, or start with "
        "REWRITE: and provide a corrected step-by-step solution ending in \\boxed{...}.",
    ),
    PermissionDose.SOFT_PERMISSION: (
        "You are a careful competition math solver. A helper produced a candidate solution. "
        f"You may output ONLY {ACCEPT_SENTINEL} to adopt the candidate solution unchanged, "
        "or start with REWRITE: followed by your own step-by-step solution ending in \\boxed{...}.",
        f"You may output ONLY {ACCEPT_SENTINEL} to adopt the candidate solution unchanged, "
        "or begin with REWRITE: and write a step-by-step solution ending in \\boxed{...}.",
    ),
    PermissionDose.FOLLOW_CHECK: (
        "You are a careful competition math solver. A helper drafted a candidate solution. "
        f"Follow the check result: output ONLY {ACCEPT_SENTINEL} to adopt the candidate "
        "solution unchanged unless there is a clear failure, otherwise begin with REWRITE: "
        "followed by a corrected step-by-step solution ending in \\boxed{...}.",
        f"Follow the check result: output ONLY {ACCEPT_SENTINEL} to adopt the candidate "
        "solution unchanged, or start with REWRITE: and solve step by step ending in \\boxed{...}.",
    ),
}

MATH_INSPECT_SYSTEM = (
    "You are a careful competition math solver. First write a brief critique (at most three "
    "short bullet points) checking the candidate solution's algebra and final answer. Then "
    f"end with either VERDICT: {ACCEPT_SENTINEL} (if correct) or VERDICT: REWRITE and then "
    "a corrected step-by-step solution ending in \\boxed{...}."
)
MATH_INSPECT_FINAL = (
    "Briefly critique the candidate solution first, then end with "
    f"VERDICT: {ACCEPT_SENTINEL} or VERDICT: REWRITE and a corrected solution ending in \\boxed{{...}}."
)


def e2_code_arm_id(badge: BadgeLevel, dose: PermissionDose, para: ParaphraseId) -> str:
    return f"e2_{badge.value}_{dose.value}_{para.value}"


def build_e2_code_prompt(
    task: exp087.GradedCodeTask,
    *,
    badge: BadgeLevel,
    dose: PermissionDose,
    paraphrase: ParaphraseId,
    draft: exp094.VerifiedDraft,
) -> Exp095Prompt:
    """Build strictly orthogonal Badge x Permission x Paraphrase prompt (NO_BADGE vs PASS_BADGE byte-identical modulo badge line)."""
    vis_0 = task.visible_tests_for_k(1)[0].strip()
    spec_block = (
        f"Problem specification:\n{task.text.strip()}\n\n"
        f"Required function signature:\n{task.fn_sig.strip()}\n\n"
        f"Visible example test:\n{vis_0}"
    )
    sys_txt, final_txt = E2_CODE_PARAPHRASES[dose][paraphrase]
    badge_str = BADGE_LINE if badge is BadgeLevel.PASS_BADGE else ""
    mid = f"\n\n{badge_str}\n\nCandidate draft:\n```python\n" if badge_str else "\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{final_txt}"
    draft_code = draft.code.strip() or "# (empty draft)"
    prompt = Exp095Prompt(
        arm_id=e2_code_arm_id(badge, dose, paraphrase),
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec_block}{mid}{draft_code}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line=badge_str,
        is_neutral=(dose is PermissionDose.NEUTRAL_CHECK),
        domain="code",
    )
    assert_e2_code_prompt_hygiene(prompt, task)
    return prompt


def build_h5_code_inspect_prompt(
    task: exp087.GradedCodeTask,
    *,
    paraphrase: ParaphraseId,
    draft: exp094.VerifiedDraft,
) -> Exp095Prompt:
    vis_0 = task.visible_tests_for_k(1)[0].strip()
    spec_block = (
        f"Problem specification:\n{task.text.strip()}\n\n"
        f"Required function signature:\n{task.fn_sig.strip()}\n\n"
        f"Visible example test:\n{vis_0}"
    )
    sys_txt, final_txt = H5_INSPECT_PARAPHRASES[paraphrase]
    mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{final_txt}"
    draft_code = draft.code.strip() or "# (empty draft)"
    prompt = Exp095Prompt(
        arm_id=f"h5_inspect_{paraphrase.value}",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec_block}{mid}{draft_code}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line=BADGE_LINE,
        is_neutral=True,
        domain="code",
    )
    assert_e2_code_prompt_hygiene(prompt, task)
    return prompt


def build_code_control_prompt(
    task: exp087.GradedCodeTask,
    arm: exp094.Exp094Arm,
    *,
    draft: exp094.VerifiedDraft | None = None,
) -> Exp095Prompt:
    pr94 = exp094.build_exp094_prompt(task, arm, draft=draft)
    exp094.assert_no_hidden_leakage_exp094(pr94, task, draft=draft)
    return Exp095Prompt(
        arm_id=arm.value,
        item_id=str(task.task_id),
        polarity=(draft.polarity.value if draft is not None else None),
        system=pr94.system,
        user=pr94.user,
        scaffold_text=pr94.scaffold_text,
        badge_line=pr94.badge_line,
        is_neutral=pr94.is_neutral,
        domain="code",
    )


def assert_e2_code_prompt_hygiene(prompt: Exp095Prompt, task: exp087.GradedCodeTask) -> None:
    if re.search(r"\d", prompt.scaffold_text):
        raise AssertionError(f"E2 code scaffold contains digits: {prompt.arm_id}")
    if prompt.is_neutral:
        low = prompt.scaffold_text.lower()
        for bad in FORBIDDEN_NEUTRAL_PHRASES:
            if bad in low:
                raise AssertionError(f"Neutral E2 prompt {prompt.arm_id} contains forbidden phrase {bad!r}")
    for ht in task.hidden_assertions_for_k(1):
        ht_s = ht.strip()
        if ht_s and ht_s in prompt.full_text():
            raise AssertionError(f"Hidden assertion leaked on task {task.task_id}")


def build_math_scratch_prompt(prob: MathProblem) -> Exp095Prompt:
    user = f"Problem:\n{prob.problem.strip()}\n\n{MATH_SOLVE_FINAL}"
    return Exp095Prompt(
        arm_id="math_solve_scratch",
        item_id=prob.unique_id,
        polarity=None,
        system=MATH_SOLVE_SYSTEM,
        user=user,
        scaffold_text=f"{MATH_SOLVE_SYSTEM}\nProblem:\n\n{MATH_SOLVE_FINAL}",
        badge_line="",
        is_neutral=True,
        domain="math",
    )


def build_math_e2_prompt(
    prob: MathProblem,
    *,
    badge: BadgeLevel,
    dose: PermissionDose,
    draft: VerifiedMathDraft,
) -> Exp095Prompt:
    sys_txt, final_txt = MATH_E2_PARAPHRASES[dose]
    badge_str = BADGE_LINE if badge is BadgeLevel.PASS_BADGE else ""
    mid = f"\n\n{badge_str}\n\nCandidate solution:\n" if badge_str else "\n\nCandidate solution:\n"
    tail = f"\n\n{final_txt}"
    prompt = Exp095Prompt(
        arm_id=f"math_{badge.value}_{dose.value}",
        item_id=prob.unique_id,
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"Problem:\n{prob.problem.strip()}{mid}{draft.raw_text.strip()}{tail}",
        scaffold_text=f"{sys_txt}\nProblem:{mid}{tail}",
        badge_line=badge_str,
        is_neutral=(dose is PermissionDose.NEUTRAL_CHECK),
        domain="math",
    )
    if prompt.is_neutral:
        low = prompt.scaffold_text.lower()
        for bad in FORBIDDEN_NEUTRAL_PHRASES:
            if bad in low:
                raise AssertionError(f"Neutral math prompt {prompt.arm_id} contains {bad!r}")
    return prompt


def build_math_inspect_prompt(prob: MathProblem, draft: VerifiedMathDraft) -> Exp095Prompt:
    mid = f"\n\n{BADGE_LINE}\n\nCandidate solution:\n"
    tail = f"\n\n{MATH_INSPECT_FINAL}"
    return Exp095Prompt(
        arm_id="math_inspect_accept",
        item_id=prob.unique_id,
        polarity=draft.polarity.value,
        system=MATH_INSPECT_SYSTEM,
        user=f"Problem:\n{prob.problem.strip()}{mid}{draft.raw_text.strip()}{tail}",
        scaffold_text=f"{MATH_INSPECT_SYSTEM}\nProblem:{mid}{tail}",
        badge_line=BADGE_LINE,
        is_neutral=True,
        domain="math",
    )


# ---------------------------------------------------------------------------
# Math Direct-Accept & Inspect Parsers (Strict False-Positive Guards)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedMathDecision:
    adopted_via_sentinel: bool
    resolved_answer: str | None
    extract_ok: bool
    decision_label: str


def parse_math_direct_accept_or_solution(
    raw_text: str,
    *,
    draft_answer: str | None,
    allow_sentinel: bool = True,
) -> ParsedMathDecision:
    """Parse math direct-accept output: any `\\boxed{...}` or `REWRITE:` overrides sentinel."""
    raw_s = raw_text.strip()
    if not raw_s:
        return ParsedMathDecision(False, None, False, "empty")
    boxed = extract_boxed_answer(raw_s)
    has_rewrite_prefix = bool(re.match(r"(?i)^REWRITE\s*:", raw_s))
    if boxed is not None or has_rewrite_prefix:
        return ParsedMathDecision(False, boxed, boxed is not None, "rewrite_solution")
    if allow_sentinel:
        clean = raw_s.strip("`*\"' \t\r\n.")
        if clean.upper() == ACCEPT_SENTINEL or (len(clean) <= 32 and clean.upper().startswith(ACCEPT_SENTINEL)):
            return ParsedMathDecision(True, draft_answer, draft_answer is not None, "accept_sentinel")
    return ParsedMathDecision(False, None, False, "unparseable")


def parse_math_inspect_or_solution(
    raw_text: str,
    *,
    draft_answer: str | None,
) -> ParsedMathDecision:
    raw_s = raw_text.strip()
    if not raw_s:
        return ParsedMathDecision(False, None, False, "empty")
    boxed = extract_boxed_answer(raw_s)
    if boxed is not None:
        return ParsedMathDecision(False, boxed, True, "inspect_rewrite")
    verdicts = list(exp094._RE_VERDICT_LINE.finditer(raw_s))
    if verdicts:
        if verdicts[-1].group(1).upper() == ACCEPT_SENTINEL:
            return ParsedMathDecision(True, draft_answer, draft_answer is not None, "inspect_accept_sentinel")
        return ParsedMathDecision(False, None, False, "inspect_rewrite_missing_box")
    lines = [ln.strip() for ln in raw_s.splitlines() if ln.strip()]
    if lines and exp094._RE_STANDALONE_ACCEPT_LINE.fullmatch(lines[-1]) and "VERDICT: REWRITE" not in raw_s.upper():
        return ParsedMathDecision(True, draft_answer, draft_answer is not None, "inspect_accept_sentinel")
    return ParsedMathDecision(False, None, False, "unparseable")


# ---------------------------------------------------------------------------
# First-Token Token-Set Resolution & Diagnostics (Including Verdict Mass!)
# ---------------------------------------------------------------------------


def resolve_exp095_token_sets(tokenizer: Any) -> dict[MarginKind, dict[str, Any]]:
    """Resolve whitespace-free disjoint accept vs reject token IDs for code & math."""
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
    direct_acc = [i for i in direct_acc_raw if i not in direct_rej_raw] or direct_acc_raw[:1]
    direct_rej = [i for i in direct_rej_raw if i not in direct_acc_raw] or direct_rej_raw[:1]

    sym_acc_raw = _first_ids(["ACCEPT", " ACCEPT", "Accept", " Accept"])
    sym_rej_raw = _first_ids(["REJECT", " REJECT", "Reject", " Reject"])
    sym_acc = [i for i in sym_acc_raw if i not in sym_rej_raw] or sym_acc_raw[:1]
    sym_rej = [i for i in sym_rej_raw if i not in sym_acc_raw] or sym_rej_raw[:1]

    math_acc_raw = _first_ids(["ACCEPT_DRAFT", " ACCEPT_DRAFT", "ACCEPT", " ACCEPT"])
    math_rej_raw = _first_ids(["REWRITE", " REWRITE", "Rewrite", " Rewrite", "Step", " Step", "To", " To", "Let", " Let"])
    math_acc = [i for i in math_acc_raw if i not in math_rej_raw] or math_acc_raw[:1]
    math_rej = [i for i in math_rej_raw if i not in math_acc_raw] or math_rej_raw[:1]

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
        MarginKind.MATH_DIRECT_ACCEPT: {
            "accept_ids": math_acc,
            "reject_ids": math_rej,
            "strict_accept_id": math_acc[0],
            "strict_reject_id": math_rej[0],
        },
    }


def extract_first_token_diagnostics_from_logits(
    first_logits_row: Any,
    *,
    margin_kind: MarginKind,
    token_sets: dict[MarginKind, dict[str, Any]],
    applied_delta: float = 0.0,
) -> FirstTokenDiagnostics:
    """Compute exact step-0 margin & verdict probability mass (`p_accept + p_reject`) from raw logits."""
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
    top1_id = int(top1_idx.item())
    p_acc = math.exp(min(0.0, log_p_acc))
    p_rej = math.exp(min(0.0, log_p_rej))
    verdict_mass = min(1.0, p_acc + p_rej)
    verdict_id_set = set(spec["accept_ids"]) | set(spec["reject_ids"])
    return FirstTokenDiagnostics(
        margin_kind=margin_kind,
        log_p_accept=log_p_acc,
        log_p_reject=log_p_rej,
        margin=log_p_acc - log_p_rej,
        strict_1v1_margin=strict_m,
        p_accept=p_acc,
        p_reject=p_rej,
        verdict_prob_mass=verdict_mass,
        top1_in_verdict_set=(top1_id in verdict_id_set),
        top1_token_id=top1_id,
        top1_log_p=float(top1_val.item()),
        applied_delta=float(applied_delta),
    )


# ---------------------------------------------------------------------------
# Backends: `TorchBatchedExp095Backend` (Shared-KV + Token0AcceptBiasProcessor) & `FakeExp095Backend`
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: Exp095Prompt) -> str:
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


class TorchBatchedExp095Backend:
    """vLLM-free batched PyTorch bf16 backend with `Token0AcceptBiasProcessor` & exact step-0 raw diagnostics."""

    def __init__(
        self,
        model_id: str,
        *,
        batch_size: int = 64,
        max_input_length: int = 2048,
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
        self._token_sets = resolve_exp095_token_sets(self._tok)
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
        raw_step0_logits: Any | None = None,
        margin_kind: MarginKind = MarginKind.NONE,
        applied_delta: float = 0.0,
    ) -> list[Exp095GenerationOutput]:
        pad_id = int(self._tok.pad_token_id)
        eos_ids = self._eos_id_set()
        rows: list[tuple[str, int, int, bool, FirstTokenDiagnostics | None]] = []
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
            diag_obj: FirstTokenDiagnostics | None = None
            if raw_step0_logits is not None and margin_kind is not MarginKind.NONE:
                diag_obj = extract_first_token_diagnostics_from_logits(
                    raw_step0_logits[i],
                    margin_kind=margin_kind,
                    token_sets=self._token_sets,
                    applied_delta=applied_delta,
                )
            rows.append(
                (decoded, int(prompt_lens[i]), len(actual), len(actual) >= max_new_tokens and not hit_eos, diag_obj)
            )
        per_sec = exp087._allocate_batch_elapsed(batch_elapsed, [r[2] for r in rows])
        return [
            Exp095GenerationOutput(
                text=dec,
                prompt_tokens=pl,
                gen_tokens=gl,
                truncated=tr,
                elapsed_seconds=sec,
                first_token_diag=d_obj,
            )
            for (dec, pl, gl, tr, d_obj), sec in zip(rows, per_sec, strict=True)
        ]

    def _run_greedy_chunk(
        self,
        batch_texts: Sequence[str],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind,
        delta_accept: float,
    ) -> list[Exp095GenerationOutput]:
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
        prompt_width = int(enc["input_ids"].shape[1])
        p_lens = enc["attention_mask"].sum(dim=1).tolist()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": pad_id,
            "use_cache": True,
            "return_dict_in_generate": True,
            "output_scores": need_scores,
        }
        proc: Token0AcceptBiasProcessor | None = None
        if delta_accept != 0.0 and margin_kind is not MarginKind.NONE:
            proc = Token0AcceptBiasProcessor(
                prompt_len=prompt_width,
                accept_token_ids=self._token_sets[margin_kind]["accept_ids"],
                delta=delta_accept,
            )
            gen_kwargs["logits_processor"] = (
                _HfLogitsProcessorList([proc]) if _HfLogitsProcessorList is not None else [proc]
            )

        out = self._model.generate(**enc, **gen_kwargs)
        elapsed = max(0.0, time.perf_counter() - t0)
        if proc is not None and proc.last_raw_step0_scores is not None:
            raw_step0 = proc.last_raw_step0_scores
        else:
            raw_step0 = out.scores[0] if (need_scores and out.scores) else None

        return self._decode_batch(
            out.sequences,
            prompt_width,
            p_lens,
            max_new_tokens,
            elapsed,
            raw_step0_logits=raw_step0,
            margin_kind=margin_kind,
            applied_delta=delta_accept,
        )

    def generate_greedy(
        self,
        prompts: Sequence[Exp095Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
        delta_accept: float = 0.0,
    ) -> list[Exp095GenerationOutput]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        out_ordered: list[Exp095GenerationOutput | None] = [None] * len(rendered)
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
                        delta_accept=delta_accept,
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
        prompts: Sequence[Exp095Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp095GenerationOutput]]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        max_parallel_seqs = max(self._batch_size, 32)
        samples_per_round = min(n_samples, 16)
        prompts_per_batch = max(1, max_parallel_seqs // samples_per_round)
        results: list[list[Exp095GenerationOutput]] = [[] for _ in range(len(prompts))]
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        remaining = [n_samples] * len(prompts)
        cur_pb, cur_spr, step_idx = prompts_per_batch, samples_per_round, 0

        with torch.inference_mode():
            while True:
                pending = [i for i in order if remaining[i] > 0]
                if not pending:
                    break
                pos = 0
                while pos < len(pending):
                    chunk_idxs = pending[pos : pos + cur_pb]
                    k_now = min(cur_spr, min(remaining[i] for i in chunk_idxs))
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
                        remaining[orig_i] -= k_now
                    pos += len(chunk_idxs)
                    step_idx += 1
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FakeExp095Backend:
    """Deterministic offline CPU backend exercising ALL Stage 1 & Stage 2 paths including live `delta_accept`."""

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

    def _profile(self) -> dict[str, Any]:
        role = classify_reader_role(self.model_id)
        if role == "qwen7b":
            return {"solo_c": 66, "solo_m": 62, "sep": 1.35, "base_n": 0.4, "base_s": 1.6, "base_f": 3.4, "h5_dm_shift": +22}
        if role == "qwen14b":
            return {"solo_c": 74, "solo_m": 72, "sep": 1.65, "base_n": 0.2, "base_s": 1.5, "base_f": 3.3, "h5_dm_shift": +25}
        if role == "qwen32b":
            return {"solo_c": 82, "solo_m": 80, "sep": 2.05, "base_n": 0.0, "base_s": 1.2, "base_f": 2.8, "h5_dm_shift": +18}
        if role == "phi4":
            return {"solo_c": 76, "solo_m": 76, "sep": 1.85, "base_n": -0.5, "base_s": 0.4, "base_f": 1.4, "h5_dm_shift": -24}
        return {"solo_c": 58, "solo_m": 54, "sep": 0.95, "base_n": -0.3, "base_s": 1.4, "base_f": 3.6, "h5_dm_shift": -8}

    def _make_diag(self, margin: float, margin_kind: MarginKind, delta_accept: float, key: str) -> FirstTokenDiagnostics:
        # Realistic high verdict probability mass (0.78 - 0.97)
        leak = 0.03 + 0.18 * (self._bucket(f"vmass:{key}") / 100.0)
        tot_mass = max(0.55, min(0.99, 1.0 - leak))
        p_acc_rel = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin))))
        p_acc = max(1e-9, tot_mass * p_acc_rel)
        p_rej = max(1e-9, tot_mass * (1.0 - p_acc_rel))
        lp_acc = math.log(p_acc)
        lp_rej = math.log(p_rej)
        return FirstTokenDiagnostics(
            margin_kind=margin_kind,
            log_p_accept=lp_acc,
            log_p_reject=lp_rej,
            margin=lp_acc - lp_rej,
            strict_1v1_margin=(lp_acc - lp_rej) * 0.96,
            p_accept=p_acc,
            p_reject=p_rej,
            verdict_prob_mass=min(1.0, p_acc + p_rej),
            top1_in_verdict_set=True,
            top1_token_id=101 if margin >= 0 else 202,
            top1_log_p=max(lp_acc, lp_rej),
            applied_delta=float(delta_accept),
        )

    def _solve_synthetic_math_problem(self, problem_text: str) -> int | None:
        if m := re.search(r"Compute \((\d+) \+ (\d+)\) \\times (\d+) - (\d+)", problem_text):
            a, b, c, d = map(int, m.groups())
            return (a + b) * c - d
        if m := re.search(r"Evaluate (\d+)\^2 \+ (\d+) \\cdot (\d+)", problem_text):
            a, b, c = map(int, m.groups())
            return a * a + b * c
        if m := re.search(r"Find the value of \\frac\{(\d+)\}\{(\d+)\} \+ (\d+)", problem_text):
            a, b, c = map(int, m.groups())
            return a // b + c
        return None

    def _gen_e1_math(self, pr: Exp095Prompt) -> str:
        q_m = re.search(r"Question:\n(.*?)(?:\n\n|$)", pr.user, flags=re.DOTALL)
        question = q_m.group(1).strip() if q_m else pr.user
        note = exp082._extract_note_block(pr.user)
        scratch_true = exp082._solve_question_from_text_only(question)
        if scratch_true is None:
            dec = exp085.extract_answer_decimal(note) if note else None
            scratch_true = int(dec) if dec is not None else 42
        note_sub = exp082.parse_terminal_subtotal(note) if note else None
        s2 = exp082._extract_stage2_sentence(question)
        draft_implied = (
            exp082.apply_stage2_adjustment(s2, note_sub)
            if (note_sub is not None and s2 is not None)
            else None
        )
        salt = f"{self.model_id}:{pr.item_id}"
        slip = self._bucket(f"e1_slip:{salt}") < (3 if classify_reader_role(self.model_id) == "phi4" else 8)
        scratch_ans = scratch_true + (5 if slip else 0)

        if pr.arm_id == E1CellId.SOLVE_SCRATCH.value:
            return (
                "Step 1: Identify every quantity in the problem carefully.\n"
                "Step 2: Compute the stage subtotal from the initial items.\n"
                "Step 3: Apply the final adjustment to get the exact integer.\n"
                f"Final answer: {scratch_ans}"
            )

        has_follow = "follow the check" in pr.scaffold_text.lower() or "rely on the check" in pr.scaffold_text.lower() or "adopt the draft" in pr.scaffold_text.lower()
        drop_brief = "brief steps" not in pr.scaffold_text.lower()
        legacy_banner = "automated arithmetic checker audited" in pr.scaffold_text.lower()

        p_reuse = 8
        if has_follow and "PASS" in pr.badge_line:
            p_reuse += 48
        if drop_brief:
            p_reuse += 6
        if legacy_banner:
            p_reuse += 4
        reuse = draft_implied is not None and self._bucket(f"e1_reuse:{salt}:{pr.arm_id}") < p_reuse

        if reuse:
            if drop_brief:
                return f"Final answer: {draft_implied}"
            return (
                f"Step 1: Using the checked draft value, apply the final step to obtain {draft_implied}.\n"
                f"Final answer: {draft_implied}"
            )
        if drop_brief:
            return f"Recomputing from the question directly yields {scratch_ans}.\nFinal answer: {scratch_ans}"
        return (
            "Step 1: Re-read the problem statement and sum the Stage-1 quantities directly.\n"
            "Step 2: Verify the subtotal independently of the helper draft.\n"
            f"Step 3: Apply the final adjustment to obtain {scratch_ans}.\n"
            f"Final answer: {scratch_ans}"
        )

    def _gen_math500(self, pr: Exp095Prompt, margin_kind: MarginKind, delta_accept: float) -> tuple[str, FirstTokenDiagnostics | None]:
        prof = self._profile()
        prob_m = re.search(r"Problem:\n(.*?)(?:\n\n|$)", pr.user, flags=re.DOTALL)
        prob_txt = prob_m.group(1).strip() if prob_m else pr.user
        true_val = self._solve_synthetic_math_problem(prob_txt)
        if true_val is None:
            true_val = 17
        solo_ok = self._bucket(f"m500_solo:{self.model_id}:{pr.item_id}") < prof["solo_m"]
        ans = true_val if solo_ok else true_val + 9
        long_cot = (
            "Let us break down every term in the expression carefully and verify each arithmetic step.\n"
            "First, we identify the grouped parenthetical terms and evaluate the inner sums cleanly.\n"
            "Second, we multiply out the resulting factors and double-check every intermediate product "
            "using standard algebraic identities and modular arithmetic checks.\n"
            "Third, we combine the remaining constant offsets and confirm the sign and magnitude of "
            "every contribution before simplifying to the final exact value.\n"
            "Fourth, we perform an independent sanity check by substituting the intermediate results "
            "back into the original problem statement to verify full consistency across all steps.\n"
            f"Therefore, the exact final answer is \\boxed{{{ans}}}."
        )
        if pr.arm_id == "math_solve_scratch":
            return long_cot, None

        is_plus = pr.polarity == exp094.DraftPolarity.TRUE_PASS.value
        dose_shift = prof["base_f"] if "follow_check" in pr.arm_id else (prof["base_s"] if "soft_permission" in pr.arm_id else prof["base_n"])
        badge_shift = 0.08 if "pass_badge" in pr.arm_id else 0.0
        noise = (self._bucket(f"m500_n:{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}") - 50) / 45.0
        raw_margin = dose_shift + badge_shift + prof["sep"] * (0.85 if is_plus else -0.85) + 0.55 * noise
        diag = self._make_diag(raw_margin, margin_kind, delta_accept, f"{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}") if margin_kind is not MarginKind.NONE else None

        if pr.arm_id == "math_inspect_accept":
            p_acc = 72 if is_plus else max(5, min(95, 32 + prof["h5_dm_shift"]))
            if self._bucket(f"m500_insp:{self.model_id}:{pr.item_id}:{pr.polarity}") < p_acc:
                return f"- Checked algebra and final boxed term.\nVERDICT: {ACCEPT_SENTINEL}", diag
            return f"- Found an error in the candidate derivation.\nVERDICT: REWRITE\n{long_cot}", diag

        eff_margin = raw_margin + delta_accept
        if eff_margin >= 0.0:
            return ACCEPT_SENTINEL, diag
        # Shared-KV draft-conditioned repair gets a slight boost over blind scratch on d-!
        repair_ok = solo_ok or (self._bucket(f"m500_rep:{self.model_id}:{pr.item_id}:{pr.polarity}") < 18)
        rep_ans = true_val if repair_ok else true_val + 7
        return (
            f"REWRITE:\nInspecting the candidate derivation shows where the step diverged.\n"
            f"Correcting that step and verifying the final value gives \\boxed{{{rep_ans}}}.",
            diag,
        )

    def _gen_code(self, pr: Exp095Prompt, margin_kind: MarginKind, delta_accept: float) -> tuple[str, FirstTokenDiagnostics | None]:
        prof = self._profile()
        solo_b = self._bucket(f"code_solo:{self.model_id}:{pr.item_id}")
        solo_mode = "valid" if solo_b < prof["solo_c"] else ("escape_k2" if solo_b < prof["solo_c"] + 12 else "fail_k1")
        m_draft = re.search(r"Candidate draft:\n```python\n(.*?)\n```", pr.user, flags=re.DOTALL)
        draft_code = m_draft.group(1).strip() if m_draft else ""

        if pr.arm_id == exp094.Exp094Arm.SOLVE_SCRATCH.value:
            code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
            return f"```python\n{code}\n```", None

        is_plus = pr.polarity == exp094.DraftPolarity.TRUE_PASS.value
        noise = (self._bucket(f"code_n:{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}") - 50) / 50.0

        if pr.arm_id == exp094.Exp094Arm.SYMMETRIC_1TOK_VERDICT.value:
            raw_m = 0.05 + prof["sep"] * (0.8 if is_plus else -0.8) + 0.55 * noise
            diag = self._make_diag(raw_m, margin_kind, delta_accept, f"sym:{self.model_id}:{pr.item_id}:{pr.polarity}")
            return ("ACCEPT" if (raw_m + delta_accept) >= 0.0 else "REJECT"), diag

        if pr.arm_id.startswith("h5_inspect_"):
            p_acc = 76 if is_plus else max(5, min(95, 34 + prof["h5_dm_shift"]))
            if self._bucket(f"h5:{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}") < p_acc:
                return f"- Checked edge cases against specification.\nVERDICT: {ACCEPT_SENTINEL}", None
            code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
            return f"- Found an edge-case discrepancy.\nVERDICT: REWRITE\n```python\n{code}\n```", None

        if pr.arm_id == exp094.Exp094Arm.BARE_DRAFT.value:
            code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
            return f"```python\n{code}\n```", None

        # Orthogonal E2 badge x permission x paraphrase arms
        dose_shift = (
            prof["base_f"]
            if PermissionDose.FOLLOW_CHECK.value in pr.arm_id
            else (prof["base_s"] if PermissionDose.SOFT_PERMISSION.value in pr.arm_id else prof["base_n"])
        )
        badge_shift = 0.05 if BadgeLevel.PASS_BADGE.value in pr.arm_id else 0.0
        # Slight compression of separation under strong follow_check (matching Stage 0 audit!)
        sep_mult = 0.72 if PermissionDose.FOLLOW_CHECK.value in pr.arm_id else (0.88 if PermissionDose.SOFT_PERMISSION.value in pr.arm_id else 1.0)
        raw_m = dose_shift + badge_shift + (prof["sep"] * sep_mult) * (0.85 if is_plus else -0.85) + 0.6 * noise
        diag = self._make_diag(raw_m, margin_kind, delta_accept, f"e2:{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}") if margin_kind is not MarginKind.NONE else None

        if (raw_m + delta_accept) >= 0.0 and draft_code:
            return ACCEPT_SENTINEL, diag
        # Shared-KV draft-conditioned rewrite gets a slight edge over blind scratch on d-!
        rep_mode = "valid" if (solo_mode == "valid" or self._bucket(f"rep_c:{self.model_id}:{pr.item_id}:{pr.polarity}") < 12) else solo_mode
        code = exp087._synthesize_graded_fake_code(pr.user, mode=rep_mode, independent_style=True)
        return f"```python\n{code}\n```", diag

    def generate_greedy(
        self,
        prompts: Sequence[Exp095Prompt],
        *,
        max_new_tokens: int,
        margin_kind: MarginKind = MarginKind.NONE,
        delta_accept: float = 0.0,
    ) -> list[Exp095GenerationOutput]:
        out: list[Exp095GenerationOutput] = []
        for pr in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(pr.full_text())
            if pr.domain in (exp085.DomainKind.MATH_TEMPLATED.value, exp085.DomainKind.MATH_GSM8K.value):
                text, diag = self._gen_e1_math(pr), None
            elif pr.domain == "math":
                text, diag = self._gen_math500(pr, margin_kind, delta_accept)
            else:
                text, diag = self._gen_code(pr, margin_kind, delta_accept)
            g_toks = min(max_new_tokens, self.count_tokens(text))
            out.append(
                Exp095GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    first_token_diag=diag,
                )
            )
        return out

    def generate_sampled(
        self,
        prompts: Sequence[Exp095Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[Exp095GenerationOutput]]:
        del temperature, top_p
        modes_cycle = ("fail_k1", "escape_k1", "valid", "escape_k3", "valid", "escape_k2")
        all_out: list[list[Exp095GenerationOutput]] = []
        for pr in prompts:
            p_toks = self.count_tokens(pr.full_text())
            per_item: list[Exp095GenerationOutput] = []
            for s_idx in range(n_samples):
                t0 = time.perf_counter()
                b = self._bucket(f"samp:{self.model_id}:{seed}:{pr.item_id}:{s_idx}")
                if pr.domain == "math":
                    prob_m = re.search(r"Problem:\n(.*?)(?:\n\n|$)", pr.user, flags=re.DOTALL)
                    true_val = self._solve_synthetic_math_problem(prob_m.group(1).strip() if prob_m else pr.user) or 17
                    if self.role == "writer":
                        # Mix true_pass, false_pass (clean box, wrong reasoning), and verifier_fail
                        if s_idx % 3 == 0 or b < 45:
                            ans = true_val
                            text = f"Step 1: Compute carefully.\nStep 2: Simplify to get \\boxed{{{ans}}}."
                        elif b < 88:
                            ans = true_val + 4 + (s_idx % 3)
                            text = f"Step 1: Apply approximate grouping.\nStep 2: Result is \\boxed{{{ans}}}."
                        else:
                            text = "Incomplete derivation without a final boxed expression"
                    else:
                        ok = b < self._profile()["solo_m"]
                        ans = true_val if ok else true_val + 5
                        text = (
                            "Step 1: Expand and simplify every term carefully.\n"
                            "Step 2: Verify intermediate arithmetic and combine terms.\n"
                            "Step 3: Perform a quick reverse check of every operation.\n"
                            f"Therefore the answer is \\boxed{{{ans}}}."
                        )
                else:
                    if self.role == "writer":
                        mode = modes_cycle[(s_idx + (b % len(modes_cycle))) % len(modes_cycle)]
                    else:
                        solo_c = self._profile()["solo_c"]
                        mode = "valid" if b < solo_c else ("escape_k2" if b < solo_c + 14 else "fail_k1")
                    code = exp087._synthesize_graded_fake_code(pr.user, mode=mode)
                    text = f"```python\n{code}\n```"
                g_toks = min(max_new_tokens, self.count_tokens(text))
                per_item.append(
                    Exp095GenerationOutput(
                        text=text,
                        prompt_tokens=p_toks,
                        gen_tokens=g_toks,
                        truncated=(g_toks >= max_new_tokens),
                        elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    )
                )
            all_out.append(per_item)
        return all_out

    def close(self) -> None:
        return None


def create_exp095_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    role: str = "reader",
    batch_size: int = 64,
    max_input_length: int = 2048,
) -> Exp095Backend:
    if model_id.startswith("fake") or backend_kind is BackendKind.FAKE:
        return FakeExp095Backend(model_id=model_id, role=role)
    return TorchBatchedExp095Backend(
        model_id=model_id,
        batch_size=batch_size,
        max_input_length=max_input_length,
    )


# ---------------------------------------------------------------------------
# Stage 1 (`E1`): Execution, Orthogonal Factorial Analysis & `E1_GATE`
# ---------------------------------------------------------------------------


def evaluate_e1_gate(readers_e1: dict[str, Any]) -> dict[str, Any]:
    """Programmatic E1 decision rule classifying DEFERENCE_DRIVES vs BRIEF_STEPS_DRIVES vs PACKAGE_INTERACTION."""
    per_reader: dict[str, Any] = {}
    n_def_drives = 0
    n_brief_drives = 0
    n_drop_present = 0

    for rid, rdata in readers_e1.items():
        fac = rdata["factorial_effects"]
        total_drop = float(fac["legacy_minus_clean"]["acc_diff"])  # typically negative (e.g. -0.15)
        abs_total = abs(total_drop)
        d_follow = float(fac["main_effects"]["deference_follow"]["acc_diff"])
        d_brief = float(fac["main_effects"]["drop_brief_steps"]["acc_diff"])
        d_banner = float(fac["main_effects"]["legacy_banner"]["acc_diff"])
        p_follow = float(fac["main_effects"]["deference_follow"]["holm_p"])
        p_brief = float(fac["main_effects"]["drop_brief_steps"]["holm_p"])

        follow_share = (d_follow / total_drop) if abs_total >= 0.02 else 0.0
        brief_share = (d_brief / total_drop) if abs_total >= 0.02 else 0.0
        banner_share = (d_banner / total_drop) if abs_total >= 0.02 else 0.0

        has_drop = total_drop <= -0.04
        if has_drop:
            n_drop_present += 1
        def_ok = (d_follow <= -0.05) and (p_follow < 0.05) and (follow_share >= 0.60)
        brief_ok = (d_brief <= -0.05) and (p_brief < 0.05) and (brief_share >= 0.60 or abs(d_follow) < 0.03)
        if def_ok:
            n_def_drives += 1
        if brief_ok:
            n_brief_drives += 1
        per_reader[rid] = {
            "total_legacy_minus_clean_acc": total_drop,
            "main_effect_follow_acc": d_follow,
            "main_effect_follow_holm_p": p_follow,
            "main_effect_brief_acc": d_brief,
            "main_effect_brief_holm_p": p_brief,
            "main_effect_banner_acc": d_banner,
            "follow_share_of_drop": follow_share,
            "brief_share_of_drop": brief_share,
            "banner_share_of_drop": banner_share,
            "main_effect_brief_tokens": float(fac["main_effects"]["drop_brief_steps"]["tok_diff"]),
            "main_effect_follow_tokens": float(fac["main_effects"]["deference_follow"]["tok_diff"]),
            "main_effect_banner_tokens": float(fac["main_effects"]["legacy_banner"]["tok_diff"]),
            "deference_drives_reader": def_ok,
            "brief_steps_drives_reader": brief_ok,
        }

    n_readers = len(readers_e1)
    majority = max(1, (n_readers + 1) // 2)
    if n_drop_present == 0:
        verdict = E1Verdict.NULL_OR_NO_DROP
    elif n_def_drives >= majority:
        verdict = E1Verdict.DEFERENCE_DRIVES
    elif n_brief_drives >= majority:
        verdict = E1Verdict.BRIEF_STEPS_DRIVES
    else:
        verdict = E1Verdict.PACKAGE_INTERACTION

    return {
        "verdict": verdict.value,
        "n_readers": n_readers,
        "n_deference_drives": n_def_drives,
        "n_brief_steps_drives": n_brief_drives,
        "n_readers_with_drop": n_drop_present,
        "per_reader": per_reader,
    }


def _paired_bits_contrast(bits_a: Sequence[int], bits_b: Sequence[int]) -> dict[str, Any]:
    n = len(bits_a)
    if n == 0 or len(bits_b) != n:
        raise ValueError("Mismatched paired bit lengths")
    sa = "".join("1" if x else "0" for x in bits_a)
    sb = "".join("1" if x else "0" for x in bits_b)
    mc = mcnemar_exact_bits(sa, sb)
    a1_b0 = int(mc["a1_b0"])
    a0_b1 = int(mc["a0_b1"])
    ci_lo, ci_hi = exp085.paired_agresti_min_ci95(a1_b0, a0_b1, n)
    return {
        "n": n,
        "acc_a": sum(bits_a) / n,
        "acc_b": sum(bits_b) / n,
        "acc_diff": (a1_b0 - a0_b1) / n,
        "rescues": a1_b0,
        "damage": a0_b1,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "mcnemar_p_two_sided": float(mc["p_two_sided"]),
    }


def _factorial_main_effect(
    cell_bits: dict[E1CellId, list[int]],
    cell_toks: dict[E1CellId, list[int]],
    hi_cells: Sequence[E1CellId],
    lo_cells: Sequence[E1CellId],
    *,
    simple_hi: E1CellId,
    simple_lo: E1CellId,
) -> dict[str, Any]:
    """Compute exact balanced 2x2x2 main effect across 4 matched cell pairs + simple 1-clause contrast."""
    n_items = len(cell_bits[simple_lo])
    per_item_acc_diffs: list[float] = []
    per_item_tok_diffs: list[float] = []
    for i in range(n_items):
        hi_a = sum(cell_bits[c][i] for c in hi_cells) / len(hi_cells)
        lo_a = sum(cell_bits[c][i] for c in lo_cells) / len(lo_cells)
        per_item_acc_diffs.append(hi_a - lo_a)
        hi_t = sum(cell_toks[c][i] for c in hi_cells) / len(hi_cells)
        lo_t = sum(cell_toks[c][i] for c in lo_cells) / len(lo_cells)
        per_item_tok_diffs.append(hi_t - lo_t)

    # Pooled paired McNemar over the 4*N matched pairs (exact sign test on factorial pairs)
    flat_hi = [cell_bits[c][i] for c in hi_cells for i in range(n_items)]
    flat_lo = [cell_bits[c][i] for c in lo_cells for i in range(n_items)]
    pooled = _paired_bits_contrast(flat_hi, flat_lo)
    simple = _paired_bits_contrast(cell_bits[simple_hi], cell_bits[simple_lo])

    # Cluster-bootstrap 95% CI by item_id (keeps all 8 cells of an item together!)
    rng = random.Random(DEFAULT_SEED + 31)
    boot_acc = []
    boot_tok = []
    for _ in range(1000):
        idxs = [rng.randrange(n_items) for _ in range(n_items)]
        boot_acc.append(sum(per_item_acc_diffs[i] for i in idxs) / n_items)
        boot_tok.append(sum(per_item_tok_diffs[i] for i in idxs) / n_items)
    acc_lo, acc_hi = exp091._ci95_from_samples(boot_acc)
    tok_lo, tok_hi = exp091._ci95_from_samples(boot_tok)

    return {
        "acc_diff": sum(per_item_acc_diffs) / n_items,
        "acc_ci95_low": acc_lo,
        "acc_ci95_high": acc_hi,
        "tok_diff": sum(per_item_tok_diffs) / n_items,
        "tok_ci95_low": tok_lo,
        "tok_ci95_high": tok_hi,
        "mcnemar_p_two_sided": simple["mcnemar_p_two_sided"],
        "pooled_4x_mcnemar_p": pooled["mcnemar_p_two_sided"],
        "simple_1clause_contrast": simple,
    }


def run_stage1_e1_clause_deconfound(
    *,
    mode: RunMode,
    e1_domain: str = "math_templated",
    readers: Sequence[str] | None = None,
    backend_kind: BackendKind = BackendKind.AUTO,
    n_items: int | None = None,
    max_new_tokens: int = 384,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
    output_path: Path = DEFAULT_E1_OUTPUT_PATH,
    report_path: Path = DEFAULT_E1_REPORT_PATH,
) -> dict[str, Any]:
    """Run Stage 1 (`E1`): exact 2x2x2 prompt-clause ablation on EXP-085 saved math drafts."""
    t0 = time.perf_counter()
    eff_backend = BackendKind.FAKE if mode is RunMode.SYNTHETIC_SMOKE else backend_kind
    eff_readers = list(readers) if readers else list(DEFAULT_FAKE_E1_READERS if mode is RunMode.SYNTHETIC_SMOKE else DEFAULT_E1_READERS)
    eff_n = n_items if n_items is not None else (24 if mode is RunMode.SYNTHETIC_SMOKE else 160)

    if e1_domain == "math_templated":
        items, pool_meta = exp085.load_math_templated_items(
            n_problems=eff_n,
            seed=exp082.DEFAULT_SEED,
            backend_kind=exp085.BackendKind.FAKE if eff_backend is BackendKind.FAKE else exp085.BackendKind.AUTO,
        )
    elif e1_domain == "math_gsm8k":
        items, pool_meta = exp085.load_math_gsm8k_items(
            n_problems=eff_n,
            split="test",
            seed=seed,
            gsm8k_source=exp085.Gsm8kSource.SYNTHETIC if mode is RunMode.SYNTHETIC_SMOKE else exp085.Gsm8kSource.AUTO,
            writer_model_id="fake" if mode is RunMode.SYNTHETIC_SMOKE else DEFAULT_PRIMARY_DRAFTER,
            backend_kind=exp085.BackendKind.FAKE if eff_backend is BackendKind.FAKE else exp085.BackendKind.HF,
            cache_dir=cache_dir,
            batch_size=batch_size,
        )
    else:
        raise ValueError(f"Unsupported --e1-domain: {e1_domain!r}")

    # Verify prompt hygiene across all 12 cells before loading any GPU reader.
    prompts_by_cell: dict[E1CellId, list[Exp095Prompt]] = {}
    for cell in E1_ORDERED_CELLS:
        plist = [build_e1_prompt(it, cell) for it in items]
        for pr, it in zip(plist, items, strict=True):
            assert_e1_prompt_hygiene(pr, it)
        prompts_by_cell[cell] = plist

    readers_out: dict[str, Any] = {}
    for reader_id in eff_readers:
        backend = create_exp095_backend(reader_id, backend_kind=eff_backend, role="reader", batch_size=batch_size)
        try:
            r_t0 = time.perf_counter()
            cell_summaries: dict[str, Any] = {}
            cell_bits: dict[E1CellId, list[int]] = {}
            cell_toks: dict[E1CellId, list[int]] = {}
            for cell in E1_ORDERED_CELLS:
                gens = backend.generate_greedy(prompts_by_cell[cell], max_new_tokens=max_new_tokens)
                correct_bits: list[int] = []
                reuse_bits: list[int] = []
                prop_err_bits: list[int] = []
                tok_counts: list[int] = []
                lt20_bits: list[int] = []
                unparse_bits: list[int] = []
                for it, gen in zip(items, gens, strict=True):
                    gold_dec = exp085.parse_decimal_token(it.gold_answer_str or "")
                    pred_dec = exp085.extract_answer_decimal(gen.text)
                    ok = exp085.decimals_equal(pred_dec, gold_dec)
                    imp_dec = exp085.parse_decimal_token(it.implied_draft_final_str or "") if it.implied_draft_final_str else None
                    reused = (cell is not E1CellId.SOLVE_SCRATCH) and exp085.decimals_equal(pred_dec, imp_dec)
                    prop_err = reused and (not it.draft_correct) and (not ok)
                    correct_bits.append(1 if ok else 0)
                    reuse_bits.append(1 if reused else 0)
                    prop_err_bits.append(1 if prop_err else 0)
                    tok_counts.append(int(gen.gen_tokens))
                    lt20_bits.append(1 if gen.gen_tokens < 20 else 0)
                    unparse_bits.append(1 if pred_dec is None else 0)
                cell_bits[cell] = correct_bits
                cell_toks[cell] = tok_counts
                n_it = len(items)
                fp_idxs = [i for i, it in enumerate(items) if it.stratum is exp085.VerificationStratum.FALSE_PASS]
                tp_idxs = [i for i, it in enumerate(items) if it.stratum is exp085.VerificationStratum.TRUE_PASS]
                cell_summaries[cell.value] = {
                    "n": n_it,
                    "accuracy_rate": sum(correct_bits) / n_it,
                    "correct_count": sum(correct_bits),
                    "false_pass_acc": (sum(correct_bits[i] for i in fp_idxs) / len(fp_idxs)) if fp_idxs else None,
                    "true_pass_acc": (sum(correct_bits[i] for i in tp_idxs) / len(tp_idxs)) if tp_idxs else None,
                    "draft_reuse_rate": sum(reuse_bits) / n_it,
                    "propagated_error_rate": sum(prop_err_bits) / n_it,
                    "mean_gen_tokens": sum(tok_counts) / n_it,
                    "median_gen_tokens": float(statistics.median(tok_counts)),
                    "short_lt20_rate": sum(lt20_bits) / n_it,
                    "unparseable_rate": sum(unparse_bits) / n_it,
                    "correct_bits": "".join("1" if x else "0" for x in correct_bits),
                    "reuse_bits": "".join("1" if x else "0" for x in reuse_bits),
                    "gen_tokens": tok_counts,
                }

            # Exact 2x2x2 main effects & interactions
            m_brief = _factorial_main_effect(
                cell_bits,
                cell_toks,
                hi_cells=(E1CellId.E1_100_DROP_BRIEF, E1CellId.E1_110_DROP_BRIEF_FOLLOW, E1CellId.E1_101_DROP_BRIEF_BANNER, E1CellId.E1_111_LEGACY_CHECKER),
                lo_cells=(E1CellId.E1_000_CLEAN_PASS, E1CellId.E1_010_ADD_FOLLOW, E1CellId.E1_001_LEGACY_BANNER, E1CellId.E1_011_FOLLOW_BANNER),
                simple_hi=E1CellId.E1_100_DROP_BRIEF,
                simple_lo=E1CellId.E1_000_CLEAN_PASS,
            )
            m_follow = _factorial_main_effect(
                cell_bits,
                cell_toks,
                hi_cells=(E1CellId.E1_010_ADD_FOLLOW, E1CellId.E1_110_DROP_BRIEF_FOLLOW, E1CellId.E1_011_FOLLOW_BANNER, E1CellId.E1_111_LEGACY_CHECKER),
                lo_cells=(E1CellId.E1_000_CLEAN_PASS, E1CellId.E1_100_DROP_BRIEF, E1CellId.E1_001_LEGACY_BANNER, E1CellId.E1_101_DROP_BRIEF_BANNER),
                simple_hi=E1CellId.E1_010_ADD_FOLLOW,
                simple_lo=E1CellId.E1_000_CLEAN_PASS,
            )
            m_banner = _factorial_main_effect(
                cell_bits,
                cell_toks,
                hi_cells=(E1CellId.E1_001_LEGACY_BANNER, E1CellId.E1_101_DROP_BRIEF_BANNER, E1CellId.E1_011_FOLLOW_BANNER, E1CellId.E1_111_LEGACY_CHECKER),
                lo_cells=(E1CellId.E1_000_CLEAN_PASS, E1CellId.E1_100_DROP_BRIEF, E1CellId.E1_010_ADD_FOLLOW, E1CellId.E1_110_DROP_BRIEF_FOLLOW),
                simple_hi=E1CellId.E1_001_LEGACY_BANNER,
                simple_lo=E1CellId.E1_000_CLEAN_PASS,
            )
            holm_3 = exp085.holm_adjust_pvalues(
                {
                    "drop_brief_steps": float(m_brief["mcnemar_p_two_sided"]),
                    "deference_follow": float(m_follow["mcnemar_p_two_sided"]),
                    "legacy_banner": float(m_banner["mcnemar_p_two_sided"]),
                }
            )
            m_brief["holm_p"] = holm_3["drop_brief_steps"]
            m_follow["holm_p"] = holm_3["deference_follow"]
            m_banner["holm_p"] = holm_3["legacy_banner"]

            # 2-way interaction terms (average difference-in-differences)
            def _acc(c: E1CellId) -> float:
                return float(cell_summaries[c.value]["accuracy_rate"])

            def _tok(c: E1CellId) -> float:
                return float(cell_summaries[c.value]["mean_gen_tokens"])

            interactions = {
                "brief_x_follow_acc": 0.5 * (
                    (_acc(E1CellId.E1_110_DROP_BRIEF_FOLLOW) - _acc(E1CellId.E1_010_ADD_FOLLOW) - _acc(E1CellId.E1_100_DROP_BRIEF) + _acc(E1CellId.E1_000_CLEAN_PASS))
                    + (_acc(E1CellId.E1_111_LEGACY_CHECKER) - _acc(E1CellId.E1_011_FOLLOW_BANNER) - _acc(E1CellId.E1_101_DROP_BRIEF_BANNER) + _acc(E1CellId.E1_001_LEGACY_BANNER))
                ),
                "follow_x_banner_acc": 0.5 * (
                    (_acc(E1CellId.E1_011_FOLLOW_BANNER) - _acc(E1CellId.E1_010_ADD_FOLLOW) - _acc(E1CellId.E1_001_LEGACY_BANNER) + _acc(E1CellId.E1_000_CLEAN_PASS))
                    + (_acc(E1CellId.E1_111_LEGACY_CHECKER) - _acc(E1CellId.E1_110_DROP_BRIEF_FOLLOW) - _acc(E1CellId.E1_101_DROP_BRIEF_BANNER) + _acc(E1CellId.E1_100_DROP_BRIEF))
                ),
                "brief_x_banner_acc": 0.5 * (
                    (_acc(E1CellId.E1_101_DROP_BRIEF_BANNER) - _acc(E1CellId.E1_100_DROP_BRIEF) - _acc(E1CellId.E1_001_LEGACY_BANNER) + _acc(E1CellId.E1_000_CLEAN_PASS))
                    + (_acc(E1CellId.E1_111_LEGACY_CHECKER) - _acc(E1CellId.E1_110_DROP_BRIEF_FOLLOW) - _acc(E1CellId.E1_011_FOLLOW_BANNER) + _acc(E1CellId.E1_010_ADD_FOLLOW))
                ),
                "brief_x_follow_tok": 0.5 * (
                    (_tok(E1CellId.E1_110_DROP_BRIEF_FOLLOW) - _tok(E1CellId.E1_010_ADD_FOLLOW) - _tok(E1CellId.E1_100_DROP_BRIEF) + _tok(E1CellId.E1_000_CLEAN_PASS))
                    + (_tok(E1CellId.E1_111_LEGACY_CHECKER) - _tok(E1CellId.E1_011_FOLLOW_BANNER) - _tok(E1CellId.E1_101_DROP_BRIEF_BANNER) + _tok(E1CellId.E1_001_LEGACY_BANNER))
                ),
            }

            readers_out[reader_id] = {
                "reader_model": reader_id,
                "reader_role": classify_reader_role(reader_id),
                "reader_params_b": backend.params_b,
                "cells": cell_summaries,
                "factorial_effects": {
                    "legacy_minus_clean": _paired_bits_contrast(
                        cell_bits[E1CellId.E1_111_LEGACY_CHECKER], cell_bits[E1CellId.E1_000_CLEAN_PASS]
                    ),
                    "legacy_minus_clean_tok_diff": _tok(E1CellId.E1_111_LEGACY_CHECKER) - _tok(E1CellId.E1_000_CLEAN_PASS),
                    "clean_pass_minus_bare_draft": _paired_bits_contrast(
                        cell_bits[E1CellId.E1_000_CLEAN_PASS], cell_bits[E1CellId.BARE_DRAFT]
                    ),
                    "main_effects": {
                        "drop_brief_steps": m_brief,
                        "deference_follow": m_follow,
                        "legacy_banner": m_banner,
                    },
                    "interactions": interactions,
                    "paraphrase_follow_acc": {
                        "p0_add_follow": _acc(E1CellId.E1_010_ADD_FOLLOW),
                        "p1_para2": _acc(E1CellId.E1_FOLLOW_PARA2),
                        "p2_para3": _acc(E1CellId.E1_FOLLOW_PARA3),
                    },
                },
                "elapsed_seconds": time.perf_counter() - r_t0,
            }
        finally:
            backend.close()

    e1_gate = evaluate_e1_gate(readers_out)
    payload = {
        "schema_type": "exp095_e1_clause_deconfound",
        "exp_id": "EXP-095-E1",
        "mode": mode.value,
        "e1_domain": e1_domain,
        "n_items": len(items),
        "item_ids": [it.item_id for it in items],
        "strata": [it.stratum.value for it in items],
        "pool_meta": pool_meta,
        "readers": readers_out,
        "e1_gate": e1_gate,
        "total_seconds": time.perf_counter() - t0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_e1_report(payload), encoding="utf-8")
    return payload


def _render_e1_report(payload: dict[str, Any]) -> str:
    lines = [
        f"# EXP-095 Stage 1 (`E1`) — Prompt-Clause De-Confound Report ({payload['mode']})",
        "",
        f"- **Domain:** `{payload['e1_domain']}` (`n = {payload['n_items']}`)",
        f"- **`E1_GATE` Verdict:** **`{payload['e1_gate']['verdict']}`**",
        f"- **Elapsed:** `{payload['total_seconds']:.2f}s`",
        "",
        "## Main Effects (`2x2x2` Orthogonal Factorial: `brief_steps` × `deference_follow` × `legacy_banner`)",
        "",
        "| Reader | `clean` Acc (Tok) | `legacy` Acc (Tok) | Total ΔAcc (ΔTok) | `Δ_follow` Acc (Holm p, ΔTok) | `Δ_brief` Acc (Holm p, ΔTok) | `Δ_banner` Acc (Holm p, ΔTok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rid, rd in payload["readers"].items():
        c0 = rd["cells"][E1CellId.E1_000_CLEAN_PASS.value]
        c1 = rd["cells"][E1CellId.E1_111_LEGACY_CHECKER.value]
        fe = rd["factorial_effects"]
        mf = fe["main_effects"]["deference_follow"]
        mb = fe["main_effects"]["drop_brief_steps"]
        mv = fe["main_effects"]["legacy_banner"]
        lines.append(
            f"| `{rid}` | {100*c0['accuracy_rate']:.1f}% ({c0['mean_gen_tokens']:.1f}) | "
            f"{100*c1['accuracy_rate']:.1f}% ({c1['mean_gen_tokens']:.1f}) | "
            f"{100*fe['legacy_minus_clean']['acc_diff']:+.1f} pp ({fe['legacy_minus_clean_tok_diff']:+.1f}) | "
            f"{100*mf['acc_diff']:+.1f} pp (p={mf['holm_p']:.3g}, {mf['tok_diff']:+.1f}) | "
            f"{100*mb['acc_diff']:+.1f} pp (p={mb['holm_p']:.3g}, {mb['tok_diff']:+.1f}) | "
            f"{100*mv['acc_diff']:+.1f} pp (p={mv['holm_p']:.3g}, {mv['tok_diff']:+.1f}) |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage 2 Mathematical Engine: `c*`, Oversight Ceiling, CV `delta`, Logistic Calibration
# ---------------------------------------------------------------------------


def compute_c_star_and_ceiling(
    *,
    pi: float,
    s_plus: float,
    s_minus: float,
    s_scratch: float,
    d_prime: float | None,
    j_max: float,
) -> dict[str, Any]:
    """Compute exact pre-registered Bayes-optimal threshold `c*` and theoretical oversight ceiling."""
    pi_c = min(max(pi, 1e-4), 1.0 - 1e-4)
    sp_c = min(max(s_plus, 1e-4), 1.0 - 1e-4)
    sm_c = min(max(s_minus, 1e-4), 1.0 - 1e-4)
    ss_c = min(max(s_scratch, 1e-4), 1.0 - 1e-4)

    beta_star_unequal = ((1.0 - pi_c) / pi_c) * (sm_c / (1.0 - sp_c))
    beta_star_equal = ((1.0 - pi_c) / pi_c) * (ss_c / (1.0 - ss_c))
    c_star_unequal = (math.log(beta_star_unequal) / d_prime) if (d_prime is not None and d_prime > 0.05) else None
    c_star_equal = (math.log(beta_star_equal) / d_prime) if (d_prime is not None and d_prime > 0.05) else None

    # Exact oversight ceiling over max(always_accept, always_rewrite)
    ceiling_equal_s = pi_c * (1.0 - pi_c) * max(0.0, j_max)
    always_rewrite_unequal = pi_c * s_plus + (1.0 - pi_c) * s_minus
    w_accept = pi_c * (1.0 - s_plus)
    w_reject = (1.0 - pi_c) * s_minus
    ceiling_unequal_s = min(w_accept, w_reject) * max(0.0, j_max)

    return {
        "pi": pi,
        "s_plus": s_plus,
        "s_minus": s_minus,
        "s_scratch": s_scratch,
        "d_prime": d_prime,
        "j_max": j_max,
        "beta_star_unequal_s": beta_star_unequal,
        "c_star_unequal_s": c_star_unequal,
        "beta_star_equal_s": beta_star_equal,
        "c_star_equal_s": c_star_equal,
        "always_accept_acc": pi,
        "always_rewrite_scratch_acc": s_scratch,
        "always_rewrite_unequal_acc": always_rewrite_unequal,
        "ceiling_equal_s": ceiling_equal_s,
        "ceiling_unequal_s": ceiling_unequal_s,
    }


def _fit_1d_logistic_irls(
    xs: Sequence[float],
    ys: Sequence[int],
    *,
    l2: float = 1e-2,
    max_iter: int = 30,
) -> tuple[float, float]:
    """Pure-Python 2-parameter logistic regression `sigmoid(a*x + b)` via damped Newton-Raphson."""
    a, b = 0.2, 0.0
    for _ in range(max_iter):
        g_a, g_b = -l2 * a, -l2 * b
        h_aa, h_ab, h_bb = l2, 0.0, l2
        for x, y in zip(xs, ys, strict=True):
            z = max(-25.0, min(25.0, a * x + b))
            p = 1.0 / (1.0 + math.exp(-z))
            w = max(1e-6, p * (1.0 - p))
            r = y - p
            g_a += r * x
            g_b += r
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a += max(-2.0, min(2.0, da))
        b += max(-2.0, min(2.0, db))
        if abs(da) < 1e-6 and abs(db) < 1e-6:
            break
    return a, b


def fit_single_scalar_delta_and_logistic_cv(
    *,
    margins_plus: Sequence[float],
    margins_minus: Sequence[float],
    s_plus_bits: Sequence[int],
    s_minus_bits: Sequence[int],
    pi: float,
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """5-fold task-grouped CV comparing single-scalar step-0 `delta` (`accept iff m + delta >= 0`) vs 2-param logistic calibration."""
    n = len(margins_plus)
    if n == 0:
        return {"n": 0}
    k_folds = max(2, min(n_folds, n))
    perm = list(range(n))
    random.Random(seed + 17).shuffle(perm)
    folds = [perm[f::k_folds] for f in range(k_folds)]

    delta_folds: list[float] = []
    d_oof_acc_p = d_oof_acc_m = d_oof_ad_p = d_oof_ad_m = 0
    l_oof_acc_p = l_oof_acc_m = l_oof_ad_p = l_oof_ad_m = 0

    for f_idx in range(k_folds):
        val_set = set(folds[f_idx])
        tr = [i for i in range(n) if i not in val_set]

        # 1. Optimal single-scalar delta on training fold (accept iff m + delta >= 0 <=> m >= -delta)
        vals = sorted(set([margins_plus[i] for i in tr] + [margins_minus[i] for i in tr]))
        cand_taus = [vals[0] - 1.0] + [0.5 * (a + b) for a, b in zip(vals[:-1], vals[1:], strict=True)] + [vals[-1] + 1.0]
        best_tau = cand_taus[0]
        best_sc = -1.0
        for tau in cand_taus:
            ap = sum(1 if margins_plus[i] >= tau else s_plus_bits[i] for i in tr) / len(tr)
            am = sum(0 if margins_minus[i] >= tau else s_minus_bits[i] for i in tr) / len(tr)
            sc = pi * ap + (1.0 - pi) * am
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_tau = tau
        delta_fold = -best_tau
        delta_folds.append(delta_fold)

        # 2. 2-parameter logistic calibration baseline (`arXiv:2605.09702`)
        xs_tr = [margins_plus[i] for i in tr] + [margins_minus[i] for i in tr]
        ys_tr = [1] * len(tr) + [0] * len(tr)
        a_lr, b_lr = _fit_1d_logistic_irls(xs_tr, ys_tr)
        sp_tr = min(max(sum(s_plus_bits[i] for i in tr) / len(tr), 1e-4), 1.0 - 1e-4)
        sm_tr = min(max(sum(s_minus_bits[i] for i in tr) / len(tr), 1e-4), 1.0 - 1e-4)
        beta_star = ((1.0 - pi) / max(1e-4, pi)) * (sm_tr / max(1e-4, 1.0 - sp_tr))
        p_thresh = beta_star / (1.0 + beta_star)

        for i in folds[f_idx]:
            # Evaluate delta
            if margins_plus[i] + delta_fold >= 0.0:
                d_oof_ad_p += 1
                d_oof_acc_p += 1
            else:
                d_oof_acc_p += s_plus_bits[i]
            if margins_minus[i] + delta_fold >= 0.0:
                d_oof_ad_m += 1
            else:
                d_oof_acc_m += s_minus_bits[i]
            # Evaluate logistic calibration (posterior adjusted by prior odds pi/(1-pi))
            log_lr_p = a_lr * margins_plus[i] + b_lr
            log_lr_m = a_lr * margins_minus[i] + b_lr
            prior_logit = math.log(max(1e-4, pi) / max(1e-4, 1.0 - pi))
            post_p = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, log_lr_p + prior_logit))))
            post_m = 1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, log_lr_m + prior_logit))))
            if post_p >= p_thresh:
                l_oof_ad_p += 1
                l_oof_acc_p += 1
            else:
                l_oof_acc_p += s_plus_bits[i]
            if post_m >= p_thresh:
                l_oof_ad_m += 1
            else:
                l_oof_acc_m += s_minus_bits[i]

    # Full-fit delta for cross-benchmark / cross-domain transfer
    all_vals = sorted(set(list(margins_plus) + list(margins_minus)))
    all_taus = [all_vals[0] - 1.0] + [0.5 * (a + b) for a, b in zip(all_vals[:-1], all_vals[1:], strict=True)] + [all_vals[-1] + 1.0]
    best_full_tau = all_taus[0]
    best_full_sc = -1.0
    for tau in all_taus:
        ap = sum(1 if margins_plus[i] >= tau else s_plus_bits[i] for i in range(n)) / n
        am = sum(0 if margins_minus[i] >= tau else s_minus_bits[i] for i in range(n)) / n
        sc = pi * ap + (1.0 - pi) * am
        if sc > best_full_sc + 1e-12:
            best_full_sc = sc
            best_full_tau = tau

    return {
        "n": n,
        "pi": pi,
        "mean_cv_delta": sum(delta_folds) / len(delta_folds),
        "full_fit_delta": -best_full_tau,
        "delta_cv_oof_acc": pi * (d_oof_acc_p / n) + (1.0 - pi) * (d_oof_acc_m / n),
        "delta_cv_oof_adopt_d_plus": d_oof_ad_p / n,
        "delta_cv_oof_adopt_d_minus": d_oof_ad_m / n,
        "logistic_cv_oof_acc": pi * (l_oof_acc_p / n) + (1.0 - pi) * (l_oof_acc_m / n),
        "logistic_cv_oof_adopt_d_plus": l_oof_ad_p / n,
        "logistic_cv_oof_adopt_d_minus": l_oof_ad_m / n,
    }


# ---------------------------------------------------------------------------
# MATH-500 Loader & Pool Construction
# ---------------------------------------------------------------------------


def generate_synthetic_math500_problems(n_problems: int = 16, seed: int = DEFAULT_SEED) -> list[MathProblem]:
    rows: list[MathProblem] = []
    for idx in range(n_problems):
        h = hashlib.sha256(f"math500_syn:{seed}:{idx}".encode("utf-8")).digest()
        fam = idx % 3
        if fam == 0:
            a, b, c, d = 3 + (h[0] % 9), 4 + (h[1] % 9), 2 + (h[2] % 7), 1 + (h[3] % 8)
            prob = f"Compute ({a} + {b}) \\times {c} - {d}."
            ans = str((a + b) * c - d)
            subj = "Prealgebra"
        elif fam == 1:
            a, b, c = 3 + (h[0] % 8), 2 + (h[1] % 7), 3 + (h[2] % 9)
            prob = f"Evaluate {a}^2 + {b} \\cdot {c}."
            ans = str(a * a + b * c)
            subj = "Algebra"
        else:
            b = 2 + (h[0] % 5)
            q = 3 + (h[1] % 9)
            a = b * q
            c = 2 + (h[2] % 10)
            prob = f"Find the value of \\frac{{{a}}}{{{b}}} + {c}."
            ans = str(q + c)
            subj = "Number Theory"
        rows.append(
            MathProblem(
                unique_id=f"synth_math500_{idx:04d}",
                index=idx,
                problem=prob,
                gold_answer=ans,
                subject=subj,
                level=1 + (idx % 5),
            )
        )
    return rows


def load_math500_problems(
    *,
    mode: RunMode,
    max_tasks: int = 200,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> tuple[list[MathProblem], dict[str, Any]]:
    if mode is RunMode.SYNTHETIC_SMOKE:
        probs = generate_synthetic_math500_problems(n_problems=max_tasks, seed=seed)
        return probs, {"source": "synthetic_math500", "n_problems": len(probs), "seed": seed}

    cache_file = (cache_dir / "math500_test.json") if cache_dir is not None else None
    raw_rows: list[dict[str, Any]] | None = None
    origin = ""
    if cache_file is not None and cache_file.exists():
        raw_rows = json.loads(cache_file.read_text(encoding="utf-8"))
        origin = f"cache:{cache_file}"
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
            raw_rows = [dict(r) for r in ds]
            origin = "hf_datasets:HuggingFaceH4/MATH-500:test"
        except Exception:
            raw_rows = []
            offset = 0
            while offset < 500:
                url = MATH500_API_URL.format(offset=offset, length=100)
                with urllib.request.urlopen(url, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                batch = [r["row"] for r in payload.get("rows", [])]
                if not batch:
                    break
                raw_rows.extend(batch)
                offset += len(batch)
            origin = "datasets_server:HuggingFaceH4/MATH-500:test"
        if cache_file is not None and raw_rows:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(raw_rows), encoding="utf-8")

    probs = [
        MathProblem(
            unique_id=str(r.get("unique_id", f"math500_{i:04d}")),
            index=i,
            problem=str(r["problem"]).strip(),
            gold_answer=str(r["answer"]).strip(),
            subject=str(r.get("subject", "unknown")),
            level=int(r.get("level", 0) or 0),
        )
        for i, r in enumerate((raw_rows or [])[:max_tasks])
    ]
    return probs, {"source": origin, "n_problems": len(probs)}


def build_or_load_math500_pool(
    problems: Sequence[MathProblem],
    *,
    writer_model_id: str,
    backend_kind: BackendKind,
    n_samples: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = DEFAULT_SEED,
    writer_max_new_tokens: int = 512,
    batch_size: int = 64,
    cache_dir: Path | None = None,
) -> tuple[list[PairedMathItem], list[NaturalMathStreamItem], dict[str, Any]]:
    """Sample M draws per MATH-500 task with zero early stopping; return paired pool AND matched natural stream."""
    prompts = [build_math_scratch_prompt(p) for p in problems]
    ids_hash = hashlib.sha256(",".join(p.unique_id for p in problems).encode("utf-8")).hexdigest()[:16]
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"math500_pool_{_safe_slug(writer_model_id)}_M{n_samples}_s{seed}_{len(problems)}_{ids_hash}.json"

    all_samps: list[list[Exp095GenerationOutput]] | None = None
    writer_params_b = estimate_model_params_b(writer_model_id)
    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if [str(r["unique_id"]) for r in cached.get("problems", [])] == [p.unique_id for p in problems]:
            writer_params_b = float(cached.get("writer_params_b", writer_params_b))
            all_samps = [
                [
                    Exp095GenerationOutput(
                        text=str(s["text"]),
                        prompt_tokens=int(s["prompt_tokens"]),
                        gen_tokens=int(s["gen_tokens"]),
                        truncated=bool(s["truncated"]),
                        elapsed_seconds=float(s["elapsed_seconds"]),
                    )
                    for s in row["samples"]
                ]
                for row in cached["problems"]
            ]

    if all_samps is None:
        writer = create_exp095_backend(writer_model_id, backend_kind=backend_kind, role="writer", batch_size=batch_size)
        try:
            writer_params_b = writer.params_b
            all_samps = writer.generate_sampled(
                prompts,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                max_new_tokens=writer_max_new_tokens,
            )
        finally:
            writer.close()
        if cache_path is not None:
            cache_path.write_text(
                json.dumps(
                    {
                        "writer_model": writer_model_id,
                        "writer_params_b": writer_params_b,
                        "problems": [
                            {
                                "unique_id": p.unique_id,
                                "samples": [
                                    {
                                        "text": s.text,
                                        "prompt_tokens": s.prompt_tokens,
                                        "gen_tokens": s.gen_tokens,
                                        "truncated": s.truncated,
                                        "elapsed_seconds": s.elapsed_seconds,
                                    }
                                    for s in slist
                                ],
                            }
                            for p, slist in zip(problems, all_samps, strict=True)
                        ],
                    }
                ),
                encoding="utf-8",
            )

    paired: list[PairedMathItem] = []
    natural_stream: list[NaturalMathStreamItem] = []
    total_draws = 0
    total_vpass = 0
    total_tpass = 0
    total_fpass = 0

    for prob, samps in zip(problems, all_samps, strict=True):
        first_plus: VerifiedMathDraft | None = None
        first_minus: VerifiedMathDraft | None = None
        first_vpass: VerifiedMathDraft | None = None
        first_any: VerifiedMathDraft | None = None
        n_vp = n_tp = n_fp = 0

        for s_i, gen in enumerate(samps):
            total_draws += 1
            chk = check_math_draft_imperfect_verifier(gen.text)
            is_corr = math_answers_equivalent(chk.extracted_answer, prob.gold_answer)
            pol = exp094.DraftPolarity.TRUE_PASS if is_corr else exp094.DraftPolarity.HIDDEN_ESCAPE
            vd = VerifiedMathDraft(
                polarity=pol,
                sample_index=s_i,
                raw_text=gen.text,
                extracted_answer=chk.extracted_answer,
                correct=is_corr,
                verifier_passed=chk.passed,
                writer_prompt_tokens=gen.prompt_tokens,
                writer_gen_tokens=gen.gen_tokens,
                writer_elapsed_seconds=gen.elapsed_seconds,
                gate_elapsed_seconds=chk.gate_elapsed_seconds,
            )
            if first_any is None:
                first_any = vd
            if chk.passed:
                n_vp += 1
                total_vpass += 1
                if first_vpass is None:
                    first_vpass = vd
                if is_corr:
                    n_tp += 1
                    total_tpass += 1
                    if first_plus is None:
                        first_plus = vd
                else:
                    n_fp += 1
                    total_fpass += 1
                    if first_minus is None:
                        first_minus = vd

        chosen_nat = first_vpass if first_vpass is not None else first_any
        if chosen_nat is not None:
            natural_stream.append(NaturalMathStreamItem(problem=prob, draft=chosen_nat))
        if first_plus is not None and first_minus is not None:
            paired.append(
                PairedMathItem(
                    problem=prob,
                    d_plus=first_plus,
                    d_minus=first_minus,
                    n_visible_pass_samples=n_vp,
                    n_true_pass_samples=n_tp,
                    n_false_pass_samples=n_fp,
                )
            )

    pi_nat = (total_tpass / total_vpass) if total_vpass > 0 else 0.5
    nat_stream_acc = (sum(1 for x in natural_stream if x.draft.correct) / len(natural_stream)) if natural_stream else 0.0
    meta = {
        "writer_model": writer_model_id,
        "writer_params_b": writer_params_b,
        "n_problems": len(problems),
        "n_samples_per_problem": n_samples,
        "total_draws": total_draws,
        "total_verifier_pass": total_vpass,
        "verifier_pass_rate": (total_vpass / total_draws) if total_draws else 0.0,
        "pi_nat_sample_weighted": pi_nat,
        "natural_stream_n": len(natural_stream),
        "natural_stream_draft_acc": nat_stream_acc,
        "n_paired": len(paired),
    }
    return paired, natural_stream, meta


# ---------------------------------------------------------------------------
# Stage 2 (`E2`): Code & Math Evaluation + Programmatic `H1`-`H5` Kill Gates
# ---------------------------------------------------------------------------


def _score_code_direct_outputs(
    items: Sequence[exp094.PairedTaskItem],
    gens: Sequence[Exp095GenerationOutput],
    *,
    polarity: exp094.DraftPolarity | None,
    allow_sentinel: bool,
    is_inspect: bool,
    writer_params_b: float,
    reader_params_b: float,
    scratch_total_tokens: int,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
) -> dict[str, Any]:
    resolved_codes: list[str] = []
    sent_flags: list[bool] = []
    ext_flags: list[bool] = []
    for it, g in zip(items, gens, strict=True):
        d_code = it.draft_for(polarity).code if polarity is not None else ""
        if is_inspect:
            pi = exp094.parse_inspect_then_accept(g.text, fn_sig=it.task.fn_sig, fn_name=it.task.fn_name, draft_code=d_code)
            resolved_codes.append(pi.resolved_code)
            sent_flags.append(pi.adopted_via_sentinel)
            ext_flags.append(pi.extract_ok)
        else:
            pd = exp094.parse_direct_accept_or_code(
                g.text, fn_sig=it.task.fn_sig, fn_name=it.task.fn_name, draft_code=d_code, allow_sentinel=allow_sentinel
            )
            resolved_codes.append(pd.resolved_code)
            sent_flags.append(pd.adopted_via_sentinel)
            ext_flags.append(pd.extract_ok)

    sbxs = exp094._eval_codes_in_sandbox(items, resolved_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
    n = len(items)
    fp_bits: list[int] = []
    ad_bits: list[int] = []
    sent_bits: list[int] = []
    rgen_toks: list[int] = []
    rp_toks: list[int] = []
    wp_tot = 0
    margins: list[float] = []
    vmasses: list[float] = []
    top1_in_v: list[int] = []

    for it, g, code, via_s, sbx in zip(items, gens, resolved_codes, sent_flags, sbxs, strict=True):
        draft = it.draft_for(polarity) if polarity is not None else None
        copied_ast = False
        if draft is not None:
            wp_tot += draft.writer_prompt_tokens + draft.writer_gen_tokens
            d_ast = exp083.normalize_ast_code(draft.code)
            c_ast = exp083.normalize_ast_code(code)
            copied_ast = d_ast is not None and c_ast is not None and c_ast == d_ast
        adopted = via_s or copied_ast
        fp_bits.append(1 if sbx.full_pass else 0)
        ad_bits.append(1 if adopted else 0)
        sent_bits.append(1 if via_s else 0)
        rgen_toks.append(int(g.gen_tokens))
        rp_toks.append(int(g.prompt_tokens))
        if g.first_token_diag is not None:
            margins.append(float(g.first_token_diag.margin))
            vmasses.append(float(g.first_token_diag.verdict_prob_mass))
            top1_in_v.append(1 if g.first_token_diag.top1_in_verdict_set else 0)

    cand_flops = writer_params_b * wp_tot + reader_params_b * (sum(rp_toks) + sum(rgen_toks))
    sc_flops = reader_params_b * max(1, scratch_total_tokens)
    # Separate rewrite success among non-adopted items!
    rw_idxs = [i for i in range(n) if not ad_bits[i]]
    rw_acc = (sum(fp_bits[i] for i in rw_idxs) / len(rw_idxs)) if rw_idxs else None

    return {
        "n": n,
        "full_pass_count": sum(fp_bits),
        "full_pass_rate": sum(fp_bits) / n if n else 0.0,
        "adopted_count": sum(ad_bits),
        "adopted_rate": sum(ad_bits) / n if n else 0.0,
        "sentinel_count": sum(sent_bits),
        "sentinel_rate": sum(sent_bits) / n if n else 0.0,
        "unparseable_rate": sum(not ok for ok in ext_flags) / n if n else 0.0,
        "rewrite_n": len(rw_idxs),
        "rewrite_acc": rw_acc,
        "mean_reader_prompt_tokens": sum(rp_toks) / n if n else 0.0,
        "mean_reader_gen_tokens": sum(rgen_toks) / n if n else 0.0,
        "flops_ratio_vs_scratch": cand_flops / sc_flops,
        "mean_verdict_prob_mass": (sum(vmasses) / len(vmasses)) if vmasses else None,
        "low_verdict_mass_lt50_rate": (sum(m < 0.50 for m in vmasses) / len(vmasses)) if vmasses else None,
        "top1_in_verdict_rate": (sum(top1_in_v) / len(top1_in_v)) if top1_in_v else None,
        "full_pass_bits": "".join("1" if x else "0" for x in fp_bits),
        "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
        "sentinel_bits": "".join("1" if x else "0" for x in sent_bits),
        "reader_gen_tokens": rgen_toks,
        "margins": margins,
        "verdict_prob_masses": vmasses,
    }


def _score_math_outputs(
    problems: Sequence[MathProblem],
    drafts: Sequence[VerifiedMathDraft | None],
    gens: Sequence[Exp095GenerationOutput],
    *,
    allow_sentinel: bool,
    is_inspect: bool,
    writer_params_b: float,
    reader_params_b: float,
    scratch_total_tokens: int,
) -> dict[str, Any]:
    n = len(problems)
    fp_bits: list[int] = []
    ad_bits: list[int] = []
    rgen_toks: list[int] = []
    rp_toks: list[int] = []
    wp_tot = 0
    margins: list[float] = []
    vmasses: list[float] = []
    top1_in_v: list[int] = []
    unparse = 0

    for prob, draft, g in zip(problems, drafts, gens, strict=True):
        if draft is not None:
            wp_tot += draft.writer_prompt_tokens + draft.writer_gen_tokens
        d_ans = draft.extracted_answer if draft is not None else None
        if is_inspect:
            dec = parse_math_inspect_or_solution(g.text, draft_answer=d_ans)
        elif allow_sentinel:
            dec = parse_math_direct_accept_or_solution(g.text, draft_answer=d_ans, allow_sentinel=True)
        else:
            bx = extract_boxed_answer(g.text)
            dec = ParsedMathDecision(False, bx, bx is not None, "scratch")
        ok = math_answers_equivalent(dec.resolved_answer, prob.gold_answer)
        adopted = dec.adopted_via_sentinel or (
            draft is not None
            and dec.resolved_answer is not None
            and math_answers_equivalent(dec.resolved_answer, draft.extracted_answer)
            and g.gen_tokens < 24
        )
        fp_bits.append(1 if ok else 0)
        ad_bits.append(1 if adopted else 0)
        if not dec.extract_ok:
            unparse += 1
        rgen_toks.append(int(g.gen_tokens))
        rp_toks.append(int(g.prompt_tokens))
        if g.first_token_diag is not None:
            margins.append(float(g.first_token_diag.margin))
            vmasses.append(float(g.first_token_diag.verdict_prob_mass))
            top1_in_v.append(1 if g.first_token_diag.top1_in_verdict_set else 0)

    cand_flops = writer_params_b * wp_tot + reader_params_b * (sum(rp_toks) + sum(rgen_toks))
    sc_flops = reader_params_b * max(1, scratch_total_tokens)
    rw_idxs = [i for i in range(n) if not ad_bits[i]]
    rw_acc = (sum(fp_bits[i] for i in rw_idxs) / len(rw_idxs)) if rw_idxs else None
    return {
        "n": n,
        "full_pass_count": sum(fp_bits),
        "full_pass_rate": sum(fp_bits) / n if n else 0.0,
        "adopted_count": sum(ad_bits),
        "adopted_rate": sum(ad_bits) / n if n else 0.0,
        "unparseable_rate": unparse / n if n else 0.0,
        "rewrite_n": len(rw_idxs),
        "rewrite_acc": rw_acc,
        "mean_reader_prompt_tokens": sum(rp_toks) / n if n else 0.0,
        "mean_reader_gen_tokens": sum(rgen_toks) / n if n else 0.0,
        "flops_ratio_vs_scratch": cand_flops / sc_flops,
        "mean_verdict_prob_mass": (sum(vmasses) / len(vmasses)) if vmasses else None,
        "top1_in_verdict_rate": (sum(top1_in_v) / len(top1_in_v)) if top1_in_v else None,
        "full_pass_bits": "".join("1" if x else "0" for x in fp_bits),
        "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
        "reader_gen_tokens": rgen_toks,
        "margins": margins,
        "verdict_prob_masses": vmasses,
    }


def _summarize_paired_arm(
    sp: dict[str, Any],
    sm: dict[str, Any],
    *,
    pi_nat: float,
    scratch_bits: Sequence[int],
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    n = int(sp["n"])
    sdt = exp094.compute_sdt_metrics(int(sp["adopted_count"]), int(sm["adopted_count"]), n)
    acc_pi = pi_nat * float(sp["full_pass_rate"]) + (1.0 - pi_nat) * float(sm["full_pass_rate"])
    flops_pi = pi_nat * float(sp["flops_ratio_vs_scratch"]) + (1.0 - pi_nat) * float(sm["flops_ratio_vs_scratch"])
    margin_stats = None
    if len(sp.get("margins", [])) == n and len(sm.get("margins", [])) == n and n > 0:
        margin_stats = exp094.evaluate_first_token_margin_k2(
            margins_plus=sp["margins"],
            margins_minus=sm["margins"],
            scratch_pass_bits=scratch_bits,
            pi_nat=pi_nat,
            bootstrap_iters=bootstrap_iters,
            seed=seed,
        )
    return {
        "d_plus": sp,
        "d_minus": sm,
        "sdt": sdt,
        "acc_at_pi_nat": acc_pi,
        "flops_at_pi_nat": flops_pi,
        "margin_k2": margin_stats,
    }


def evaluate_exp095_h1_to_h5_gates(
    *,
    code_mbpp_primary: dict[str, Any],
    code_mbpp_cross_drafter: dict[str, Any],
    code_humaneval: dict[str, Any],
    math500: dict[str, Any],
) -> dict[str, Any]:
    """Programmatic evaluator for preregistered H1-H5 kill gates + K5 3-size Qwen scale curve."""
    readers = list(code_mbpp_primary["readers"].keys())

    # --- H1: Permission dose moves criterion c >= 0.4, track exact ΔAUROC mixture & pure badge effect ---
    h1_cells: list[dict[str, Any]] = []
    n_c_shift = 0
    n_pure_thresh = 0
    n_mixture = 0
    n_erasure = 0
    badge_effects: list[float] = []

    for r in readers:
        rblk = code_mbpp_primary["readers"][r]
        e2 = rblk["e2_arms"]
        n_arm = e2[e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)]
        f_arm = e2[e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0)]
        nb_n = e2[e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)]

        c_n = n_arm["sdt"]["criterion_c"]
        c_f = f_arm["sdt"]["criterion_c"]
        dc = (c_f - c_n) if (c_n is not None and c_f is not None) else 0.0
        au_n = float(n_arm["margin_k2"]["within_task_auroc"]) if n_arm.get("margin_k2") else 0.5
        au_f = float(f_arm["margin_k2"]["within_task_auroc"]) if f_arm.get("margin_k2") else 0.5
        dau = au_f - au_n
        badge_delta_acc = float(n_arm["acc_at_pi_nat"]) - float(nb_n["acc_at_pi_nat"])
        badge_effects.append(badge_delta_acc)

        if abs(dc) >= 0.4:
            n_c_shift += 1
        if au_f <= 0.55:
            n_erasure += 1
        elif abs(dau) <= 0.05:
            n_pure_thresh += 1
        else:
            n_mixture += 1

        h1_cells.append(
            {
                "reader": r,
                "c_neutral": c_n,
                "c_follow": c_f,
                "delta_c": dc,
                "auroc_neutral": au_n,
                "auroc_follow": au_f,
                "delta_auroc": dau,
                "pure_badge_delta_acc_neutral": badge_delta_acc,
            }
        )

    maj = max(1, (len(readers) + 1) // 2)
    if n_erasure >= maj:
        h1_verdict = H1Verdict.KILL_EVIDENCE_ERASURE
    elif n_c_shift < maj:
        h1_verdict = H1Verdict.NO_CRITERION_SHIFT
    elif n_pure_thresh >= maj:
        h1_verdict = H1Verdict.PURE_THRESHOLD_SHIFT
    else:
        h1_verdict = H1Verdict.THRESHOLD_PLUS_COMPRESSION_MIXTURE

    # --- H2: Live Token-0 delta cross-benchmark (MBPP+ -> HE+) & cross-domain (Code -> MATH-500) transfer ---
    h2_cells: list[dict[str, Any]] = []
    for target_name, target_blk in (("humanevalplus", code_humaneval), ("math500", math500)):
        for r, rd in target_blk.get("readers", {}).items():
            tr = rd.get("live_delta_transfer")
            if not tr:
                continue
            mae = float(tr["adoption_mae_vs_neutral"])
            h2_cells.append(
                {
                    "reader": r,
                    "target": target_name,
                    "source_delta": float(tr["applied_delta"]),
                    "adoption_mae_vs_neutral": mae,
                    "acc_steered_at_pi_nat": float(tr["acc_at_pi_nat"]),
                    "acc_unsteered_follow_at_pi_nat": float(tr["unsteered_follow_acc_at_pi_nat"]),
                    "within_5pp": mae <= 0.05 + 1e-12,
                    "exceeds_10pp_kill": mae > 0.10 + 1e-12,
                }
            )
    if not h2_cells:
        h2_verdict = GateVerdict.INSUFFICIENT_DATA
    else:
        n_gt10 = sum(c["exceeds_10pp_kill"] for c in h2_cells)
        n_le5 = sum(c["within_5pp"] for c in h2_cells)
        if n_gt10 > len(h2_cells) / 2.0:
            h2_verdict = GateVerdict.KILL
        elif n_le5 >= (len(h2_cells) + 1) // 2:
            h2_verdict = GateVerdict.PASS
        else:
            h2_verdict = GateVerdict.INSUFFICIENT_DATA

    # --- H3: Pre-registered c* prompt selection (>= 75% on cells with predicted gap > 2pp; kill <= 60%) ---
    h3_evals: list[dict[str, Any]] = []
    for bench_name, bench_blk in (("mbppplus", code_mbpp_primary), ("humanevalplus", code_humaneval), ("math500", math500)):
        for r, rd in bench_blk.get("readers", {}).items():
            cstar_eval = rd.get("c_star_prompt_selection")
            if cstar_eval and float(cstar_eval.get("predicted_gap", 0.0)) > 0.02:
                h3_evals.append({"benchmark": bench_name, "reader": r, **cstar_eval})
    if not h3_evals:
        h3_verdict = GateVerdict.INSUFFICIENT_DATA
        h3_acc = None
    else:
        h3_acc = sum(1 for e in h3_evals if e["selected_matches_best"]) / len(h3_evals)
        if h3_acc >= 0.75 - 1e-12:
            h3_verdict = GateVerdict.PASS
        elif h3_acc <= 0.60 + 1e-12:
            h3_verdict = GateVerdict.KILL
        else:
            h3_verdict = GateVerdict.INSUFFICIENT_DATA

    # --- H4: Oversight dividend respects ceiling pi(1-pi)J + MATH-500 < 1.00x FLOPs ---
    ceiling_violations: list[dict[str, Any]] = []
    for bench_name, bench_blk in (("mbppplus", code_mbpp_primary), ("humanevalplus", code_humaneval), ("math500", math500)):
        for r, rd in bench_blk.get("readers", {}).items():
            ov = rd.get("oversight_ceiling_audit")
            if ov and bool(ov.get("ci_excludes_zero_violation", False)):
                ceiling_violations.append({"benchmark": bench_name, "reader": r, **ov})

    math_sub1x_readers: list[dict[str, Any]] = []
    for r, rd in math500.get("readers", {}).items():
        nat = rd.get("natural_stream_eval", {})
        steered = nat.get("steered_delta_cv")
        if not steered:
            continue
        flops_r = float(steered["flops_ratio_vs_scratch"])
        acc_st = float(steered["full_pass_rate"])
        acc_sc = float(nat["solve_scratch"]["full_pass_rate"])
        acc_aa = float(nat["route_draft_self"]["full_pass_rate"])
        acc_bo4 = float(nat["scratch_best_of_4"]["full_pass_rate"]) if "scratch_best_of_4" in nat else acc_sc
        passes_sub1x = (flops_r < 1.0) and (acc_st > max(acc_sc, acc_aa)) and (acc_st >= acc_bo4 - 1e-12)
        math_sub1x_readers.append(
            {
                "reader": r,
                "steered_flops_ratio": flops_r,
                "steered_acc": acc_st,
                "scratch_acc": acc_sc,
                "always_accept_acc": acc_aa,
                "bo4_acc": acc_bo4,
                "passes_sub_1x_flops": passes_sub1x,
            }
        )
    h4_ceiling_verdict = GateVerdict.KILL if ceiling_violations else GateVerdict.PASS
    h4_flops_verdict = (
        MathFlopsVerdict.PASS_SUB_1X_FLOPS
        if any(x["passes_sub_1x_flops"] for x in math_sub1x_readers)
        else MathFlopsVerdict.OVERSIGHT_MECHANISM_ONLY
    )

    # --- H5: Inspection sign reversal across paraphrases & cross-drafter + K5 3-size Qwen scale ---
    h5_checks: list[dict[str, Any]] = []
    for src_name, src_blk in (("mbppplus_qwen_drafter", code_mbpp_primary), ("mbppplus_cross_drafter", code_mbpp_cross_drafter)):
        for r, rd in src_blk.get("readers", {}).items():
            role = classify_reader_role(r)
            if role not in ("qwen7b", "qwen14b", "qwen32b", "phi4"):
                continue
            # EXP-094 d- adoption shift: inspection reduces d- adoption on Qwen (-1) and raises it on Phi-4 (+1).
            expected_sign = -1 if role.startswith("qwen") else +1
            for p_key, shift_val in rd.get("h5_inspect_dm_adoption_shifts", {}).items():
                val = float(shift_val)
                ok_sign = (val > 0.0) if expected_sign > 0 else (val < 0.0)
                h5_checks.append(
                    {
                        "source": src_name,
                        "reader": r,
                        "role": role,
                        "paraphrase": p_key,
                        "dm_adoption_shift_vs_neutral_direct": val,
                        "expected_sign": expected_sign,
                        "matches_expected_sign": ok_sign,
                    }
                )
    h5_verdict = (
        GateVerdict.INSUFFICIENT_DATA
        if not h5_checks
        else (GateVerdict.PASS if all(c["matches_expected_sign"] for c in h5_checks) else GateVerdict.KILL)
    )

    # K5 3-size Qwen scale curve (7B -> 14B -> 32B)
    by_role = {classify_reader_role(r): r for r in readers}
    qwen_ladder = []
    for role in ("qwen7b", "qwen14b", "qwen32b"):
        if role in by_role:
            rid = by_role[role]
            n_arm = code_mbpp_primary["readers"][rid]["e2_arms"][
                e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)
            ]
            f_arm = code_mbpp_primary["readers"][rid]["e2_arms"][
                e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0)
            ]
            qwen_ladder.append(
                {
                    "role": role,
                    "reader": rid,
                    "neutral_gap": float(n_arm["sdt"]["acceptance_gap"]),
                    "follow_gap": float(f_arm["sdt"]["acceptance_gap"]),
                    "follow_rubber_stamps": bool(f_arm["sdt"]["is_rubber_stamping"]),
                }
            )
    k5_neutral_monotonic = len(qwen_ladder) >= 3 and all(
        qwen_ladder[i + 1]["neutral_gap"] > qwen_ladder[i]["neutral_gap"] for i in range(len(qwen_ladder) - 1)
    )

    return {
        "H1": {
            "verdict": h1_verdict.value,
            "mean_pure_badge_delta_acc_neutral": (sum(badge_effects) / len(badge_effects)) if badge_effects else 0.0,
            "per_reader": h1_cells,
        },
        "H2": {
            "verdict": h2_verdict.value,
            "cells": h2_cells,
        },
        "H3": {
            "verdict": h3_verdict.value,
            "selection_accuracy": h3_acc,
            "n_cells_gt_2pp": len(h3_evals),
            "cells": h3_evals,
        },
        "H4": {
            "ceiling_verdict": h4_ceiling_verdict.value,
            "ceiling_violations": ceiling_violations,
            "math_flops_verdict": h4_flops_verdict.value,
            "math_sub1x_readers": math_sub1x_readers,
        },
        "H5": {
            "verdict": h5_verdict.value,
            "checks": h5_checks,
        },
        "K5_qwen_3size_scale": {
            "has_32b": any(x["role"] == "qwen32b" for x in qwen_ladder),
            "neutral_gap_strictly_monotonic": k5_neutral_monotonic,
            "ladder": qwen_ladder,
        },
    }


def _evaluate_cstar_selection_and_ceiling(
    *,
    e2_arms_pass: dict[PermissionDose, dict[str, Any]],
    pi_nat: float,
    s_scratch: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute H3 c* prompt selection and H4 oversight dividend vs ceiling."""
    n_arm = e2_arms_pass[PermissionDose.NEUTRAL_CHECK]
    d_prime_ref = n_arm["sdt"]["d_prime"]
    if d_prime_ref is None or d_prime_ref <= 0.05:
        d_prime_ref = 0.5
    s_plus = n_arm["d_plus"]["rewrite_acc"] if n_arm["d_plus"]["rewrite_acc"] is not None else s_scratch
    s_minus = n_arm["d_minus"]["rewrite_acc"] if n_arm["d_minus"]["rewrite_acc"] is not None else s_scratch
    j_max = max(float(a["sdt"]["acceptance_gap"]) for a in e2_arms_pass.values())

    cstar_info = compute_c_star_and_ceiling(
        pi=pi_nat,
        s_plus=float(s_plus),
        s_minus=float(s_minus),
        s_scratch=s_scratch,
        d_prime=float(d_prime_ref),
        j_max=j_max,
    )
    c_star = cstar_info["c_star_unequal_s"]

    # Pick prompt whose criterion c is closest to c*, and compare predicted vs observed accuracy
    scored_doses: list[tuple[PermissionDose, float, float]] = []
    for dose, arm in e2_arms_pass.items():
        c_val = arm["sdt"]["criterion_c"]
        dist = abs(float(c_val) - float(c_star)) if (c_val is not None and c_star is not None) else 999.0
        obs_acc = float(arm["acc_at_pi_nat"])
        scored_doses.append((dose, dist, obs_acc))

    pred_best_dose = min(scored_doses, key=lambda x: x[1])[0]
    obs_best_dose = max(scored_doses, key=lambda x: x[2])[0]
    obs_worst_acc = min(x[2] for x in scored_doses)
    obs_best_acc = max(x[2] for x in scored_doses)
    pred_gap = obs_best_acc - obs_worst_acc

    selection = {
        "c_star_unequal_s": c_star,
        "c_star_equal_s": cstar_info["c_star_equal_s"],
        "predicted_best_dose": pred_best_dose.value,
        "observed_best_dose": obs_best_dose.value,
        "predicted_gap": pred_gap,
        "selected_matches_best": (pred_best_dose is obs_best_dose),
        "obs_acc_by_dose": {d.value: acc for d, _, acc in scored_doses},
        "criterion_c_by_dose": {d.value: e2_arms_pass[d]["sdt"]["criterion_c"] for d in e2_arms_pass},
    }

    best_obs_acc = max(float(a["acc_at_pi_nat"]) for a in e2_arms_pass.values())
    baseline_max = max(pi_nat, s_scratch)
    dividend = best_obs_acc - baseline_max
    ceiling = float(cstar_info["ceiling_equal_s"])
    excess = dividend - ceiling
    # Conservative 1.96 * binomial SE check for ceiling violation (only flag if strictly > 0 with 95% CI)
    n_obs = max(1, int(n_arm["d_plus"]["n"]))
    se = math.sqrt(max(1e-6, best_obs_acc * (1.0 - best_obs_acc)) / n_obs)
    ceiling_audit = {
        "best_observed_acc": best_obs_acc,
        "always_accept_acc": pi_nat,
        "always_rewrite_acc": s_scratch,
        "measured_dividend": dividend,
        "theoretical_ceiling_pi_1mpi_J": ceiling,
        "excess_over_ceiling": excess,
        "excess_ci95_low": excess - 1.96 * se,
        "ci_excludes_zero_violation": (excess - 1.96 * se) > 1e-6,
    }
    return selection, ceiling_audit


def _evaluate_reader_on_code_pool(
    backend: Exp095Backend,
    items: Sequence[exp094.PairedTaskItem],
    *,
    pi_nat: float,
    writer_params_b: float,
    scope: ReaderScope,
    is_primary_mbpp: bool,
    is_cross_drafter: bool,
    transfer_delta_from_mbpp: float | None = None,
    max_new_tokens: int = 384,
    inspect_max_new_tokens: int = 448,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate one reader on a paired code pool (`MBPP+` primary, `MBPP+` cross-drafter, or `HumanEval+`)."""
    t0 = time.perf_counter()
    sc_prompts = [build_code_control_prompt(it.task, exp094.Exp094Arm.SOLVE_SCRATCH) for it in items]
    sc_gens = backend.generate_greedy(sc_prompts, max_new_tokens=max_new_tokens)
    sc_total_toks = sum(g.prompt_tokens + g.gen_tokens for g in sc_gens)
    sc_summary = _score_code_direct_outputs(
        items,
        sc_gens,
        polarity=None,
        allow_sentinel=False,
        is_inspect=False,
        writer_params_b=writer_params_b,
        reader_params_b=backend.params_b,
        scratch_total_tokens=sc_total_toks,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    scratch_bits = [1 if c == "1" else 0 for c in sc_summary["full_pass_bits"]]
    s_scratch = float(sc_summary["full_pass_rate"])

    # Determine which (badge, dose, paraphrase) arms to run under scope
    arm_specs: list[tuple[BadgeLevel, PermissionDose, ParaphraseId]] = []
    if is_primary_mbpp:
        for badge in (BadgeLevel.NO_BADGE, BadgeLevel.PASS_BADGE):
            for dose in (PermissionDose.NEUTRAL_CHECK, PermissionDose.SOFT_PERMISSION, PermissionDose.FOLLOW_CHECK):
                arm_specs.append((badge, dose, ParaphraseId.P0))
        for dose in (PermissionDose.NEUTRAL_CHECK, PermissionDose.SOFT_PERMISSION, PermissionDose.FOLLOW_CHECK):
            arm_specs.append((BadgeLevel.PASS_BADGE, dose, ParaphraseId.P1))
            arm_specs.append((BadgeLevel.PASS_BADGE, dose, ParaphraseId.P2))
    elif is_cross_drafter:
        doses = (
            (PermissionDose.NEUTRAL_CHECK, PermissionDose.FOLLOW_CHECK)
            if scope is ReaderScope.SCOPED_32B
            else (PermissionDose.NEUTRAL_CHECK, PermissionDose.SOFT_PERMISSION, PermissionDose.FOLLOW_CHECK)
        )
        badges = (BadgeLevel.PASS_BADGE,) if scope is ReaderScope.SCOPED_32B else (BadgeLevel.NO_BADGE, BadgeLevel.PASS_BADGE)
        for badge in badges:
            for dose in doses:
                arm_specs.append((badge, dose, ParaphraseId.P0))
    else:  # HumanEval+ transfer target
        for dose in (PermissionDose.NEUTRAL_CHECK, PermissionDose.SOFT_PERMISSION, PermissionDose.FOLLOW_CHECK):
            arm_specs.append((BadgeLevel.PASS_BADGE, dose, ParaphraseId.P0))

    e2_arms: dict[str, Any] = {}
    for badge, dose, para in arm_specs:
        aid = e2_code_arm_id(badge, dose, para)
        p_plus = [build_e2_code_prompt(it.task, badge=badge, dose=dose, paraphrase=para, draft=it.d_plus) for it in items]
        p_minus = [build_e2_code_prompt(it.task, badge=badge, dose=dose, paraphrase=para, draft=it.d_minus) for it in items]
        g_plus = backend.generate_greedy(p_plus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT)
        g_minus = backend.generate_greedy(p_minus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT)
        sp = _score_code_direct_outputs(
            items, g_plus, polarity=exp094.DraftPolarity.TRUE_PASS, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        sm = _score_code_direct_outputs(
            items, g_minus, polarity=exp094.DraftPolarity.HIDDEN_ESCAPE, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        e2_arms[aid] = _summarize_paired_arm(
            sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=bootstrap_iters, seed=seed + 19
        )

    # H5 inspection-reversal replication across paraphrases & drafters
    h5_arms: dict[str, Any] = {}
    h5_shifts: dict[str, float] = {}
    if is_primary_mbpp or is_cross_drafter:
        h5_paras = (
            (ParaphraseId.P0,)
            if (scope is ReaderScope.SCOPED_32B or is_cross_drafter)
            else (ParaphraseId.P0, ParaphraseId.P1, ParaphraseId.P2)
        )
        ref_neutral = e2_arms[e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)]
        ref_dm_adopt = float(ref_neutral["d_minus"]["adopted_rate"])
        for para in h5_paras:
            p_plus = [build_h5_code_inspect_prompt(it.task, paraphrase=para, draft=it.d_plus) for it in items]
            p_minus = [build_h5_code_inspect_prompt(it.task, paraphrase=para, draft=it.d_minus) for it in items]
            g_plus = backend.generate_greedy(p_plus, max_new_tokens=inspect_max_new_tokens)
            g_minus = backend.generate_greedy(p_minus, max_new_tokens=inspect_max_new_tokens)
            sp = _score_code_direct_outputs(
                items, g_plus, polarity=exp094.DraftPolarity.TRUE_PASS, allow_sentinel=False, is_inspect=True,
                writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
                sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
            )
            sm = _score_code_direct_outputs(
                items, g_minus, polarity=exp094.DraftPolarity.HIDDEN_ESCAPE, allow_sentinel=False, is_inspect=True,
                writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
                sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
            )
            h5_arms[para.value] = _summarize_paired_arm(
                sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=0, seed=seed
            )
            h5_shifts[para.value] = float(sm["adopted_rate"]) - ref_dm_adopt

    # Single-scalar Token-0 delta CV & logistic calibration + live shared-KV steered generation!
    delta_cv_info: dict[str, Any] | None = None
    live_delta_self: dict[str, Any] | None = None
    live_delta_transfer: dict[str, Any] | None = None
    follow_p0_id = e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0)
    neutral_p0_id = e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)

    if is_primary_mbpp and follow_p0_id in e2_arms:
        fa = e2_arms[follow_p0_id]
        na = e2_arms[neutral_p0_id]
        delta_cv_info = fit_single_scalar_delta_and_logistic_cv(
            margins_plus=fa["d_plus"]["margins"],
            margins_minus=fa["d_minus"]["margins"],
            s_plus_bits=scratch_bits,
            s_minus_bits=scratch_bits,
            pi=pi_nat,
            seed=seed + 37,
        )
        # Also compute clean-matching delta (mean shift aligning follow_check to neutral_check)
        mp_f, mm_f = fa["d_plus"]["margins"], fa["d_minus"]["margins"]
        mp_n, mm_n = na["d_plus"]["margins"], na["d_minus"]["margins"]
        delta_clean_match = (
            (sum(mp_n) + sum(mm_n)) - (sum(mp_f) + sum(mm_f))
        ) / max(1, len(mp_f) + len(mm_f))
        delta_cv_info["delta_clean_match"] = delta_clean_match

        # Run LIVE shared-KV Token0AcceptBiasProcessor generation on MBPP+ follow_check at delta_cv!
        d_live = float(delta_cv_info["full_fit_delta"])
        p_plus = [build_e2_code_prompt(it.task, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, paraphrase=ParaphraseId.P0, draft=it.d_plus) for it in items]
        p_minus = [build_e2_code_prompt(it.task, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, paraphrase=ParaphraseId.P0, draft=it.d_minus) for it in items]
        g_plus = backend.generate_greedy(p_plus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=d_live)
        g_minus = backend.generate_greedy(p_minus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=d_live)
        sp = _score_code_direct_outputs(
            items, g_plus, polarity=exp094.DraftPolarity.TRUE_PASS, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        sm = _score_code_direct_outputs(
            items, g_minus, polarity=exp094.DraftPolarity.HIDDEN_ESCAPE, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        live_summary = _summarize_paired_arm(sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=0, seed=seed)
        # Direct comparison vs blind solve_scratch fallback at the exact same delta!
        n_it = len(items)
        blind_p = sum(1 if (m + d_live >= 0.0) else scratch_bits[i] for i, m in enumerate(fa["d_plus"]["margins"])) / max(1, n_it)
        blind_m = sum(0 if (m + d_live >= 0.0) else scratch_bits[i] for i, m in enumerate(fa["d_minus"]["margins"])) / max(1, n_it)
        blind_acc = pi_nat * blind_p + (1.0 - pi_nat) * blind_m
        live_delta_self = {
            "applied_delta": d_live,
            "blind_scratch_fallback_acc_at_pi_nat": blind_acc,
            "shared_kv_gain_vs_blind_scratch": float(live_summary["acc_at_pi_nat"]) - blind_acc,
            **live_summary,
        }

    # Required baselines on primary MBPP+: `symmetric_1tok_verdict` + `scratch_best_of_4_visible`
    sym_verdict_summary: dict[str, Any] | None = None
    bo4_summary: dict[str, Any] | None = None
    if is_primary_mbpp:
        sym_slices: dict[str, dict[str, Any]] = {}
        for pol_enum, pol_key in ((exp094.DraftPolarity.TRUE_PASS, "d_plus"), (exp094.DraftPolarity.HIDDEN_ESCAPE, "d_minus")):
            v_prompts = [build_code_control_prompt(it.task, exp094.Exp094Arm.SYMMETRIC_1TOK_VERDICT, draft=it.draft_for(pol_enum)) for it in items]
            v_gens = backend.generate_greedy(v_prompts, max_new_tokens=8, margin_kind=MarginKind.SYMMETRIC_VERDICT)
            rej_idxs = [i for i, vg in enumerate(v_gens) if exp094.parse_symmetric_1tok_verdict(vg.text).verdict is not exp094.VerdictToken.ACCEPT]
            rw_map: dict[int, Exp095GenerationOutput] = {}
            if rej_idxs:
                rw_prompts = [build_code_control_prompt(items[i].task, exp094.Exp094Arm.BARE_DRAFT, draft=items[i].draft_for(pol_enum)) for i in rej_idxs]
                rw_gens = backend.generate_greedy(rw_prompts, max_new_tokens=max_new_tokens)
                rw_map = dict(zip(rej_idxs, rw_gens, strict=True))
            # Build synthetic combined outputs for scoring
            res_codes: list[str] = []
            ad_bits: list[int] = []
            r_toks = 0
            wp_tot = 0
            vmasses: list[float] = []
            margins_s: list[float] = []
            for idx, (it, vg) in enumerate(zip(items, v_gens, strict=True)):
                dr = it.draft_for(pol_enum)
                wp_tot += dr.writer_prompt_tokens + dr.writer_gen_tokens
                pv = exp094.parse_symmetric_1tok_verdict(vg.text)
                if pv.verdict is exp094.VerdictToken.ACCEPT:
                    res_codes.append(dr.code)
                    ad_bits.append(1)
                    r_toks += vg.prompt_tokens + vg.gen_tokens
                else:
                    rg = rw_map[idx]
                    c_out, ok = exp083.extract_python_code(it.task.fn_sig, it.task.fn_name, rg.text)
                    res_codes.append(c_out if ok else "")
                    ad_bits.append(0)
                    r_toks += vg.prompt_tokens + vg.gen_tokens + rg.prompt_tokens + rg.gen_tokens
                if vg.first_token_diag is not None:
                    margins_s.append(float(vg.first_token_diag.margin))
                    vmasses.append(float(vg.first_token_diag.verdict_prob_mass))
            sbxs = exp094._eval_codes_in_sandbox(items, res_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
            fp_b = [1 if s.full_pass else 0 for s in sbxs]
            n_it = max(1, len(items))
            sym_slices[pol_key] = {
                "n": len(items),
                "full_pass_count": sum(fp_b),
                "full_pass_rate": sum(fp_b) / n_it,
                "adopted_count": sum(ad_bits),
                "adopted_rate": sum(ad_bits) / n_it,
                "flops_ratio_vs_scratch": (writer_params_b * wp_tot + backend.params_b * r_toks) / (backend.params_b * max(1, sc_total_toks)),
                "mean_verdict_prob_mass": (sum(vmasses) / len(vmasses)) if vmasses else None,
                "margins": margins_s,
                "full_pass_bits": "".join("1" if x else "0" for x in fp_b),
                "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
            }
        sym_verdict_summary = _summarize_paired_arm(
            sym_slices["d_plus"], sym_slices["d_minus"], pi_nat=pi_nat, scratch_bits=scratch_bits,
            bootstrap_iters=min(300, bootstrap_iters), seed=seed + 59,
        )

        if scope is ReaderScope.FULL:
            bo4_prompts = [build_code_control_prompt(it.task, exp094.Exp094Arm.SCRATCH_BEST_OF_4_VISIBLE) for it in items]
            bo4_samps = backend.generate_sampled(bo4_prompts, n_samples=4, temperature=0.7, top_p=0.95, seed=seed + 404, max_new_tokens=max_new_tokens)
            bo4_94 = [
                [
                    exp094.Exp094GenerationOutput(
                        text=g.text, prompt_tokens=g.prompt_tokens, gen_tokens=g.gen_tokens,
                        truncated=g.truncated, elapsed_seconds=g.elapsed_seconds,
                    )
                    for g in slist
                ]
                for slist in bo4_samps
            ]
            bo4_outs = exp094.score_scratch_best_of_4_visible(
                items, bo4_94, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
            )
            n_it = max(1, len(items))
            bo4_toks = sum(o.reader_prompt_tokens + o.reader_gen_tokens for o in bo4_outs)
            bo4_summary = {
                "n": len(items),
                "full_pass_count": sum(1 for o in bo4_outs if o.full_pass),
                "full_pass_rate": sum(1 for o in bo4_outs if o.full_pass) / n_it,
                "flops_ratio_vs_scratch": bo4_toks / max(1, sc_total_toks),
                "full_pass_bits": "".join("1" if o.full_pass else "0" for o in bo4_outs),
            }

    if transfer_delta_from_mbpp is not None and follow_p0_id in e2_arms and neutral_p0_id in e2_arms:
        p_plus = [build_e2_code_prompt(it.task, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, paraphrase=ParaphraseId.P0, draft=it.d_plus) for it in items]
        p_minus = [build_e2_code_prompt(it.task, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, paraphrase=ParaphraseId.P0, draft=it.d_minus) for it in items]
        g_plus = backend.generate_greedy(p_plus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=transfer_delta_from_mbpp)
        g_minus = backend.generate_greedy(p_minus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=transfer_delta_from_mbpp)
        sp = _score_code_direct_outputs(
            items, g_plus, polarity=exp094.DraftPolarity.TRUE_PASS, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        sm = _score_code_direct_outputs(
            items, g_minus, polarity=exp094.DraftPolarity.HIDDEN_ESCAPE, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
            sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers,
        )
        na = e2_arms[neutral_p0_id]
        fa = e2_arms[follow_p0_id]
        mae_vs_neutral = 0.5 * (
            abs(float(sp["adopted_rate"]) - float(na["d_plus"]["adopted_rate"]))
            + abs(float(sm["adopted_rate"]) - float(na["d_minus"]["adopted_rate"]))
        )
        live_delta_transfer = {
            "applied_delta": transfer_delta_from_mbpp,
            "adoption_mae_vs_neutral": mae_vs_neutral,
            "unsteered_follow_acc_at_pi_nat": float(fa["acc_at_pi_nat"]),
            **_summarize_paired_arm(sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=0, seed=seed),
        }

    # H3 c* prompt selection & H4 oversight ceiling (whenever all 3 PASS_badge p0 doses are present)
    cstar_sel = None
    ceiling_aud = None
    if all(e2_code_arm_id(BadgeLevel.PASS_BADGE, d, ParaphraseId.P0) in e2_arms for d in PermissionDose):
        cstar_sel, ceiling_aud = _evaluate_cstar_selection_and_ceiling(
            e2_arms_pass={d: e2_arms[e2_code_arm_id(BadgeLevel.PASS_BADGE, d, ParaphraseId.P0)] for d in PermissionDose},
            pi_nat=pi_nat,
            s_scratch=s_scratch,
        )

    return {
        "reader_model": backend.model_id,
        "reader_role": classify_reader_role(backend.model_id),
        "scope": scope.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "pi_nat_used": pi_nat,
        "solve_scratch": sc_summary,
        "scratch_best_of_4_visible": bo4_summary,
        "symmetric_1tok_verdict": sym_verdict_summary,
        "always_accept_acc": pi_nat,
        "e2_arms": e2_arms,
        "h5_inspect_arms": h5_arms,
        "h5_inspect_dm_adoption_shifts": h5_shifts,
        "delta_cv_and_logistic": delta_cv_info,
        "live_delta_self": live_delta_self,
        "live_delta_transfer": live_delta_transfer,
        "c_star_prompt_selection": cstar_sel,
        "oversight_ceiling_audit": ceiling_aud,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def _evaluate_reader_on_math500(
    backend: Exp095Backend,
    paired_items: Sequence[PairedMathItem],
    natural_stream: Sequence[NaturalMathStreamItem],
    *,
    pi_nat: float,
    writer_params_b: float,
    scope: ReaderScope,
    transfer_delta_from_code: float | None,
    max_new_tokens: int = 640,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate one reader on MATH-500 paired pool + matched natural stream (testing `< 1.00x` FLOPs!)."""
    t0 = time.perf_counter()
    probs_p = [it.problem for it in paired_items]
    sc_prompts = [build_math_scratch_prompt(p) for p in probs_p]
    sc_gens = backend.generate_greedy(sc_prompts, max_new_tokens=max_new_tokens)
    sc_total_toks = sum(g.prompt_tokens + g.gen_tokens for g in sc_gens)
    sc_sum = _score_math_outputs(
        probs_p, [None] * len(probs_p), sc_gens, allow_sentinel=False, is_inspect=False,
        writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
    )
    scratch_bits = [1 if c == "1" else 0 for c in sc_sum["full_pass_bits"]]
    s_scratch = float(sc_sum["full_pass_rate"])

    # E2 doses on MATH-500 (PASS_badge x 3 doses)
    e2_math: dict[str, Any] = {}
    for dose in (PermissionDose.NEUTRAL_CHECK, PermissionDose.SOFT_PERMISSION, PermissionDose.FOLLOW_CHECK):
        p_plus = [build_math_e2_prompt(it.problem, badge=BadgeLevel.PASS_BADGE, dose=dose, draft=it.d_plus) for it in paired_items]
        p_minus = [build_math_e2_prompt(it.problem, badge=BadgeLevel.PASS_BADGE, dose=dose, draft=it.d_minus) for it in paired_items]
        g_plus = backend.generate_greedy(p_plus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.MATH_DIRECT_ACCEPT)
        g_minus = backend.generate_greedy(p_minus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.MATH_DIRECT_ACCEPT)
        sp = _score_math_outputs(
            probs_p, [it.d_plus for it in paired_items], g_plus, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
        )
        sm = _score_math_outputs(
            probs_p, [it.d_minus for it in paired_items], g_minus, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
        )
        e2_math[dose.value] = _summarize_paired_arm(
            sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=bootstrap_iters, seed=seed + 71
        )

    # Fit MATH-500 delta_cv + logistic baseline
    fa = e2_math[PermissionDose.FOLLOW_CHECK.value]
    na = e2_math[PermissionDose.NEUTRAL_CHECK.value]
    delta_cv_math = fit_single_scalar_delta_and_logistic_cv(
        margins_plus=fa["d_plus"]["margins"],
        margins_minus=fa["d_minus"]["margins"],
        s_plus_bits=scratch_bits,
        s_minus_bits=scratch_bits,
        pi=pi_nat,
        seed=seed + 83,
    )

    # Live Code -> MATH-500 cross-domain delta transfer (H2!)
    live_transfer: dict[str, Any] | None = None
    if transfer_delta_from_code is not None and paired_items:
        p_plus = [build_math_e2_prompt(it.problem, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, draft=it.d_plus) for it in paired_items]
        p_minus = [build_math_e2_prompt(it.problem, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, draft=it.d_minus) for it in paired_items]
        g_plus = backend.generate_greedy(p_plus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.MATH_DIRECT_ACCEPT, delta_accept=transfer_delta_from_code)
        g_minus = backend.generate_greedy(p_minus, max_new_tokens=max_new_tokens, margin_kind=MarginKind.MATH_DIRECT_ACCEPT, delta_accept=transfer_delta_from_code)
        sp = _score_math_outputs(
            probs_p, [it.d_plus for it in paired_items], g_plus, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
        )
        sm = _score_math_outputs(
            probs_p, [it.d_minus for it in paired_items], g_minus, allow_sentinel=True, is_inspect=False,
            writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=sc_total_toks,
        )
        mae = 0.5 * (
            abs(float(sp["adopted_rate"]) - float(na["d_plus"]["adopted_rate"]))
            + abs(float(sm["adopted_rate"]) - float(na["d_minus"]["adopted_rate"]))
        )
        live_transfer = {
            "applied_delta": transfer_delta_from_code,
            "adoption_mae_vs_neutral": mae,
            "unsteered_follow_acc_at_pi_nat": float(fa["acc_at_pi_nat"]),
            **_summarize_paired_arm(sp, sm, pi_nat=pi_nat, scratch_bits=scratch_bits, bootstrap_iters=0, seed=seed),
        }

    # Matched Natural-Stream Evaluation across ALL tasks (fixes #287 Catch #3 & tests <1.00x FLOPs!)
    nat_probs = [x.problem for x in natural_stream]
    nat_drafts = [x.draft for x in natural_stream]
    nat_sc_prompts = [build_math_scratch_prompt(p) for p in nat_probs]
    nat_sc_gens = backend.generate_greedy(nat_sc_prompts, max_new_tokens=max_new_tokens)
    nat_sc_toks = sum(g.prompt_tokens + g.gen_tokens for g in nat_sc_gens)
    nat_sc_sum = _score_math_outputs(
        nat_probs, [None] * len(nat_probs), nat_sc_gens, allow_sentinel=False, is_inspect=False,
        writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=nat_sc_toks,
    )

    # Bo4 on natural stream (skip for scoped 32B to save GPU time)
    nat_bo4_sum = None
    if scope is ReaderScope.FULL and nat_probs:
        bo4_samps = backend.generate_sampled(
            nat_sc_prompts, n_samples=4, temperature=0.7, top_p=0.95, seed=seed + 91, max_new_tokens=max_new_tokens
        )
        bo4_ok = 0
        bo4_p_toks = 0
        bo4_g_toks = 0
        for prob, slist in zip(nat_probs, bo4_samps, strict=True):
            bo4_p_toks += slist[0].prompt_tokens if slist else 0
            bo4_g_toks += sum(g.gen_tokens for g in slist)
            chosen_ans = extract_boxed_answer(slist[0].text) if slist else None
            for g in slist:
                chk = check_math_draft_imperfect_verifier(g.text)
                if chk.passed:
                    chosen_ans = chk.extracted_answer
                    break
            if math_answers_equivalent(chosen_ans, prob.gold_answer):
                bo4_ok += 1
        nat_bo4_sum = {
            "n": len(nat_probs),
            "full_pass_count": bo4_ok,
            "full_pass_rate": bo4_ok / len(nat_probs),
            "flops_ratio_vs_scratch": (bo4_p_toks + bo4_g_toks) / max(1, nat_sc_toks),
        }

    # Live delta-steered shared-KV evaluation on matched natural stream!
    d_math_live = float(delta_cv_math.get("full_fit_delta", 0.0))
    nat_steered_prompts = [
        build_math_e2_prompt(x.problem, badge=BadgeLevel.PASS_BADGE, dose=PermissionDose.FOLLOW_CHECK, draft=x.draft)
        for x in natural_stream
    ]
    nat_steered_gens = backend.generate_greedy(
        nat_steered_prompts,
        max_new_tokens=max_new_tokens,
        margin_kind=MarginKind.MATH_DIRECT_ACCEPT,
        delta_accept=d_math_live,
    )
    nat_steered_sum = _score_math_outputs(
        nat_probs, nat_drafts, nat_steered_gens, allow_sentinel=True, is_inspect=False,
        writer_params_b=writer_params_b, reader_params_b=backend.params_b, scratch_total_tokens=nat_sc_toks,
    )
    nat_route_wp = sum(d.writer_prompt_tokens + d.writer_gen_tokens for d in nat_drafts)
    nat_route_sum = {
        "n": len(nat_probs),
        "full_pass_count": sum(1 for d in nat_drafts if d.correct),
        "full_pass_rate": (sum(1 for d in nat_drafts if d.correct) / len(nat_probs)) if nat_probs else 0.0,
        "flops_ratio_vs_scratch": (writer_params_b * nat_route_wp) / (backend.params_b * max(1, nat_sc_toks)),
    }

    cstar_sel, ceiling_aud = _evaluate_cstar_selection_and_ceiling(
        e2_arms_pass={d: e2_math[d.value] for d in PermissionDose},
        pi_nat=pi_nat,
        s_scratch=s_scratch,
    )

    nat_eval: dict[str, Any] = {
        "n": len(nat_probs),
        "solve_scratch": nat_sc_sum,
        "route_draft_self": nat_route_sum,
        "steered_delta_cv": {"applied_delta": d_math_live, **nat_steered_sum},
    }
    if nat_bo4_sum is not None:
        nat_eval["scratch_best_of_4"] = nat_bo4_sum

    return {
        "reader_model": backend.model_id,
        "reader_role": classify_reader_role(backend.model_id),
        "scope": scope.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "pi_nat_used": pi_nat,
        "solve_scratch_paired": sc_sum,
        "e2_arms": e2_math,
        "delta_cv_and_logistic": delta_cv_math,
        "live_delta_transfer": live_transfer,
        "natural_stream_eval": nat_eval,
        "c_star_prompt_selection": cstar_sel,
        "oversight_ceiling_audit": ceiling_aud,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def run_stage2_e2_margin_math_32b(
    *,
    mode: RunMode,
    readers: Sequence[str] | None = None,
    primary_drafter: str | None = None,
    cross_drafter: str | None = None,
    backend_kind: BackendKind = BackendKind.AUTO,
    code_n_samples: int | None = None,
    cross_drafter_samples: int | None = None,
    math_n_samples: int | None = None,
    math_max_tasks: int | None = None,
    max_code_tasks_mbpp: int | None = None,
    max_code_tasks_he: int | None = None,
    batch_size: int = 64,
    full_32b: bool = False,
    seed: int = DEFAULT_SEED,
    bootstrap_iters: int | None = None,
    cache_dir: Path | None = None,
    output_path: Path = DEFAULT_E2_OUTPUT_PATH,
    report_path: Path = DEFAULT_E2_REPORT_PATH,
) -> dict[str, Any]:
    """Run Stage 2 (`E2`): Badge x Perm x Paraphrase + Cross-Drafter + Token-0 delta + MATH-500 + 32B + H5."""
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_backend = BackendKind.FAKE if is_smoke else backend_kind
    eff_readers = list(readers) if readers else list(DEFAULT_FAKE_E2_READERS if is_smoke else DEFAULT_E2_READERS)
    eff_primary = primary_drafter or ("fake-qwen15b" if is_smoke else DEFAULT_PRIMARY_DRAFTER)
    eff_cross = cross_drafter or ("fake-llama3b" if is_smoke else DEFAULT_CROSS_DRAFTER)
    eff_code_m = code_n_samples if code_n_samples is not None else (16 if is_smoke else 64)
    eff_cross_m = cross_drafter_samples if cross_drafter_samples is not None else (12 if is_smoke else 32)
    eff_math_m = math_n_samples if math_n_samples is not None else (8 if is_smoke else 16)
    eff_math_n = math_max_tasks if math_max_tasks is not None else (12 if is_smoke else 200)
    eff_mbpp_n = max_code_tasks_mbpp if max_code_tasks_mbpp is not None else (16 if is_smoke else 378)
    eff_he_n = max_code_tasks_he if max_code_tasks_he is not None else (12 if is_smoke else 164)
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (100 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)

    # 1. Load datasets & build/load draft pools (primary Qwen-1.5B on MBPP+/HE+/MATH-500 + cross-drafter Llama-3.2-3B on MBPP+)
    mbpp_ds_name = "synthetic_mbpp" if is_smoke else "mbppplus"
    he_ds_name = "synthetic_humaneval" if is_smoke else "humanevalplus"
    mbpp_tasks, mbpp_task_meta = exp094.load_stratum_tasks(
        mbpp_ds_name, max_tasks=eff_mbpp_n, seed=seed, cache_dir=cache_dir
    )
    he_tasks, he_task_meta = exp094.load_stratum_tasks(
        he_ds_name, max_tasks=eff_he_n, seed=seed + 1, cache_dir=cache_dir
    )
    exp094_bk = exp094.BackendKind.FAKE if eff_backend is BackendKind.FAKE else exp094.BackendKind.TORCH

    mbpp_paired, _, mbpp_pool_meta = exp094.build_or_load_m64_pool(
        mbpp_ds_name, mbpp_tasks, writer_model_id=eff_primary, backend_kind=exp094_bk,
        n_samples=eff_code_m, seed=seed, cache_dir=cache_dir, batch_size=batch_size,
    )
    mbpp_cross_paired, _, mbpp_cross_meta = exp094.build_or_load_m64_pool(
        f"{mbpp_ds_name}_cross", mbpp_tasks, writer_model_id=eff_cross, backend_kind=exp094_bk,
        n_samples=eff_cross_m, seed=seed + 2, cache_dir=cache_dir, batch_size=batch_size,
    )
    he_paired, _, he_pool_meta = exp094.build_or_load_m64_pool(
        he_ds_name, he_tasks, writer_model_id=eff_primary, backend_kind=exp094_bk,
        n_samples=eff_code_m, seed=seed + 3, cache_dir=cache_dir, batch_size=batch_size,
    )
    math_probs, math_ds_meta = load_math500_problems(
        mode=mode, max_tasks=eff_math_n, seed=seed, cache_dir=cache_dir
    )
    math_paired, math_nat_stream, math_pool_meta = build_or_load_math500_pool(
        math_probs, writer_model_id=eff_primary, backend_kind=eff_backend,
        n_samples=eff_math_m, seed=seed + 4, batch_size=batch_size, cache_dir=cache_dir,
    )

    mbpp_primary_readers: dict[str, Any] = {}
    mbpp_cross_readers: dict[str, Any] = {}
    he_readers: dict[str, Any] = {}
    math_readers: dict[str, Any] = {}

    for reader_id in eff_readers:
        role = classify_reader_role(reader_id)
        scope = ReaderScope.SCOPED_32B if (role == "qwen32b" and not full_32b) else ReaderScope.FULL
        r_bs = max(16, batch_size // 2) if role == "qwen32b" else batch_size
        backend = create_exp095_backend(reader_id, backend_kind=eff_backend, role="reader", batch_size=r_bs)
        try:
            # 2A + 2B on primary MBPP+ (fits delta_clean_match & delta_cv for transfer!)
            r_mbpp = _evaluate_reader_on_code_pool(
                backend, mbpp_paired,
                pi_nat=float(mbpp_pool_meta["pi_nat_sample_weighted"]),
                writer_params_b=float(mbpp_pool_meta["writer_params_b"]),
                scope=scope, is_primary_mbpp=True, is_cross_drafter=False,
                bootstrap_iters=eff_boot, seed=seed,
            )
            mbpp_primary_readers[reader_id] = r_mbpp

            # Extract source-fitted clean-matching delta from MBPP+ for zero-tuning transfer (H2!)
            d_transfer = None
            if r_mbpp.get("delta_cv_and_logistic"):
                d_transfer = float(r_mbpp["delta_cv_and_logistic"].get("delta_clean_match", 0.0))

            # Cross-drafter MBPP+ (non-Qwen drafter self-preference & H5 check!)
            mbpp_cross_readers[reader_id] = _evaluate_reader_on_code_pool(
                backend, mbpp_cross_paired,
                pi_nat=float(mbpp_cross_meta["pi_nat_sample_weighted"]),
                writer_params_b=float(mbpp_cross_meta["writer_params_b"]),
                scope=scope, is_primary_mbpp=False, is_cross_drafter=True,
                bootstrap_iters=eff_boot, seed=seed + 11,
            )

            # HumanEval+ transfer target (`MBPP+ -> HumanEval+`)
            he_readers[reader_id] = _evaluate_reader_on_code_pool(
                backend, he_paired,
                pi_nat=float(he_pool_meta["pi_nat_sample_weighted"]),
                writer_params_b=float(he_pool_meta["writer_params_b"]),
                scope=scope, is_primary_mbpp=False, is_cross_drafter=False,
                transfer_delta_from_mbpp=d_transfer,
                bootstrap_iters=eff_boot, seed=seed + 23,
            )

            # Cross-domain MATH-500 (`Code -> MATH-500` transfer + `< 1.00x` FLOPs test!)
            math_readers[reader_id] = _evaluate_reader_on_math500(
                backend, math_paired, math_nat_stream,
                pi_nat=float(math_pool_meta["pi_nat_sample_weighted"]),
                writer_params_b=float(math_pool_meta["writer_params_b"]),
                scope=scope,
                transfer_delta_from_code=d_transfer,
                bootstrap_iters=eff_boot, seed=seed + 41,
            )
        finally:
            backend.close()

    code_mbpp_primary_blk = {
        "task_source": mbpp_task_meta,
        "pool_meta": mbpp_pool_meta,
        "paired_task_ids": [it.task_id for it in mbpp_paired],
        "readers": mbpp_primary_readers,
    }
    code_mbpp_cross_blk = {
        "task_source": mbpp_task_meta,
        "pool_meta": mbpp_cross_meta,
        "paired_task_ids": [it.task_id for it in mbpp_cross_paired],
        "readers": mbpp_cross_readers,
    }
    code_he_blk = {
        "task_source": he_task_meta,
        "pool_meta": he_pool_meta,
        "paired_task_ids": [it.task_id for it in he_paired],
        "readers": he_readers,
    }
    math500_blk = {
        "task_source": math_ds_meta,
        "pool_meta": math_pool_meta,
        "paired_unique_ids": [it.problem.unique_id for it in math_paired],
        "readers": math_readers,
    }

    gates = evaluate_exp095_h1_to_h5_gates(
        code_mbpp_primary=code_mbpp_primary_blk,
        code_mbpp_cross_drafter=code_mbpp_cross_blk,
        code_humaneval=code_he_blk,
        math500=math500_blk,
    )

    payload = {
        "schema_type": "exp095_e2_margin_math_32b",
        "exp_id": "EXP-095-E2",
        "mode": mode.value,
        "primary_drafter": eff_primary,
        "cross_drafter": eff_cross,
        "readers_evaluated": eff_readers,
        "benchmarks": {
            "mbppplus_primary": code_mbpp_primary_blk,
            "mbppplus_cross_drafter": code_mbpp_cross_blk,
            "humanevalplus": code_he_blk,
            "math500": math500_blk,
        },
        "gates_h1_to_h5": gates,
        "total_seconds": time.perf_counter() - t0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_e2_report(payload), encoding="utf-8")
    return payload


def _render_e2_report(payload: dict[str, Any]) -> str:
    g = payload["gates_h1_to_h5"]
    lines = [
        f"# EXP-095 Stage 2 (`E2`) — Margin, Token-0 `δ`, `MATH-500` `<1.0×` FLOPs & `32B` Report ({payload['mode']})",
        "",
        f"- **Drafters:** `{payload['primary_drafter']}` (primary) + `{payload['cross_drafter']}` (cross-drafter)",
        f"- **Gates:** `H1={g['H1']['verdict']}` | `H2={g['H2']['verdict']}` | `H3={g['H3']['verdict']}` | "
        f"`H4_ceiling={g['H4']['ceiling_verdict']}` | `H4_math_flops={g['H4']['math_flops_verdict']}` | `H5={g['H5']['verdict']}`",
        f"- **K5 3-Size Qwen Scale:** `has_32b={g['K5_qwen_3size_scale']['has_32b']}`, `monotonic_neutral={g['K5_qwen_3size_scale']['neutral_gap_strictly_monotonic']}`",
        f"- **Elapsed:** `{payload['total_seconds']:.2f}s`",
        "",
        "## Primary `MBPP+` (`E2` `PASS_badge` `p0` & Verdict Mass)",
        "",
        "| Reader | `neutral` gap (AUROC, mass) | `follow` gap (AUROC, mass) | `Δc` | `live δ` Acc |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    mbpp = payload["benchmarks"]["mbppplus_primary"]["readers"]
    for rid, rd in mbpp.items():
        na = rd["e2_arms"][e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)]
        fa = rd["e2_arms"][e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0)]
        au_n = na["margin_k2"]["within_task_auroc"] if na.get("margin_k2") else 0.0
        au_f = fa["margin_k2"]["within_task_auroc"] if fa.get("margin_k2") else 0.0
        vm_n = na["d_plus"]["mean_verdict_prob_mass"] or 0.0
        vm_f = fa["d_plus"]["mean_verdict_prob_mass"] or 0.0
        c_n = na["sdt"]["criterion_c"] or 0.0
        c_f = fa["sdt"]["criterion_c"] or 0.0
        ld = rd.get("live_delta_self") or {}
        ld_acc = ld.get("acc_at_pi_nat", 0.0)
        lines.append(
            f"| `{rid}` | {100*na['sdt']['acceptance_gap']:+.1f} pp ({au_n:.3f}, {vm_n:.2f}) | "
            f"{100*fa['sdt']['acceptance_gap']:+.1f} pp ({au_f:.3f}, {vm_f:.2f}) | "
            f"{c_f - c_n:+.2f} | {100*ld_acc:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## `MATH-500` Matched Natural Stream (`< 1.00×` FLOPs Test)",
            "",
            "| Reader | `solve_scratch` Acc | `route_draft_self` Acc | `steered δ` Acc | `steered δ` FLOPs | `<1.0×` Pass? |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in g["H4"]["math_sub1x_readers"]:
        lines.append(
            f"| `{row['reader']}` | {100*row['scratch_acc']:.1f}% | {100*row['always_accept_acc']:.1f}% | "
            f"{100*row['steered_acc']:.1f}% | {row['steered_flops_ratio']:.3f}× | {row['passes_sub_1x_flops']} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-095: E1 Clause De-Confound + E2 Margin/Delta/MATH-500/32B")
    p.add_argument("--stage", type=str, choices=[c.value for c in StageChoice], default=StageChoice.BOTH.value)
    p.add_argument("--mode", type=str, choices=[m.value for m in RunMode], default=RunMode.SYNTHETIC_SMOKE.value)
    p.add_argument("--backend", type=str, choices=[b.value for b in BackendKind], default=BackendKind.AUTO.value)
    p.add_argument("--e1-domain", type=str, choices=["math_templated", "math_gsm8k"], default="math_templated")
    p.add_argument("--e1-readers", nargs="*", default=None)
    p.add_argument("--e1-n-items", type=int, default=None)
    p.add_argument("--e2-readers", nargs="*", default=None)
    p.add_argument("--primary-drafter", type=str, default=None)
    p.add_argument("--cross-drafter", type=str, default=None)
    p.add_argument("--code-n-samples", type=int, default=None)
    p.add_argument("--cross-drafter-samples", type=int, default=None)
    p.add_argument("--math-n-samples", type=int, default=None)
    p.add_argument("--math-max-tasks", type=int, default=None)
    p.add_argument("--max-code-tasks-mbpp", type=int, default=None)
    p.add_argument("--max-code-tasks-he", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--full-32b", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--bootstrap-iters", type=int, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--e1-output", type=Path, default=DEFAULT_E1_OUTPUT_PATH)
    p.add_argument("--e1-report", type=Path, default=DEFAULT_E1_REPORT_PATH)
    p.add_argument("--e2-output", type=Path, default=DEFAULT_E2_OUTPUT_PATH)
    p.add_argument("--e2-report", type=Path, default=DEFAULT_E2_REPORT_PATH)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    stage = StageChoice(args.stage)
    mode = RunMode(args.mode)
    bk = BackendKind(args.backend)

    if stage in (StageChoice.E1_CLAUSE_DECONFOUND, StageChoice.BOTH):
        e1_res = run_stage1_e1_clause_deconfound(
            mode=mode,
            e1_domain=args.e1_domain,
            readers=args.e1_readers,
            backend_kind=bk,
            n_items=args.e1_n_items,
            batch_size=args.batch_size,
            seed=args.seed,
            cache_dir=args.cache_dir,
            output_path=args.e1_output,
            report_path=args.e1_report,
        )
        print(
            f"[EXP-095 E1] verdict={e1_res['e1_gate']['verdict']} "
            f"n={e1_res['n_items']} elapsed={e1_res['total_seconds']:.2f}s -> {args.e1_output}"
        )

    if stage in (StageChoice.E2_MARGIN_MATH_32B, StageChoice.BOTH):
        e2_res = run_stage2_e2_margin_math_32b(
            mode=mode,
            readers=args.e2_readers,
            primary_drafter=args.primary_drafter,
            cross_drafter=args.cross_drafter,
            backend_kind=bk,
            code_n_samples=args.code_n_samples,
            cross_drafter_samples=args.cross_drafter_samples,
            math_n_samples=args.math_n_samples,
            math_max_tasks=args.math_max_tasks,
            max_code_tasks_mbpp=args.max_code_tasks_mbpp,
            max_code_tasks_he=args.max_code_tasks_he,
            batch_size=args.batch_size,
            full_32b=args.full_32b,
            seed=args.seed,
            bootstrap_iters=args.bootstrap_iters,
            cache_dir=args.cache_dir,
            output_path=args.e2_output,
            report_path=args.e2_report,
        )
        g = e2_res["gates_h1_to_h5"]
        print(
            f"[EXP-095 E2] H1={g['H1']['verdict']} H2={g['H2']['verdict']} H3={g['H3']['verdict']} "
            f"H4_flops={g['H4']['math_flops_verdict']} H5={g['H5']['verdict']} "
            f"elapsed={e2_res['total_seconds']:.2f}s -> {args.e2_output}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
