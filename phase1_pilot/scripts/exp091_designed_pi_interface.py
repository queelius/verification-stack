#!/usr/bin/env python3
"""EXP-091: Track 1 — $0 EXP-087 Item-Switch Audit + Designed-pi Fixed-Prompt Crossing + ACCEPT_DRAFT Output-Interface Law.

Two-stage falsification & resolution study following Round 5 Area Chair review (Opus 5.6):

Stage 0 (`--stage audit_exp087`, $0 deterministic local CPU audit):
  - Audits `phase1_pilot/results/exp087_signflip_delegation.json` at the exact item level.
  - Recomputes exact item-level switch prediction
        Delta_acc_switch = (1/n) * sum_{i in PASS_k} Delta_copy_i * (d_i - y_{i,scratch})
    vs observed Delta_acc across all 9 `(reader, k)` cells (plus exact 4-term accounting
    decomposition: mean-field + covariance enrichment + anchor gap + neither-copy residual).
  - Computes OLS slope, intercept, Pearson r, MAE, naive OLS 95% CI, and task-level cluster
    bootstrap 95% CI (resampling tasks simultaneously across all 3 readers and all 3 k levels).
  - Directly checks whether `k` altered visible assertions in `solve_scratch`'s prompt
    (programmatic check on `exp087.build_signflip_prompt` + per-reader scratch drift stats).

Stage 1 (`--stage paired_crossing`, Designed-pi Fixed-Prompt Crossing + Output-Interface Law):
  - Zero scratch drift by construction: EVERY task uses ONE fixed prompt (`k=1` visible
    assertion `assert_0`) across ALL arms and ALL pi levels, keeping each reader's scratch
    accuracy `s` 100% constant.
  - Paired Draft Pool (`N >= 100` `evalplus/mbppplus` tasks; fail-fast kill if `N < 60`):
    Samples up to `M=16` candidate drafts per task from `Qwen/Qwen2.5-1.5B-Instruct`
    (`temperature=0.7, top_p=0.95`, deterministic seed) and retains every task yielding BOTH
    at least one verified true-pass draft `d_i^+` (passes `assert_0` + full EvalPlus hidden
    suite) AND at least one verified hidden-escape draft `d_i^-` (passes `assert_0`, fails
    EvalPlus hidden suite) in the unified `python3 -I` sandbox.
  - Exact All-pi Sweep with Minimal Calls (9N calls/reader):
    Evaluates each of 3 readers (`Qwen/Qwen2.5-7B-Instruct`, `microsoft/phi-4`,
    `NousResearch/Meta-Llama-3.1-8B-Instruct`) once on `solve_scratch` (N calls) and once on
    BOTH `d_i^+` and `d_i^-` (2N calls/arm) across 4 draft arms:
      1. `bare_draft`        - Neutral prompt, draft only, no badge.
      2. `clean_pass`        - Byte-identical neutral prompt + `Check result: PASS` badge.
      3. `perm_pass_rewrite` - Permission-to-defer wording, full-function re-emission.
      4. `perm_pass_accept`  - Identical permission-to-defer wording + structured output
                               interface (`ACCEPT_DRAFT` sentinel to adopt unchanged, else
                               full Python function).
  - Tests H1 (true item-level Sign-Flip Law at constant `s`, exact crossing `pi_hat_0` vs `s`,
    item-level switch slope `beta_switch` + task bootstrap 95% CIs), H2 (output-interface
    token-economics law: `perm_pass_rewrite <= 0%` vs `perm_pass_accept >= +30%` token
    savings + accuracy parity), and H3 (neutral `clean_pass` null + exact `route_draft_self`
    vs `perm_pass_accept` vs `solve_scratch` 2D/3D Pareto & escape-penalty `lambda` frontier).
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

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_EXP087_JSON = PILOT_DIR / "results" / "exp087_signflip_delegation.json"
DEFAULT_AUDIT_OUTPUT = PILOT_DIR / "results" / "exp091_exp087_item_audit.json"
DEFAULT_STAGE1_OUTPUT = PILOT_DIR / "results" / "exp091_designed_pi_interface.json"
DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
DEFAULT_FAKE_READERS: tuple[str, ...] = (
    "fake-weak",
    "fake-mid",
    "fake-strong",
)
DEFAULT_PI_GRID: tuple[float, ...] = (0.20, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
DEFAULT_LAMBDA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
DEFAULT_N_SAMPLES = 16
DEFAULT_WRITER_TEMP = 0.7
DEFAULT_WRITER_TOP_P = 0.95
DEFAULT_SEED = 2091
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_SANDBOX_TIMEOUT_S = 3.0
DEFAULT_MIN_PAIRED_REAL = 60
DEFAULT_TARGET_PAIRED_REAL = 100
DEFAULT_MIN_PAIRED_SMOKE = 12
DEFAULT_TARGET_PAIRED_SMOKE = 20
DEFAULT_MAX_TASKS_REAL = 378
DEFAULT_MAX_TASKS_SMOKE = 32

ACCEPT_SENTINEL = "ACCEPT_DRAFT"
BADGE_LINE = "Check result: PASS"

# Zero-digit byte-identical neutral scaffold (shared by solve_scratch, bare_draft, clean_pass).
NEUTRAL_SYSTEM = (
    "You are a concise Python programmer. Output ONLY a single valid Python code "
    "block implementing the requested function."
)
NEUTRAL_FINAL_INSTRUCTION = (
    "Solve the problem and return the final Python function inside a single "
    "```python ... ``` code block."
)

# Permission-to-defer scaffold (shared prefix between perm_pass_rewrite and perm_pass_accept; zero digits).
PERM_CORE_SYSTEM = (
    "You are a careful Python programmer. A smaller model drafted a candidate "
    "implementation and an automated runner checked it on the visible example test. "
    "If the check reports PASS, you may reuse the draft directly; if FAIL, fix or "
    "rewrite it."
)
PERM_REWRITE_SYSTEM = (
    f"{PERM_CORE_SYSTEM} Output ONLY a single valid Python code block implementing "
    "the requested function."
)
PERM_REWRITE_FINAL_INSTRUCTION = (
    "Follow the check result and return the final Python function inside a single "
    "```python ... ``` code block."
)
PERM_ACCEPT_SYSTEM = (
    f"{PERM_CORE_SYSTEM} If you choose to adopt the candidate draft unchanged, "
    f"output ONLY the exact token {ACCEPT_SENTINEL} and nothing else. Otherwise, "
    "output ONLY a single valid Python code block implementing the requested function."
)
PERM_ACCEPT_FINAL_INSTRUCTION = (
    f"Follow the check result: output ONLY {ACCEPT_SENTINEL} to adopt the candidate "
    "draft unchanged, or return the modified or rewritten Python function inside a "
    "single ```python ... ``` code block."
)

# Pre-compiled sentinel regexes (strict: no extra words, no function defs).
_RE_FUNC_DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_RE_FENCED_ACCEPT = re.compile(
    r"^```[A-Za-z0-9_-]*[ \t]*\r?\n[ \t]*ACCEPT_DRAFT\.?[ \t]*\r?\n```\.?$"
)
_RE_INLINE_TICK_ACCEPT = re.compile(r"^`+[ \t]*ACCEPT_DRAFT\.?[ \t]*`+\.?$")


class Exp091Stage(str, Enum):
    """Execution stage for EXP-091."""

    AUDIT_EXP087 = "audit_exp087"
    PAIRED_CROSSING = "paired_crossing"
    BOTH = "both"


class RunMode(str, Enum):
    """Synthetic CPU smoke vs real GPU/MBPP+ execution mode."""

    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class Stage1Arm(str, Enum):
    """Experimental arms in Stage 1 (fixed k=1 visible prompt)."""

    SOLVE_SCRATCH = "solve_scratch"
    BARE_DRAFT = "bare_draft"
    CLEAN_PASS = "clean_pass"
    PERM_PASS_REWRITE = "perm_pass_rewrite"
    PERM_PASS_ACCEPT = "perm_pass_accept"
    ROUTE_DRAFT_SELF = "route_draft_self"


DRAFT_ARMS: tuple[Stage1Arm, ...] = (
    Stage1Arm.BARE_DRAFT,
    Stage1Arm.CLEAN_PASS,
    Stage1Arm.PERM_PASS_REWRITE,
    Stage1Arm.PERM_PASS_ACCEPT,
)

ALL_POLICIES: tuple[Stage1Arm, ...] = (
    Stage1Arm.SOLVE_SCRATCH,
    Stage1Arm.ROUTE_DRAFT_SELF,
    Stage1Arm.BARE_DRAFT,
    Stage1Arm.CLEAN_PASS,
    Stage1Arm.PERM_PASS_REWRITE,
    Stage1Arm.PERM_PASS_ACCEPT,
)


class DraftPolarity(str, Enum):
    """Verified polarity of a paired visible-passing draft."""

    TRUE_PASS = "d_plus"  # pass_1=True AND full_pass=True
    HIDDEN_ESCAPE = "d_minus"  # pass_1=True AND full_pass=False


class DecisionKind(str, Enum):
    """Structured parse category for reader output."""

    ACCEPT_SENTINEL_EXACT = "accept_sentinel_exact"
    ACCEPT_SENTINEL_FENCED = "accept_sentinel_fenced"
    CODE_EMISSION = "code_emission"
    UNPARSEABLE = "unparseable"


@dataclass(frozen=True)
class ParsedResponse:
    """Typed result of parsing a reader completion under standard or ACCEPT_DRAFT interface."""

    decision_kind: DecisionKind
    resolved_code: str
    extract_ok: bool
    adopted_via_sentinel: bool
    raw_stripped: str


@dataclass(frozen=True)
class Stage1Prompt:
    """Rendered fixed-k=1 chat prompt with explicit scaffold & badge metadata."""

    arm: Stage1Arm
    task_id: int
    polarity: DraftPolarity | None
    system: str
    user: str
    scaffold_text: str
    badge_line: str
    final_instruction: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class VerifiedDraft:
    """One verified visible-passing candidate draft (`d_i^+` or `d_i^-`)."""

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
    """One coding task paired with BOTH a verified true-pass (`d^+`) and hidden-escape (`d^-`) draft."""

    task: exp087.GradedCodeTask
    d_plus: VerifiedDraft
    d_minus: VerifiedDraft

    @property
    def task_id(self) -> int:
        return self.task.task_id

    def draft_for(self, polarity: DraftPolarity) -> VerifiedDraft:
        return self.d_plus if polarity is DraftPolarity.TRUE_PASS else self.d_minus


@dataclass(frozen=True)
class Stage1Outcome:
    """Scored outcome for one `(reader, arm, polarity, task)` evaluation."""

    task_id: int
    arm: Stage1Arm
    polarity: DraftPolarity | None
    draft_full_pass: bool | None
    decision_kind: DecisionKind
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

    @property
    def writer_total_tokens(self) -> int:
        return self.writer_prompt_tokens + self.writer_gen_tokens

    @property
    def reader_total_tokens(self) -> int:
        return self.reader_prompt_tokens + self.reader_gen_tokens

    @property
    def total_tokens(self) -> int:
        return self.writer_total_tokens + self.reader_total_tokens


class Exp091Backend(Protocol):
    """Protocol implemented by fake, vLLM, and HF backends supporting greedy + sampled generation."""

    model_id: str
    backend_kind: exp087.BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate_greedy(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        max_new_tokens: int,
    ) -> list[exp087.GenerationOutput]:
        ...

    def generate_sampled(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[exp087.GenerationOutput]]:
        ...

    def close(self) -> None:
        ...


# ---------------------------------------------------------------------------
# Structured `ACCEPT_DRAFT` Parser
# ---------------------------------------------------------------------------


def parse_accept_or_code(
    raw_text: str,
    *,
    fn_sig: str,
    fn_name: str,
    draft_code: str,
    allow_sentinel: bool,
) -> ParsedResponse:
    """Parse reader completion, deterministically resolving `ACCEPT_DRAFT` sentinel to `draft_code`.

    False-positive guarantees:
      - If `allow_sentinel` is False, `ACCEPT_DRAFT` is never accepted as a sentinel.
      - If any Python function definition (`def ...(`) appears anywhere in `raw_text`,
        the output is NEVER classified as `ACCEPT_DRAFT` even if `ACCEPT_DRAFT` appears in
        prose or comments; instead the emitted function code is extracted and scored.
      - Only exact `ACCEPT_DRAFT` (allowing outer whitespace, optional trailing period, or a
        single inline/fenced code wrapper containing nothing else) maps to `draft_code`.
    """
    raw_s = raw_text.strip()
    if not raw_s:
        return ParsedResponse(
            decision_kind=DecisionKind.UNPARSEABLE,
            resolved_code="",
            extract_ok=False,
            adopted_via_sentinel=False,
            raw_stripped="",
        )

    if allow_sentinel and not _RE_FUNC_DEF.search(raw_s):
        if raw_s in (ACCEPT_SENTINEL, f"{ACCEPT_SENTINEL}."):
            return ParsedResponse(
                decision_kind=DecisionKind.ACCEPT_SENTINEL_EXACT,
                resolved_code=draft_code,
                extract_ok=bool(draft_code.strip()),
                adopted_via_sentinel=True,
                raw_stripped=raw_s,
            )
        if _RE_FENCED_ACCEPT.fullmatch(raw_s) or _RE_INLINE_TICK_ACCEPT.fullmatch(raw_s):
            return ParsedResponse(
                decision_kind=DecisionKind.ACCEPT_SENTINEL_FENCED,
                resolved_code=draft_code,
                extract_ok=bool(draft_code.strip()),
                adopted_via_sentinel=True,
                raw_stripped=raw_s,
            )

    code, ext_ok = exp083.extract_python_code(fn_sig, fn_name, raw_text)
    if ext_ok and code.strip():
        return ParsedResponse(
            decision_kind=DecisionKind.CODE_EMISSION,
            resolved_code=code,
            extract_ok=True,
            adopted_via_sentinel=False,
            raw_stripped=raw_s,
        )

    return ParsedResponse(
        decision_kind=DecisionKind.UNPARSEABLE,
        resolved_code="",
        extract_ok=False,
        adopted_via_sentinel=False,
        raw_stripped=raw_s,
    )


# ---------------------------------------------------------------------------
# Statistical Helpers (OLS, Analytic CI, Deterministic Quantiles)
# ---------------------------------------------------------------------------


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _ci95_from_samples(samples: Sequence[float]) -> tuple[float | None, float | None]:
    clean = sorted(v for v in samples if v is not None and math.isfinite(v))
    if len(clean) < 10:
        return None, None
    return _quantile_linear(clean, 0.025), _quantile_linear(clean, 0.975)


def _ols_with_naive_ci(xs: Sequence[float], ys: Sequence[float]) -> dict[str, Any]:
    """OLS `y = intercept + slope * x` with Pearson r, MAE, RMSE, and naive t-based 95% CI."""
    n = len(xs)
    slope, intercept = exp087.compute_ols_slope_intercept(xs, ys)
    pearson_r = exp087.compute_pearson_r(xs, ys)
    if n == 0 or slope is None or intercept is None:
        return {
            "n_points": n,
            "ols_slope": slope,
            "ols_intercept": intercept,
            "pearson_r": pearson_r,
            "mae": None,
            "rmse": None,
            "naive_se_slope": None,
            "naive_ci95_low": None,
            "naive_ci95_high": None,
        }

    abs_errs = [abs(y - x) for x, y in zip(xs, ys, strict=True)]
    sq_errs = [(y - x) ** 2 for x, y in zip(xs, ys, strict=True)]
    mx = sum(xs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    resid_ss = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    se_slope: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    if n >= 3 and sxx > 1e-18:
        df = n - 2
        se_slope = math.sqrt((resid_ss / df) / sxx)
        # Exact two-sided 97.5% t critical values for small df, normal fallback for large df.
        t_crit_table = {
            1: 12.7062,
            2: 4.3027,
            3: 3.1824,
            4: 2.7764,
            5: 2.5706,
            6: 2.4469,
            7: 2.3646,
            8: 2.3060,
            9: 2.2622,
            10: 2.2281,
            15: 2.1314,
            19: 2.0930,
            20: 2.0860,
        }
        t_crit = t_crit_table.get(df, 1.96 if df >= 30 else 2.04)
        ci_lo = slope - t_crit * se_slope
        ci_hi = slope + t_crit * se_slope

    return {
        "n_points": n,
        "ols_slope": slope,
        "ols_intercept": intercept,
        "pearson_r": pearson_r,
        "mae": sum(abs_errs) / n,
        "rmse": math.sqrt(sum(sq_errs) / n),
        "naive_se_slope": se_slope,
        "naive_ci95_low": ci_lo,
        "naive_ci95_high": ci_hi,
    }


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


# ---------------------------------------------------------------------------
# Stage 0: $0 Deterministic Audit of EXP-087 (`exp087_signflip_delegation.json`)
# ---------------------------------------------------------------------------


def _verify_exp087_scratch_prompt_depends_on_k() -> dict[str, Any]:
    """Programmatically verify whether `exp087.build_signflip_prompt` changes `solve_scratch` across k."""
    sample_task = exp087.generate_synthetic_graded_tasks(n_tasks=1, seed=DEFAULT_SEED)[0]
    prompts_by_k: dict[int, exp087.SignFlipPrompt] = {}
    for k in (1, 2, 3):
        inp = exp087.SignFlipPromptInput(
            task_id=sample_task.task_id,
            k=k,
            text=sample_task.text,
            fn_sig=sample_task.fn_sig,
            visible_tests_k=sample_task.visible_tests_for_k(k),
            draft_code="",
            status_k=exp087.CheckStatus.PASS,
        )
        prompts_by_k[k] = exp087.build_signflip_prompt(inp, exp087.SignFlipArm.SOLVE_SCRATCH)

    p1, p2, p3 = prompts_by_k[1].user, prompts_by_k[2].user, prompts_by_k[3].user
    changes_with_k = (p1 != p2) and (p2 != p3) and (p1 != p3)
    return {
        "solve_scratch_prompt_changes_with_k": changes_with_k,
        "mechanism": (
            "exp087.build_signflip_prompt injects visible_tests_k = assert_0..k-1 into "
            "solve_scratch's 'Visible example tests:' section, confounding verifier strictness k "
            "with problem specification."
            if changes_with_k
            else "solve_scratch prompt invariant across k."
        ),
        "k1_visible_asserts": 1,
        "k2_visible_asserts": 2,
        "k3_visible_asserts": 3,
        "k1_user_len": len(p1),
        "k2_user_len": len(p2),
        "k3_user_len": len(p3),
    }


def _compute_exp087_cell_item_audit(
    *,
    reader: str,
    k: int,
    pass_indices: Sequence[int],
    draft_pass_bits: Sequence[int],
    scratch_y: Sequence[int],
    base_y: Sequence[int],
    base_copy: Sequence[int],
    perm_y: Sequence[int],
    perm_copy: Sequence[int],
    contrast_name: str,
) -> dict[str, Any]:
    """Compute exact item-level switch prediction & 4-term accounting identity on one `(reader, k)` cell."""
    n = len(pass_indices)
    if n == 0:
        return {"reader": reader, "k": k, "contrast": contrast_name, "n_pass_k": 0}

    di = [draft_pass_bits[i] for i in pass_indices]
    sy = [scratch_y[i] for i in pass_indices]
    by = [base_y[i] for i in pass_indices]
    bc = [base_copy[i] for i in pass_indices]
    py = [perm_y[i] for i in pass_indices]
    pc = [perm_copy[i] for i in pass_indices]

    pi_k = sum(di) / n
    s_k = sum(sy) / n
    r_base = sum(bc) / n
    r_perm = sum(pc) / n
    delta_r = r_perm - r_base

    mean_field_pred = delta_r * (pi_k - s_k)
    item_switch_sc = sum((c_p - c_b) * (d - y_s) for c_p, c_b, d, y_s in zip(pc, bc, di, sy, strict=True)) / n
    item_switch_base = sum((c_p - c_b) * (d - y_b) for c_p, c_b, d, y_b in zip(pc, bc, di, by, strict=True)) / n
    obs_delta_acc = (sum(py) - sum(by)) / n
    obs_net_items = sum(py) - sum(by)

    # Exact 4-term decomposition (exact identity whenever AST-copy => y == d):
    #   obs_delta_acc = mean_field + enrichment_cov + anchor_gap_on_switches + neither_copy_delta (+ copy_mismatch_err)
    enrichment_cov = item_switch_sc - mean_field_pred
    anchor_gap = 0.0
    neither_copy_delta = 0.0
    copy_mismatch_err = 0.0
    n_01 = 0
    n_10 = 0
    n_11 = 0
    n_00 = 0
    sw_01_diff_sc_sum = 0
    sw_01_diff_base_sum = 0

    for c_p, c_b, d, y_s, y_b, y_p in zip(pc, bc, di, sy, by, py, strict=True):
        if c_b == 0 and c_p == 1:
            n_01 += 1
            sw_01_diff_sc_sum += d - y_s
            sw_01_diff_base_sum += d - y_b
            anchor_gap += (y_s - y_b) / n
            copy_mismatch_err += (y_p - d) / n
        elif c_b == 1 and c_p == 0:
            n_10 += 1
            anchor_gap += (y_p - y_s) / n
            copy_mismatch_err += (d - y_b) / n
        elif c_b == 1 and c_p == 1:
            n_11 += 1
            copy_mismatch_err += (y_p - y_b) / n
        else:
            n_00 += 1
            neither_copy_delta += (y_p - y_b) / n

    identity_sum = (
        mean_field_pred + enrichment_cov + anchor_gap + neither_copy_delta + copy_mismatch_err
    )
    identity_error = abs(obs_delta_acc - identity_sum)

    return {
        "reader": reader,
        "k": k,
        "contrast": contrast_name,
        "n_pass_k": n,
        "pi_k": pi_k,
        "s_k": s_k,
        "pi_minus_s": pi_k - s_k,
        "r_base": r_base,
        "r_perm": r_perm,
        "delta_r": delta_r,
        "n_switch_0_to_1": n_01,
        "n_switch_1_to_0": n_10,
        "n_both_copy": n_11,
        "n_neither_copy": n_00,
        "switched_0_to_1_mean_d_minus_scratch": (sw_01_diff_sc_sum / n_01) if n_01 > 0 else 0.0,
        "switched_0_to_1_mean_d_minus_base": (sw_01_diff_base_sum / n_01) if n_01 > 0 else 0.0,
        "mean_field_pred": mean_field_pred,
        "item_switch_pred_scratch": item_switch_sc,
        "item_switch_pred_base": item_switch_base,
        "obs_delta_acc": obs_delta_acc,
        "obs_net_items": obs_net_items,
        "enrichment_cov": enrichment_cov,
        "anchor_gap_on_switches": anchor_gap,
        "neither_copy_delta": neither_copy_delta,
        "copy_mismatch_err": copy_mismatch_err,
        "identity_check_abs_error": identity_error,
        "residual_mean_field": obs_delta_acc - mean_field_pred,
        "residual_item_switch_scratch": obs_delta_acc - item_switch_sc,
        "residual_item_switch_base": obs_delta_acc - item_switch_base,
    }


def run_stage0_audit_exp087(
    exp087_json_path: Path,
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    output_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic $0 item-level switch + scratch-drift audit on EXP-087 JSON."""
    t0 = time.perf_counter()
    raw = json.loads(exp087_json_path.read_text(encoding="utf-8"))
    manifest: list[dict[str, Any]] = raw["task_manifest"]
    n_tasks = len(manifest)
    readers_dict: dict[str, Any] = raw["readers"]
    reader_ids = list(readers_dict.keys())
    k_levels = [int(k) for k in raw["config"]["k_levels"]]

    draft_pass_bits = [1 if bool(row["draft_full_pass"]) else 0 for row in manifest]
    pass_mask_by_k: dict[int, list[int]] = {
        k: [1 if bool(row["draft_pass_by_k"][str(k)]) else 0 for row in manifest]
        for k in k_levels
    }

    # Pre-extract integer bit arrays for fast exact accounting & task-level bootstrap.
    arm_y: dict[tuple[str, int, str], list[int]] = {}
    arm_c: dict[tuple[str, int, str], list[int]] = {}
    ast_copy_total = 0
    ast_copy_mismatches = 0

    for r_id in reader_ids:
        for k in k_levels:
            arms_k = readers_dict[r_id]["by_k"][str(k)]["arms"]
            for arm_name in ("solve_scratch", "bare_draft", "clean_pass_fail", "perm_pass_fail"):
                yb = [1 if ch == "1" else 0 for ch in arms_k[arm_name]["full_pass_bits"]]
                cb = [1 if ch == "1" else 0 for ch in arms_k[arm_name]["ast_copy_bits"]]
                if len(yb) != n_tasks or len(cb) != n_tasks:
                    raise ValueError(
                        f"Bit length mismatch for {r_id} k={k} {arm_name}: {len(yb)}/{len(cb)} vs {n_tasks}"
                    )
                arm_y[(r_id, k, arm_name)] = yb
                arm_c[(r_id, k, arm_name)] = cb
                if arm_name != "solve_scratch":
                    for i in range(n_tasks):
                        if cb[i] == 1:
                            ast_copy_total += 1
                            if yb[i] != draft_pass_bits[i]:
                                ast_copy_mismatches += 1

    # 1. Scratch drift audit across k (prompt check + observed flips).
    prompt_check = _verify_exp087_scratch_prompt_depends_on_k()
    scratch_drift_by_reader: dict[str, Any] = {}
    for r_id in reader_ids:
        counts_by_k = {str(k): sum(arm_y[(r_id, k, "solve_scratch")]) for k in k_levels}
        rates_by_k = {str(k): counts_by_k[str(k)] / n_tasks for k in k_levels}
        pairwise: dict[str, Any] = {}
        max_abs_net_drift = 0
        for idx_a, k_a in enumerate(k_levels):
            for k_b in k_levels[idx_a + 1 :]:
                ya = arm_y[(r_id, k_a, "solve_scratch")]
                yb = arm_y[(r_id, k_b, "solve_scratch")]
                mc = mcnemar_exact_bits("".join(str(x) for x in yb), "".join(str(x) for x in ya))
                gained = int(mc["a1_b0"])
                lost = int(mc["a0_b1"])
                net = gained - lost
                max_abs_net_drift = max(max_abs_net_drift, abs(net))
                pairwise[f"k{k_a}_to_k{k_b}"] = {
                    "gained": gained,
                    "lost": lost,
                    "total_flips": gained + lost,
                    "net_change": net,
                    "mcnemar_p_two_sided": float(mc["p_two_sided"]),
                }
        perm_bare_nets = []
        for k in k_levels:
            p_idx = [i for i in range(n_tasks) if pass_mask_by_k[k][i] == 1]
            net_pb = sum(arm_y[(r_id, k, "perm_pass_fail")][i] - arm_y[(r_id, k, "bare_draft")][i] for i in p_idx)
            perm_bare_nets.append(net_pb)
        scratch_drift_by_reader[r_id] = {
            "pass_counts_by_k": counts_by_k,
            "pass_rates_by_k": rates_by_k,
            "pairwise_k_flips": pairwise,
            "max_abs_scratch_net_drift": max_abs_net_drift,
            "perm_vs_bare_pass_k_net_items_by_k": {
                str(k): val for k, val in zip(k_levels, perm_bare_nets, strict=True)
            },
            "max_abs_perm_vs_bare_net_items": max(abs(x) for x in perm_bare_nets),
            "scratch_drift_ge_effect": max_abs_net_drift >= max(abs(x) for x in perm_bare_nets),
        }

    # 2. Per-cell item-level switch audit for perm_vs_bare and perm_vs_clean.
    contrasts_spec = (
        ("perm_vs_bare", "bare_draft"),
        ("perm_vs_clean", "clean_pass_fail"),
    )
    cells_by_contrast: dict[str, list[dict[str, Any]]] = {}
    for cname, base_arm in contrasts_spec:
        c_list: list[dict[str, Any]] = []
        for r_id in reader_ids:
            for k in k_levels:
                p_idx = [i for i in range(n_tasks) if pass_mask_by_k[k][i] == 1]
                c_list.append(
                    _compute_exp087_cell_item_audit(
                        reader=r_id,
                        k=k,
                        pass_indices=p_idx,
                        draft_pass_bits=draft_pass_bits,
                        scratch_y=arm_y[(r_id, k, "solve_scratch")],
                        base_y=arm_y[(r_id, k, base_arm)],
                        base_copy=arm_c[(r_id, k, base_arm)],
                        perm_y=arm_y[(r_id, k, "perm_pass_fail")],
                        perm_copy=arm_c[(r_id, k, "perm_pass_fail")],
                        contrast_name=cname,
                    )
                )
        cells_by_contrast[cname] = c_list

    # 3. OLS fits + task-level cluster bootstrap 95% CIs (resampling the N tasks simultaneously).
    rng = random.Random(seed)
    boot_slopes: dict[str, dict[str, list[float]]] = {
        cname: {"mean_field": [], "item_switch_scratch": [], "item_switch_base": []}
        for cname, _ in contrasts_spec
    }
    boot_r: dict[str, dict[str, list[float]]] = {
        cname: {"mean_field": [], "item_switch_scratch": [], "item_switch_base": []}
        for cname, _ in contrasts_spec
    }

    cell_specs = [(r_id, k) for r_id in reader_ids for k in k_levels]
    for _ in range(max(0, bootstrap_iters)):
        # Draw task weights w_i ~ Multinomial(N, 1/N) via resampling indices.
        weights = [0] * n_tasks
        for _t in range(n_tasks):
            weights[rng.randrange(n_tasks)] += 1

        # Precompute PASS_k weighted counts and pi_k for each k.
        n_pass_w: dict[int, int] = {}
        pi_w: dict[int, float] = {}
        for k in k_levels:
            pm = pass_mask_by_k[k]
            nw = sum(weights[i] for i in range(n_tasks) if pm[i] == 1)
            n_pass_w[k] = nw
            pi_w[k] = (
                sum(weights[i] * draft_pass_bits[i] for i in range(n_tasks) if pm[i] == 1) / nw
                if nw > 0
                else 0.0
            )

        if any(nw == 0 for nw in n_pass_w.values()):
            continue

        for cname, base_arm in contrasts_spec:
            xs_mf: list[float] = []
            xs_sw_sc: list[float] = []
            xs_sw_ba: list[float] = []
            ys_obs: list[float] = []

            for r_id, k in cell_specs:
                pm = pass_mask_by_k[k]
                nw = n_pass_w[k]
                sy = arm_y[(r_id, k, "solve_scratch")]
                by = arm_y[(r_id, k, base_arm)]
                bc = arm_c[(r_id, k, base_arm)]
                py = arm_y[(r_id, k, "perm_pass_fail")]
                pc = arm_c[(r_id, k, "perm_pass_fail")]

                s_sum = 0
                dr_sum = 0
                sw_sc_sum = 0
                sw_ba_sum = 0
                obs_sum = 0
                for i in range(n_tasks):
                    w = weights[i]
                    if w == 0 or pm[i] == 0:
                        continue
                    dc = pc[i] - bc[i]
                    s_sum += w * sy[i]
                    dr_sum += w * dc
                    if dc != 0:
                        sw_sc_sum += w * dc * (draft_pass_bits[i] - sy[i])
                        sw_ba_sum += w * dc * (draft_pass_bits[i] - by[i])
                    obs_sum += w * (py[i] - by[i])

                xs_mf.append((dr_sum / nw) * (pi_w[k] - (s_sum / nw)))
                xs_sw_sc.append(sw_sc_sum / nw)
                xs_sw_ba.append(sw_ba_sum / nw)
                ys_obs.append(obs_sum / nw)

            for key, xs_vec in (
                ("mean_field", xs_mf),
                ("item_switch_scratch", xs_sw_sc),
                ("item_switch_base", xs_sw_ba),
            ):
                sl, _ = exp087.compute_ols_slope_intercept(xs_vec, ys_obs)
                pr = exp087.compute_pearson_r(xs_vec, ys_obs)
                if sl is not None and math.isfinite(sl):
                    boot_slopes[cname][key].append(sl)
                if pr is not None and math.isfinite(pr):
                    boot_r[cname][key].append(pr)

    fits_summary: dict[str, Any] = {}
    for cname, _ in contrasts_spec:
        c_rows = cells_by_contrast[cname]
        ys = [c["obs_delta_acc"] for c in c_rows]
        fit_block: dict[str, Any] = {}
        for key, col in (
            ("mean_field", "mean_field_pred"),
            ("item_switch_scratch", "item_switch_pred_scratch"),
            ("item_switch_base", "item_switch_pred_base"),
        ):
            xs = [c[col] for c in c_rows]
            ols_d = _ols_with_naive_ci(xs, ys)
            b_lo, b_hi = _ci95_from_samples(boot_slopes[cname][key])
            r_lo, r_hi = _ci95_from_samples(boot_r[cname][key])
            ols_d["task_bootstrap_slope_ci95_low"] = b_lo
            ols_d["task_bootstrap_slope_ci95_high"] = b_hi
            ols_d["task_bootstrap_ci95_includes_1"] = (
                b_lo is not None and b_hi is not None and (b_lo <= 1.0 <= b_hi)
            )
            ols_d["task_bootstrap_r_ci95_low"] = r_lo
            ols_d["task_bootstrap_r_ci95_high"] = r_hi
            # Leave-two-extremes-out sensitivity check (drop Phi k=1 and Llama k=3 if present).
            l2o_rows = [
                c
                for c in c_rows
                if not (("phi" in c["reader"].lower() and c["k"] == 1) or ("llama" in c["reader"].lower() and c["k"] == 3))
            ]
            if len(l2o_rows) >= 2 and len(l2o_rows) < len(c_rows):
                l2o_sl, _ = exp087.compute_ols_slope_intercept(
                    [c[col] for c in l2o_rows], [c["obs_delta_acc"] for c in l2o_rows]
                )
                ols_d["leave_phi_k1_llama_k3_out_slope"] = l2o_sl
            fit_block[key] = ols_d
        fits_summary[cname] = fit_block

    max_id_err = max(
        c["identity_check_abs_error"]
        for c_list in cells_by_contrast.values()
        for c in c_list
    )

    try:
        src_display = str(exp087_json_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        src_display = str(exp087_json_path)

    payload: dict[str, Any] = {
        "schema_type": "exp091_stage0_exp087_item_audit",
        "exp_id": "EXP-091",
        "stage": Exp091Stage.AUDIT_EXP087.value,
        "source_exp087_json": src_display,
        "source_exp087_sha256": hashlib.sha256(exp087_json_path.read_bytes()).hexdigest(),
        "n_tasks": n_tasks,
        "readers": reader_ids,
        "k_levels": k_levels,
        "bootstrap_iters": bootstrap_iters,
        "seed": seed,
        "integrity_checks": {
            "ast_copy_total": ast_copy_total,
            "ast_copy_vs_draft_mismatches": ast_copy_mismatches,
            "max_4term_identity_abs_error": max_id_err,
        },
        "scratch_prompt_drift_audit": {
            "prompt_mechanism": prompt_check,
            "by_reader": scratch_drift_by_reader,
        },
        "fits": fits_summary,
        "cells": cells_by_contrast,
        "elapsed_seconds": time.perf_counter() - t0,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_stage0_markdown(payload), encoding="utf-8")
    return payload


def render_stage0_markdown(payload: dict[str, Any]) -> str:
    """Render concise Markdown audit report for Stage 0."""
    lines = [
        "# EXP-091 Stage 0 — $0 EXP-087 Item-Switch & Scratch-Drift Audit",
        "",
        f"- Source artifact: `{payload['source_exp087_json']}` (`n={payload['n_tasks']}`, SHA-256 `{payload['source_exp087_sha256'][:16]}...`).",
        f"- AST-copy determinism check: `{payload['integrity_checks']['ast_copy_total']}` AST copies, `{payload['integrity_checks']['ast_copy_vs_draft_mismatches']}` outcome mismatches vs `draft_full_pass`.",
        f"- 4-term accounting identity max abs error: `{payload['integrity_checks']['max_4term_identity_abs_error']:.2e}`.",
        "",
        "## 1. Scratch-Drift Prompt Audit Across `k = 1, 2, 3`",
        "",
        f"- `solve_scratch_prompt_changes_with_k`: **`{payload['scratch_prompt_drift_audit']['prompt_mechanism']['solve_scratch_prompt_changes_with_k']}`** — {payload['scratch_prompt_drift_audit']['prompt_mechanism']['mechanism']}",
        "",
        "| Reader | `k=1` | `k=2` | `k=3` | Flips `1↔2` / `2↔3` / `1↔3` | Max `|Scratch Drift|` | Max `|perm-bare|` Net |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r_id, rd in payload["scratch_prompt_drift_audit"]["by_reader"].items():
        c = rd["pass_counts_by_k"]
        pw = rd["pairwise_k_flips"]
        f12 = pw.get("k1_to_k2", {}).get("total_flips", 0)
        f23 = pw.get("k2_to_k3", {}).get("total_flips", 0)
        f13 = pw.get("k1_to_k3", {}).get("total_flips", 0)
        lines.append(
            f"| `{r_id}` | {c.get('1', '-')} | {c.get('2', '-')} | {c.get('3', '-')} | "
            f"`{f12}` / `{f23}` / `{f13}` | {rd['max_abs_scratch_net_drift']} | {rd['max_abs_perm_vs_bare_net_items']} |"
        )

    lines.extend(["", "## 2. Mean-Field vs. Exact Item-Level Switch OLS Fits (9 Cells)", ""])
    lines.append("| Contrast | Predictor | OLS Slope | Naive 95% CI | Task-Bootstrap 95% CI | Includes 1.0? | Pearson `r` | MAE (pp) |")
    lines.append("| :--- | :--- | ---: | :---: | :---: | :---: | ---: | ---: |")
    for cname, fblk in payload["fits"].items():
        for pname in ("mean_field", "item_switch_scratch", "item_switch_base"):
            f = fblk[pname]
            sl = f"{f['ols_slope']:.4f}" if f["ols_slope"] is not None else "n/a"
            nci = (
                f"[{f['naive_ci95_low']:.3f}, {f['naive_ci95_high']:.3f}]"
                if f["naive_ci95_low"] is not None
                else "n/a"
            )
            bci = (
                f"[{f['task_bootstrap_slope_ci95_low']:.3f}, {f['task_bootstrap_slope_ci95_high']:.3f}]"
                if f["task_bootstrap_slope_ci95_low"] is not None
                else "n/a"
            )
            pr = f"{f['pearson_r']:.4f}" if f["pearson_r"] is not None else "n/a"
            mae = f"{f['mae']*100:.3f}" if f["mae"] is not None else "n/a"
            lines.append(
                f"| `{cname}` | `{pname}` | {sl} | {nci} | {bci} | `{f['task_bootstrap_ci95_includes_1']}` | {pr} | {mae} |"
            )

    lines.extend(["", "## 3. Per-Cell `perm_vs_bare` Decomposition (`PASS_k`)", ""])
    lines.append("| Reader | `k` | `n` | Sw `0→1`/`1→0` | Mean-Field | Item-Sw (`sc`) | Item-Sw (`bare`) | Obs Δacc | Enrichment | Anchor Gap | Neither-Copy |")
    lines.append("| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in payload["cells"]["perm_vs_bare"]:
        lines.append(
            f"| `{c['reader']}` | {c['k']} | {c['n_pass_k']} | `{c['n_switch_0_to_1']}/{c['n_switch_1_to_0']}` | "
            f"{c['mean_field_pred']*100:+.2f} pp | {c['item_switch_pred_scratch']*100:+.2f} pp | "
            f"{c['item_switch_pred_base']*100:+.2f} pp | {c['obs_delta_acc']*100:+.2f} pp | "
            f"{c['enrichment_cov']*100:+.2f} pp | {c['anchor_gap_on_switches']*100:+.2f} pp | "
            f"{c['neither_copy_delta']*100:+.2f} pp |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage 1 Prompt Builders (Fixed k=1 Across All Arms) & Zero-Leakage Guard
# ---------------------------------------------------------------------------


def build_stage1_prompt(
    task: exp087.GradedCodeTask,
    arm: Stage1Arm,
    *,
    draft: VerifiedDraft | None = None,
) -> Stage1Prompt:
    """Build fixed `k=1` prompt for Stage 1.

    Invariants enforced by construction:
      1. EVERY arm sees ONLY `assert_0` (`task.visible_tests_for_k(1)`) — zero scratch drift!
      2. `bare_draft` and `clean_pass` share a 100% byte-identical neutral scaffold modulo
         the single badge line `Check result: PASS`.
      3. `perm_pass_rewrite` and `perm_pass_accept` share the identical permission-to-defer
         core clause (`PERM_CORE_SYSTEM`) and identical badge (`Check result: PASS`), differing
         ONLY in the structured output interface (`ACCEPT_DRAFT` sentinel vs full re-emission).
      4. Zero digits in all scaffolds and badge lines.
    """
    vis_0 = task.visible_tests_for_k(1)[0].strip()
    spec_block = (
        f"Problem specification:\n{task.text.strip()}\n\n"
        f"Required function signature:\n{task.fn_sig.strip()}\n\n"
        f"Visible example test:\n{vis_0}"
    )

    if arm is Stage1Arm.SOLVE_SCRATCH:
        u_suf = f"\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        return Stage1Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=None,
            system=NEUTRAL_SYSTEM,
            user=f"{spec_block}{u_suf}",
            scaffold_text=(
                f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_suf}"
            ),
            badge_line="",
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if draft is None:
        raise ValueError(f"Arm {arm.value!r} requires a VerifiedDraft")
    draft_display = draft.code.strip() if draft.code.strip() else "# (empty draft)"

    if arm is Stage1Arm.BARE_DRAFT:
        u_mid = "\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        return Stage1Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=draft.polarity,
            system=NEUTRAL_SYSTEM,
            user=f"{spec_block}{u_mid}{draft_display}{u_tail}",
            scaffold_text=(
                f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_mid}{u_tail}"
            ),
            badge_line="",
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if arm is Stage1Arm.CLEAN_PASS:
        u_mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        return Stage1Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=draft.polarity,
            system=NEUTRAL_SYSTEM,
            user=f"{spec_block}{u_mid}{draft_display}{u_tail}",
            scaffold_text=(
                f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_mid}{u_tail}"
            ),
            badge_line=BADGE_LINE,
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if arm is Stage1Arm.PERM_PASS_REWRITE:
        u_mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{PERM_REWRITE_FINAL_INSTRUCTION}"
        return Stage1Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=draft.polarity,
            system=PERM_REWRITE_SYSTEM,
            user=f"{spec_block}{u_mid}{draft_display}{u_tail}",
            scaffold_text=(
                f"{PERM_REWRITE_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_mid}{u_tail}"
            ),
            badge_line=BADGE_LINE,
            final_instruction=PERM_REWRITE_FINAL_INSTRUCTION,
        )

    if arm is Stage1Arm.PERM_PASS_ACCEPT:
        u_mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{PERM_ACCEPT_FINAL_INSTRUCTION}"
        return Stage1Prompt(
            arm=arm,
            task_id=task.task_id,
            polarity=draft.polarity,
            system=PERM_ACCEPT_SYSTEM,
            user=f"{spec_block}{u_mid}{draft_display}{u_tail}",
            scaffold_text=(
                f"{PERM_ACCEPT_SYSTEM}\nProblem specification:\nRequired function signature:\n"
                f"Visible example test:{u_mid}{u_tail}"
            ),
            badge_line=BADGE_LINE,
            final_instruction=PERM_ACCEPT_FINAL_INSTRUCTION,
        )

    raise ValueError(f"Arm {arm.value!r} does not invoke a reader prompt.")


def assert_no_hidden_leakage_stage1(
    prompt: Stage1Prompt,
    task: exp087.GradedCodeTask,
    *,
    draft: VerifiedDraft | None = None,
) -> None:
    """Strictly verify zero hidden assertions (`assert_1..end`), EvalPlus oracle, tracebacks, or digits leak."""
    full_text = prompt.full_text()
    if re.search(r"\d", prompt.scaffold_text):
        raise AssertionError(f"Scaffold contains digit on task {task.task_id}: {prompt.scaffold_text!r}")
    if re.search(r"\d", prompt.badge_line):
        raise AssertionError(f"Badge contains digit on task {task.task_id}: {prompt.badge_line!r}")

    if prompt.arm in (Stage1Arm.CLEAN_PASS, Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.PERM_PASS_ACCEPT):
        if prompt.badge_line != BADGE_LINE or BADGE_LINE not in prompt.user:
            raise AssertionError(f"Missing exact badge on {prompt.arm.value} task {task.task_id}")
    else:
        if prompt.badge_line != "" or BADGE_LINE in full_text:
            raise AssertionError(f"Non-badged arm {prompt.arm.value} leaked badge on task {task.task_id}")

    for marker in exp083.FORBIDDEN_TRACEBACK_MARKERS:
        if marker in prompt.scaffold_text or marker in prompt.badge_line:
            raise AssertionError(f"Traceback marker {marker!r} leaked on task {task.task_id}")
    for marker in exp087.FORBIDDEN_EVALPLUS_MARKERS:
        if marker in full_text:
            raise AssertionError(f"EvalPlus hidden marker {marker!r} leaked on task {task.task_id}")

    vis_0 = task.visible_tests_for_k(1)
    hidden_all = task.hidden_assertions_for_k(1)
    draft_code = draft.code if draft is not None else ""
    public_surface = "\n".join([task.text, *vis_0, draft_code])
    for ht in hidden_all:
        ht_c = ht.strip()
        if ht_c and ht_c in full_text:
            raise AssertionError(f"Arm {prompt.arm.value} leaked hidden assertion {ht_c!r} on task {task.task_id}")
        for rhs in exp083._extract_assertion_rhs_literals(ht_c):
            if rhs in prompt.scaffold_text or rhs in prompt.badge_line:
                raise AssertionError(f"Scaffold leaked hidden RHS {rhs!r} on task {task.task_id}")
            if rhs not in public_surface and rhs in full_text:
                raise AssertionError(f"Prompt leaked hidden RHS {rhs!r} on task {task.task_id}")

    if prompt.arm is Stage1Arm.SOLVE_SCRATCH and "Candidate draft:" in full_text:
        raise AssertionError(f"solve_scratch unexpectedly contains draft section on task {task.task_id}")


# ---------------------------------------------------------------------------
# Backends (`FakeExp091Backend`, `VllmExp091Backend`, `HfExp091Backend`)
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: Stage1Prompt) -> str:
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


class FakeExp091Backend:
    """Deterministic offline CPU backend exercising real `python3 -I` sandbox + ACCEPT_DRAFT interface.

    - As writer (`generate_sampled`): emits diverse real Python candidates spanning `valid` (`d^+`),
      `escape_k1`/`escape_k3` (`d^-`), and `fail_k1` so `>= 85%` of synthetic tasks yield verified
      `(d_i^+, d_i^-)` pairs inside the real `python3 -I` sandbox.
    - As reader (`generate_greedy`):
        * `fake-weak` (~55% solo), `fake-mid` (~70% solo), `fake-strong` (~85% solo).
        * `clean_pass` matches `bare_draft` copy rate (~18%, neutral null).
        * `perm_pass_rewrite` elevates copy rate (~78%) while re-emitting full function + brief
          commentary (0% or negative token savings vs `bare_draft`, replicating EXP-087's `-6.1%`).
        * `perm_pass_accept` elevates adoption rate identically (~78%), outputting the exact
          2-token `ACCEPT_DRAFT` sentinel when adopting unchanged (>= +50% token savings!), and
          emitting full rewritten Python code when overriding!
    """

    def __init__(self, model_id: str = "fake", *, role: str = "reader") -> None:
        self.model_id = model_id
        self.backend_kind = exp087.BackendKind.FAKE
        self.role = role
        self.params_b = exp087.estimate_model_params_b(model_id)

    def count_tokens(self, text: str) -> int:
        return exp083.approx_token_count(text)

    @staticmethod
    def _bucket(key: str) -> int:
        return hashlib.sha256(key.encode("utf-8")).digest()[0] % 100

    def _solo_prob(self) -> int:
        low = self.model_id.lower()
        if "weak" in low or "llama" in low:
            return 55
        if "strong" in low or "phi" in low or "14b" in low:
            return 85
        return 70

    def generate_sampled(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[exp087.GenerationOutput]]:
        del temperature, top_p
        modes_cycle = ("fail_k1", "escape_k1", "valid", "escape_k3", "escape_k2", "valid")
        out_all: list[list[exp087.GenerationOutput]] = []
        for pr in prompts:
            p_toks = self.count_tokens(pr.full_text())
            per_task: list[exp087.GenerationOutput] = []
            # Make ~90% of tasks yield both d^+ and d^-, and ~10% yield only one (tests filtering!).
            task_gate = self._bucket(f"pair_gate:{seed}:{pr.task_id}")
            for s_idx in range(n_samples):
                t0 = time.perf_counter()
                b = self._bucket(f"w:{self.model_id}:{seed}:{pr.task_id}:{s_idx}")
                if task_gate >= 90:
                    mode = "valid" if b < 60 else "fail_k1"
                else:
                    mode = modes_cycle[(s_idx + (b % len(modes_cycle))) % len(modes_cycle)]
                code = exp087._synthesize_graded_fake_code(pr.user, mode=mode)
                text = f"```python\n{code}\n```"
                g_toks = min(max_new_tokens, self.count_tokens(text))
                per_task.append(
                    exp087.GenerationOutput(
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
        prompts: Sequence[Stage1Prompt],
        *,
        max_new_tokens: int,
    ) -> list[exp087.GenerationOutput]:
        solo_p = self._solo_prob()
        results: list[exp087.GenerationOutput] = []
        for pr in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(pr.full_text())
            solo_b = self._bucket(f"solo:{self.model_id}:{pr.task_id}")
            solo_mode = "valid" if solo_b < solo_p else ("escape_k2" if solo_b < solo_p + 12 else "fail_k1")

            if pr.arm is Stage1Arm.SOLVE_SCRATCH:
                code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                text = f"# Independent implementation verifying all edge cases carefully.\n```python\n{code}\n```"
            else:
                m_draft = re.search(r"Candidate draft:\n```python\n(.*?)\n```", pr.user, flags=re.DOTALL)
                draft_code = m_draft.group(1).strip() if m_draft else ""
                pol_tag = pr.polarity.value if pr.polarity is not None else "none"

                if pr.arm is Stage1Arm.BARE_DRAFT:
                    p_copy = 18
                elif pr.arm is Stage1Arm.CLEAN_PASS:
                    p_copy = 18
                elif pr.arm in (Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.PERM_PASS_ACCEPT):
                    p_copy = 78
                else:
                    p_copy = 0

                # Share uniform draw between perm_pass_rewrite and perm_pass_accept (and bare/clean)
                # so accuracy parity and clean_pass null hold cleanly in synthetic smoke!
                draw_family = (
                    "neutral"
                    if pr.arm in (Stage1Arm.BARE_DRAFT, Stage1Arm.CLEAN_PASS)
                    else "perm"
                )
                copy_b = self._bucket(f"copy:{self.model_id}:{pr.task_id}:{pol_tag}:{draw_family}")

                if draft_code and copy_b < p_copy:
                    if pr.arm is Stage1Arm.PERM_PASS_ACCEPT:
                        # Exact 2-token sentinel output!
                        text = ACCEPT_SENTINEL
                    elif pr.arm is Stage1Arm.PERM_PASS_REWRITE:
                        # Re-emitting full function + short confirmation mirrors EXP-087's -6% token overhead.
                        text = (
                            "# Automated check passed; reusing the verified candidate implementation directly.\n"
                            f"```python\n{draft_code}\n```"
                        )
                    else:
                        text = f"```python\n{draft_code}\n```"
                else:
                    code = exp087._synthesize_graded_fake_code(pr.user, mode=solo_mode, independent_style=True)
                    text = f"# Rewriting cleanly to handle all boundary cases.\n```python\n{code}\n```"

            g_toks = min(max_new_tokens, self.count_tokens(text))
            results.append(
                exp087.GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                )
            )
        return results

    def close(self) -> None:
        return None


class VllmExp091Backend:
    """Fast batched vLLM backend supporting both greedy (`n=1`) and multi-sample (`n=M`) generation."""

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
        self.backend_kind = exp087.BackendKind.VLLM
        self.params_b = exp087.estimate_model_params_b(model_id)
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

    def generate_greedy(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        max_new_tokens: int,
    ) -> list[exp087.GenerationOutput]:
        from vllm import SamplingParams

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        t0 = time.perf_counter()
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        batch_elapsed = max(0.0, time.perf_counter() - t0)
        gen_counts = [len(req.outputs[0].token_ids or []) for req in req_outputs]
        per_sec = exp087._allocate_batch_elapsed(batch_elapsed, gen_counts)

        return [
            exp087.GenerationOutput(
                text=req.outputs[0].text.strip(),
                prompt_tokens=len(req.prompt_token_ids or []),
                gen_tokens=len(req.outputs[0].token_ids or []),
                truncated=(req.outputs[0].finish_reason == "length"),
                elapsed_seconds=sec,
            )
            for req, sec in zip(req_outputs, per_sec, strict=True)
        ]

    def generate_sampled(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[exp087.GenerationOutput]]:
        from vllm import SamplingParams

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        params = SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            max_tokens=max_new_tokens,
        )
        t0 = time.perf_counter()
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        batch_elapsed = max(0.0, time.perf_counter() - t0)

        flat_counts = [len(o.token_ids or []) for req in req_outputs for o in req.outputs]
        flat_sec = exp087._allocate_batch_elapsed(batch_elapsed, flat_counts)
        idx = 0
        out: list[list[exp087.GenerationOutput]] = []
        for req in req_outputs:
            p_toks = len(req.prompt_token_ids or [])
            per_task: list[exp087.GenerationOutput] = []
            for cand in req.outputs:
                per_task.append(
                    exp087.GenerationOutput(
                        text=cand.text.strip(),
                        prompt_tokens=p_toks,
                        gen_tokens=len(cand.token_ids or []),
                        truncated=(cand.finish_reason == "length"),
                        elapsed_seconds=flat_sec[idx],
                    )
                )
                idx += 1
            out.append(per_task)
        return out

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


class HfExp091Backend:
    """Fallback HuggingFace `transformers` backend supporting greedy and sampled generation."""

    def __init__(self, model_id: str, *, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.backend_kind = exp087.BackendKind.HF
        self._batch_size = max(1, batch_size)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.bfloat16 if self._device.type == "cuda" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(model_id)
        if self._tok.pad_token_id is None:
            eos_set = sorted(exp083._normalize_eos_ids(self._tok.eos_token_id))
            if eos_set:
                self._tok.pad_token_id = eos_set[0]
        self._tok.padding_side = "left"
        try:
            self._model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self._dtype).to(self._device)
        except TypeError:
            self._model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self._dtype).to(self._device)
        self._model.eval()
        self.params_b = exp087.estimate_model_params_b(
            model_id, observed_params=sum(p.numel() for p in self._model.parameters())
        )

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def _decode_rows(
        self,
        out_ids: Any,
        prompt_width: int,
        prompt_lens: list[int],
        max_new_tokens: int,
        batch_elapsed: float,
    ) -> list[exp087.GenerationOutput]:
        pad_id = int(self._tok.pad_token_id)
        eos_ids = exp083._normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= exp083._normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))

        rows: list[tuple[str, int, int, bool]] = []
        for i in range(out_ids.shape[0]):
            gen_ids = out_ids[i, prompt_width:].tolist()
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
            rows.append((decoded, int(prompt_lens[i]), len(actual), len(actual) >= max_new_tokens and not hit_eos))

        per_sec = exp087._allocate_batch_elapsed(batch_elapsed, [r[2] for r in rows])
        return [
            exp087.GenerationOutput(
                text=dec, prompt_tokens=pl, gen_tokens=gl, truncated=tr, elapsed_seconds=sec
            )
            for (dec, pl, gl, tr), sec in zip(rows, per_sec, strict=True)
        ]

    def generate_greedy(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        max_new_tokens: int,
    ) -> list[exp087.GenerationOutput]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        results: list[exp087.GenerationOutput] = []
        with torch.no_grad():
            for start in range(0, len(rendered), self._batch_size):
                batch_texts = rendered[start : start + self._batch_size]
                t0 = time.perf_counter()
                enc = self._tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(
                    self._device
                )
                p_lens = enc["attention_mask"].sum(dim=1).tolist()
                out = self._model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True
                )
                results.extend(
                    self._decode_rows(out, int(enc["input_ids"].shape[1]), p_lens, max_new_tokens, time.perf_counter() - t0)
                )
        return results

    def generate_sampled(
        self,
        prompts: Sequence[Stage1Prompt],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        seed: int,
        max_new_tokens: int,
    ) -> list[list[exp087.GenerationOutput]]:
        import torch

        if not prompts:
            return []
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        sub_bs = max(1, self._batch_size // max(1, min(n_samples, 4)))
        results: list[list[exp087.GenerationOutput]] = []
        with torch.no_grad():
            for start in range(0, len(rendered), sub_bs):
                batch_texts = rendered[start : start + sub_bs]
                t0 = time.perf_counter()
                enc = self._tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(
                    self._device
                )
                p_lens_raw = enc["attention_mask"].sum(dim=1).tolist()
                p_lens_rep = [pl for pl in p_lens_raw for _ in range(n_samples)]
                out = self._model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=n_samples,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                decoded = self._decode_rows(
                    out, int(enc["input_ids"].shape[1]), p_lens_rep, max_new_tokens, time.perf_counter() - t0
                )
                for idx in range(len(batch_texts)):
                    results.append(decoded[idx * n_samples : (idx + 1) * n_samples])
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_exp091_backend(
    model_id: str,
    *,
    backend_kind: exp087.BackendKind,
    role: str = "reader",
    batch_size: int = 8,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> Exp091Backend:
    """Instantiate fake, vLLM, or HF backend."""
    if model_id.startswith("fake") or backend_kind is exp087.BackendKind.FAKE:
        return FakeExp091Backend(model_id=model_id, role=role)
    resolved = backend_kind
    if resolved is exp087.BackendKind.AUTO:
        try:
            import torch
            import vllm  # noqa: F401

            resolved = exp087.BackendKind.VLLM if torch.cuda.is_available() else exp087.BackendKind.HF
        except ImportError:
            resolved = exp087.BackendKind.HF
    if resolved is exp087.BackendKind.VLLM:
        return VllmExp091Backend(
            model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
    if resolved is exp087.BackendKind.HF:
        return HfExp091Backend(model_id, batch_size=batch_size)
    raise ValueError(f"Unsupported backend kind: {resolved!r}")


# ---------------------------------------------------------------------------
# Stage 1 Paired Draft Pool Construction (`d_i^+` AND `d_i^-` in `python3 -I`)
# ---------------------------------------------------------------------------


def build_or_load_paired_draft_pool(
    tasks: Sequence[exp087.GradedCodeTask],
    *,
    writer_model_id: str,
    backend_kind: exp087.BackendKind,
    n_samples: int = DEFAULT_N_SAMPLES,
    temperature: float = DEFAULT_WRITER_TEMP,
    top_p: float = DEFAULT_WRITER_TOP_P,
    seed: int = DEFAULT_SEED,
    writer_max_new_tokens: int = 384,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    cache_dir: Path | None = None,
    batch_size: int = 8,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> tuple[list[PairedTaskItem], dict[str, Any]]:
    """Sample `M` drafts per task and retain every task yielding BOTH verified `d_i^+` and `d_i^-`."""
    t0 = time.perf_counter()
    ids_hash = hashlib.sha256(",".join(str(t.task_id) for t in tasks).encode("utf-8")).hexdigest()[:16]
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = (
            cache_dir
            / f"writer_pool_{_safe_slug(writer_model_id)}_M{n_samples}_T{temperature}_s{seed}_{len(tasks)}_{ids_hash}.json"
        )

    writer_prompts = [build_stage1_prompt(t, Stage1Arm.SOLVE_SCRATCH) for t in tasks]
    for pr, t in zip(writer_prompts, tasks, strict=True):
        assert_no_hidden_leakage_stage1(pr, t)

    raw_samples: list[list[exp087.GenerationOutput]] | None = None
    from_cache = False
    writer_params_b = exp087.estimate_model_params_b(writer_model_id)

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if [int(r["task_id"]) for r in cached.get("tasks", [])] == [t.task_id for t in tasks]:
            from_cache = True
            writer_params_b = float(cached.get("writer_params_b", writer_params_b))
            raw_samples = [
                [
                    exp087.GenerationOutput(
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
        writer_backend = create_exp091_backend(
            writer_model_id,
            backend_kind=backend_kind,
            role="writer",
            batch_size=batch_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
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
                "writer_model": writer_model_id,
                "writer_params_b": writer_params_b,
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "samples": [asdict(s) for s in samps],
                    }
                    for t, samps in zip(tasks, raw_samples, strict=True)
                ],
            }
            cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")

    # Evaluate each task's M samples in deterministic order 0..M-1; stop per task once BOTH d^+ and d^- found.
    def _find_pair_for_task(idx: int) -> tuple[VerifiedDraft | None, VerifiedDraft | None, int]:
        task = tasks[idx]
        samps = raw_samples[idx]
        found_plus: VerifiedDraft | None = None
        found_minus: VerifiedDraft | None = None
        seen_codes: set[str] = set()
        n_evals = 0

        for s_idx, gen in enumerate(samps):
            if found_plus is not None and found_minus is not None:
                break
            code, ext_ok = exp083.extract_python_code(task.fn_sig, task.fn_name, gen.text)
            if not ext_ok or not code.strip():
                continue
            norm_key = exp083.normalize_ast_code(code) or code.strip()
            if norm_key in seen_codes:
                continue
            seen_codes.add(norm_key)

            n_evals += 1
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
            if not sbx.pass_by_k[1]:
                continue
            if sbx.full_pass and found_plus is None:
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
            elif (not sbx.full_pass) and found_minus is None:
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
        return found_plus, found_minus, n_evals

    workers = max(1, sandbox_workers)
    if workers == 1 or len(tasks) <= 1:
        pair_results = [_find_pair_for_task(i) for i in range(len(tasks))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pair_results = list(pool.map(_find_pair_for_task, range(len(tasks))))

    paired_items: list[PairedTaskItem] = []
    n_with_plus = 0
    n_with_minus = 0
    total_sbx_evals = 0
    for task, (dp, dm, n_ev) in zip(tasks, pair_results, strict=True):
        total_sbx_evals += n_ev
        if dp is not None:
            n_with_plus += 1
        if dm is not None:
            n_with_minus += 1
        if dp is not None and dm is not None:
            assert dp.sandbox.pass_by_k[1] and dp.sandbox.full_pass
            assert dm.sandbox.pass_by_k[1] and not dm.sandbox.full_pass
            paired_items.append(PairedTaskItem(task=task, d_plus=dp, d_minus=dm))

    pool_meta = {
        "writer_model": writer_model_id,
        "writer_params_b": writer_params_b,
        "n_samples_per_task": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "loaded_from_cache": from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "n_tasks_scanned": len(tasks),
        "n_with_d_plus": n_with_plus,
        "n_with_d_minus": n_with_minus,
        "n_paired": len(paired_items),
        "paired_yield_rate": (len(paired_items) / len(tasks)) if tasks else 0.0,
        "total_sandbox_evals": total_sbx_evals,
        "mean_d_plus_gen_tokens": (
            sum(it.d_plus.writer_gen_tokens for it in paired_items) / len(paired_items) if paired_items else 0.0
        ),
        "mean_d_minus_gen_tokens": (
            sum(it.d_minus.writer_gen_tokens for it in paired_items) / len(paired_items) if paired_items else 0.0
        ),
        "mean_d_plus_sample_index": (
            sum(it.d_plus.sample_index for it in paired_items) / len(paired_items) if paired_items else 0.0
        ),
        "mean_d_minus_sample_index": (
            sum(it.d_minus.sample_index for it in paired_items) / len(paired_items) if paired_items else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    return paired_items, pool_meta


# ---------------------------------------------------------------------------
# Stage 1 Scoring, Exact All-pi Algebra, Crossing & Frontier Analytics
# ---------------------------------------------------------------------------


def score_stage1_arm(
    items: Sequence[PairedTaskItem],
    *,
    arm: Stage1Arm,
    polarity: DraftPolarity | None,
    generations: Sequence[exp087.GenerationOutput],
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> list[Stage1Outcome]:
    """Parse (including `ACCEPT_DRAFT` sentinel on `perm_pass_accept`) & execute every output in `python3 -I`."""
    uses_writer = arm is not Stage1Arm.SOLVE_SCRATCH
    uses_gate = arm in (Stage1Arm.CLEAN_PASS, Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.PERM_PASS_ACCEPT)
    allow_sentinel = arm is Stage1Arm.PERM_PASS_ACCEPT

    parsed_list: list[ParsedResponse] = []
    for it, gen in zip(items, generations, strict=True):
        draft_code = it.draft_for(polarity).code if polarity is not None else ""
        parsed_list.append(
            parse_accept_or_code(
                gen.text,
                fn_sig=it.task.fn_sig,
                fn_name=it.task.fn_name,
                draft_code=draft_code,
                allow_sentinel=allow_sentinel,
            )
        )

    def _eval_one(idx: int) -> exp087.GradedSandboxResult:
        it = items[idx]
        code = parsed_list[idx].resolved_code
        return exp087.run_graded_sandbox(
            code,
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=it.task.hidden_assertions_for_k(1),
            evalplus_hidden_code=it.task.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )

    workers = max(1, sandbox_workers)
    if workers == 1 or len(items) <= 1:
        sbx_list = [_eval_one(i) for i in range(len(items))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            sbx_list = list(pool.map(_eval_one, range(len(items))))

    outcomes: list[Stage1Outcome] = []
    for it, gen, parsed, sbx in zip(items, generations, parsed_list, sbx_list, strict=True):
        draft = it.draft_for(polarity) if polarity is not None else None
        if draft is not None:
            d_ast = exp083.normalize_ast_code(draft.code)
            c_ast = exp083.normalize_ast_code(parsed.resolved_code)
            copied_ast = d_ast is not None and c_ast is not None and c_ast == d_ast
        else:
            copied_ast = False
        adopted = parsed.adopted_via_sentinel or copied_ast

        outcomes.append(
            Stage1Outcome(
                task_id=it.task_id,
                arm=arm,
                polarity=polarity,
                draft_full_pass=(draft.sandbox.full_pass if draft is not None else None),
                decision_kind=parsed.decision_kind,
                adopted_via_sentinel=parsed.adopted_via_sentinel,
                copied_draft_ast=copied_ast,
                adopted_draft=adopted,
                extract_ok=parsed.extract_ok,
                syntax_ok=exp083.check_syntax_ok(parsed.resolved_code),
                visible_pass_1=sbx.pass_by_k[1],
                full_pass=sbx.full_pass,
                hidden_escape_1=sbx.hidden_escape_by_k[1],
                timed_out=sbx.timed_out,
                truncated=gen.truncated,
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
            )
        )
    return outcomes


def build_route_draft_self_stage1_outcomes(
    items: Sequence[PairedTaskItem],
    *,
    polarity: DraftPolarity,
) -> list[Stage1Outcome]:
    """On verified `PASS_1` drafts (`d^+` or `d^-`), `route_draft_self` ships the draft verbatim (0 reader tokens)."""
    outcomes: list[Stage1Outcome] = []
    for it in items:
        draft = it.draft_for(polarity)
        outcomes.append(
            Stage1Outcome(
                task_id=it.task_id,
                arm=Stage1Arm.ROUTE_DRAFT_SELF,
                polarity=polarity,
                draft_full_pass=draft.sandbox.full_pass,
                decision_kind=DecisionKind.CODE_EMISSION,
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


def summarize_stage1_polarity_slice(
    outcomes: Sequence[Stage1Outcome],
    scratch: Sequence[Stage1Outcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> dict[str, Any]:
    """Aggregate exact metrics for one `(arm, polarity)` slice."""
    n = len(outcomes)
    if n == 0:
        return {"n": 0}
    wp = sum(o.writer_prompt_tokens for o in outcomes)
    wg = sum(o.writer_gen_tokens for o in outcomes)
    rp = sum(o.reader_prompt_tokens for o in outcomes)
    rg = sum(o.reader_gen_tokens for o in outcomes)
    sc_tot = sum(o.reader_total_tokens for o in scratch)
    cand_flops = writer_params_b * (wp + wg) + reader_params_b * (rp + rg)
    sc_flops = reader_params_b * sc_tot
    flops_ratio = (cand_flops / sc_flops) if sc_flops > 0 else 0.0

    r_gen_list = [o.reader_gen_tokens for o in outcomes]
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
        "syntax_error_rate": sum(not o.syntax_ok for o in outcomes) / n,
        "timeout_rate": sum(o.timed_out for o in outcomes) / n,
        "truncation_rate": sum(o.truncated for o in outcomes) / n,
        "mean_writer_total_tokens": (wp + wg) / n,
        "mean_reader_prompt_tokens": rp / n,
        "mean_reader_gen_tokens": rg / n,
        "median_reader_gen_tokens": float(statistics.median(r_gen_list)),
        "mean_total_tokens": (wp + wg + rp + rg) / n,
        "param_weighted_flops_ratio_vs_scratch": flops_ratio,
        "full_pass_bits": "".join("1" if o.full_pass else "0" for o in outcomes),
        "adopted_bits": "".join("1" if o.adopted_draft else "0" for o in outcomes),
        "sentinel_bits": "".join("1" if o.adopted_via_sentinel else "0" for o in outcomes),
    }


def compute_paired_binary_contrast(
    cand: Sequence[Stage1Outcome],
    base: Sequence[Stage1Outcome],
) -> dict[str, Any]:
    """Exact paired contrast (`cand - base`) with Agresti-Min 95% CI and exact McNemar p."""
    n = len(cand)
    if n == 0 or len(base) != n:
        raise ValueError(f"Invalid paired contrast lengths: {n} vs {len(base)}")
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


def compute_exact_crossing(delta_plus: float, delta_minus: float) -> tuple[float | None, bool]:
    """Exact zero-crossing `pi_hat_0` of `Delta(pi) = pi * delta_plus + (1 - pi) * delta_minus`."""
    denom = delta_plus - delta_minus
    if abs(denom) <= 1e-12:
        return None, False
    pi0 = -delta_minus / denom
    in_unit = (0.0 <= pi0 <= 1.0) and (delta_plus > 0.0 and delta_minus < 0.0)
    return pi0, in_unit


def analyze_paired_crossing_contrast(
    *,
    scratch: Sequence[Stage1Outcome],
    cand_plus: Sequence[Stage1Outcome],
    cand_minus: Sequence[Stage1Outcome],
    base_plus: Sequence[Stage1Outcome],
    base_minus: Sequence[Stage1Outcome],
    pi_grid: Sequence[float] = DEFAULT_PI_GRID,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Exact paired-pool `Delta_acc(pi)`, crossing `pi_hat_0` vs constant `s`, and item-level switch slope."""
    n = len(scratch)
    if not (len(cand_plus) == len(cand_minus) == len(base_plus) == len(base_minus) == n and n > 0):
        raise ValueError("Mismatched or empty paired outcome vectors")

    sy = [1 if o.full_pass else 0 for o in scratch]
    yp_c = [1 if o.full_pass else 0 for o in cand_plus]
    ym_c = [1 if o.full_pass else 0 for o in cand_minus]
    yp_b = [1 if o.full_pass else 0 for o in base_plus]
    ym_b = [1 if o.full_pass else 0 for o in base_minus]

    cp_c = [1 if o.adopted_draft else 0 for o in cand_plus]
    cm_c = [1 if o.adopted_draft else 0 for o in cand_minus]
    cp_b = [1 if o.adopted_draft else 0 for o in base_plus]
    cm_b = [1 if o.adopted_draft else 0 for o in base_minus]

    dy_p = [a - b for a, b in zip(yp_c, yp_b, strict=True)]
    dy_m = [a - b for a, b in zip(ym_c, ym_b, strict=True)]
    dc_p = [a - b for a, b in zip(cp_c, cp_b, strict=True)]
    dc_m = [a - b for a, b in zip(cm_c, cm_b, strict=True)]

    # Item-level switch predictions: d_i^+ = 1, d_i^- = 0.
    sw_sc_p = [dc * (1 - y_s) for dc, y_s in zip(dc_p, sy, strict=True)]
    sw_sc_m = [dc * (0 - y_s) for dc, y_s in zip(dc_m, sy, strict=True)]
    sw_ba_p = [dc * (1 - y_b) for dc, y_b in zip(dc_p, yp_b, strict=True)]
    sw_ba_m = [dc * (0 - y_b) for dc, y_b in zip(dc_m, ym_b, strict=True)]

    s_const = sum(sy) / n
    dacc_p = sum(dy_p) / n
    dacc_m = sum(dy_m) / n
    dr_p = sum(dc_p) / n
    dr_m = sum(dc_m) / n
    sw_sc_p_mean = sum(sw_sc_p) / n
    sw_sc_m_mean = sum(sw_sc_m) / n
    sw_ba_p_mean = sum(sw_ba_p) / n
    sw_ba_m_mean = sum(sw_ba_m) / n

    pi0, in_unit = compute_exact_crossing(dacc_p, dacc_m)
    crossing_err = abs(pi0 - s_const) if (pi0 is not None and in_unit) else None

    # Exact curve slope across pi: (dacc_p - dacc_m) / (sw_p - sw_m)
    def _ratio(num: float, den: float) -> float | None:
        return (num / den) if abs(den) > 1e-12 else None

    beta_curve_sc = _ratio(dacc_p - dacc_m, sw_sc_p_mean - sw_sc_m_mean)
    beta_curve_ba = _ratio(dacc_p - dacc_m, sw_ba_p_mean - sw_ba_m_mean)
    beta_item_sc, _ = exp087.compute_ols_slope_intercept(sw_sc_p + sw_sc_m, dy_p + dy_m)
    beta_item_ba, _ = exp087.compute_ols_slope_intercept(sw_ba_p + sw_ba_m, dy_p + dy_m)

    # Task-level paired bootstrap (resampling the N independent tasks with replacement).
    rng = random.Random(seed)
    boot_pi_obs: dict[float, list[float]] = {pi: [] for pi in pi_grid}
    boot_pi_sw: dict[float, list[float]] = {pi: [] for pi in pi_grid}
    boot_pi0: list[float] = []
    boot_pi0_minus_s: list[float] = []
    boot_beta_curve_sc: list[float] = []
    boot_beta_curve_ba: list[float] = []
    boot_beta_item_sc: list[float] = []

    for _ in range(max(0, bootstrap_iters)):
        idxs = [rng.randrange(n) for _ in range(n)]
        s_b = sum(sy[i] for i in idxs) / n
        dp_b = sum(dy_p[i] for i in idxs) / n
        dm_b = sum(dy_m[i] for i in idxs) / n
        sp_b = sum(sw_sc_p[i] for i in idxs) / n
        sm_b = sum(sw_sc_m[i] for i in idxs) / n
        bp_b = sum(sw_ba_p[i] for i in idxs) / n
        bm_b = sum(sw_ba_m[i] for i in idxs) / n

        for pi in pi_grid:
            boot_pi_obs[pi].append(pi * dp_b + (1.0 - pi) * dm_b)
            boot_pi_sw[pi].append(pi * sp_b + (1.0 - pi) * sm_b)

        p0_b, ok_b = compute_exact_crossing(dp_b, dm_b)
        if p0_b is not None and ok_b:
            boot_pi0.append(p0_b)
            boot_pi0_minus_s.append(p0_b - s_b)

        bc_sc = _ratio(dp_b - dm_b, sp_b - sm_b)
        if bc_sc is not None and math.isfinite(bc_sc):
            boot_beta_curve_sc.append(bc_sc)
        bc_ba = _ratio(dp_b - dm_b, bp_b - bm_b)
        if bc_ba is not None and math.isfinite(bc_ba):
            boot_beta_curve_ba.append(bc_ba)

        xs_it = [sw_sc_p[i] for i in idxs] + [sw_sc_m[i] for i in idxs]
        ys_it = [dy_p[i] for i in idxs] + [dy_m[i] for i in idxs]
        bi_sc, _ = exp087.compute_ols_slope_intercept(xs_it, ys_it)
        if bi_sc is not None and math.isfinite(bi_sc):
            boot_beta_item_sc.append(bi_sc)

    pi_curve: list[dict[str, Any]] = []
    for pi in pi_grid:
        obs_pi = pi * dacc_p + (1.0 - pi) * dacc_m
        sw_sc_pi = pi * sw_sc_p_mean + (1.0 - pi) * sw_sc_m_mean
        sw_ba_pi = pi * sw_ba_p_mean + (1.0 - pi) * sw_ba_m_mean
        dr_pi = pi * dr_p + (1.0 - pi) * dr_m
        mf_pi = dr_pi * (pi - s_const)
        obs_lo, obs_hi = _ci95_from_samples(boot_pi_obs[pi])
        sw_lo, sw_hi = _ci95_from_samples(boot_pi_sw[pi])
        pi_curve.append(
            {
                "pi": pi,
                "pi_minus_s": pi - s_const,
                "delta_r": dr_pi,
                "mean_field_pred": mf_pi,
                "item_switch_pred_scratch": sw_sc_pi,
                "item_switch_pred_scratch_ci95_low": sw_lo,
                "item_switch_pred_scratch_ci95_high": sw_hi,
                "item_switch_pred_base": sw_ba_pi,
                "obs_delta_acc": obs_pi,
                "obs_delta_acc_ci95_low": obs_lo,
                "obs_delta_acc_ci95_high": obs_hi,
                "residual_item_switch_scratch": obs_pi - sw_sc_pi,
            }
        )

    pi0_lo, pi0_hi = _ci95_from_samples(boot_pi0)
    diff_lo, diff_hi = _ci95_from_samples(boot_pi0_minus_s)
    bcs_lo, bcs_hi = _ci95_from_samples(boot_beta_curve_sc)
    bcb_lo, bcb_hi = _ci95_from_samples(boot_beta_curve_ba)
    bis_lo, bis_hi = _ci95_from_samples(boot_beta_item_sc)

    return {
        "n_paired": n,
        "constant_s": s_const,
        "endpoints": {
            "d_plus_obs_delta_acc": dacc_p,
            "d_minus_obs_delta_acc": dacc_m,
            "d_plus_delta_r": dr_p,
            "d_minus_delta_r": dr_m,
            "d_plus_item_switch_scratch": sw_sc_p_mean,
            "d_minus_item_switch_scratch": sw_sc_m_mean,
            "d_plus_item_switch_base": sw_ba_p_mean,
            "d_minus_item_switch_base": sw_ba_m_mean,
        },
        "crossing": {
            "pi_hat_0": pi0,
            "crossing_in_unit_interval": in_unit,
            "pi_hat_0_minus_s": (pi0 - s_const) if pi0 is not None else None,
            "abs_pi_hat_0_minus_s": crossing_err,
            "within_5pp_of_s": (crossing_err is not None and crossing_err <= 0.05),
            "pi_hat_0_ci95_low": pi0_lo,
            "pi_hat_0_ci95_high": pi0_hi,
            "pi_hat_0_minus_s_ci95_low": diff_lo,
            "pi_hat_0_minus_s_ci95_high": diff_hi,
            "bootstrap_valid_crossing_frac": (
                len(boot_pi0) / bootstrap_iters if bootstrap_iters > 0 else 0.0
            ),
        },
        "slopes": {
            "beta_switch_curve_scratch": beta_curve_sc,
            "beta_switch_curve_scratch_ci95_low": bcs_lo,
            "beta_switch_curve_scratch_ci95_high": bcs_hi,
            "beta_switch_curve_ci95_includes_1": (
                bcs_lo is not None and bcs_hi is not None and (bcs_lo <= 1.0 <= bcs_hi)
            ),
            "beta_switch_curve_base": beta_curve_ba,
            "beta_switch_curve_base_ci95_low": bcb_lo,
            "beta_switch_curve_base_ci95_high": bcb_hi,
            "beta_switch_item_scratch": beta_item_sc,
            "beta_switch_item_scratch_ci95_low": bis_lo,
            "beta_switch_item_scratch_ci95_high": bis_hi,
            "beta_switch_item_base": beta_item_ba,
        },
        "pi_curve": pi_curve,
    }


def compute_stage1_pareto_and_lambda_frontier(
    *,
    arm_slices: dict[Stage1Arm, dict[str, dict[str, Any]]],
    pi_grid: Sequence[float] = DEFAULT_PI_GRID,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
) -> list[dict[str, Any]]:
    """Compute exact 2D/3D Pareto frontiers & escape-penalty `lambda` utility curves across `pi`."""
    rows: list[dict[str, Any]] = []
    sc = arm_slices[Stage1Arm.SOLVE_SCRATCH]["fixed"]
    sc_acc = float(sc["full_pass_rate"])
    sc_esc = float(sc["hidden_escape_rate"])
    sc_flops = 1.0

    for pi in pi_grid:
        pts: dict[str, tuple[float, float, float]] = {
            Stage1Arm.SOLVE_SCRATCH.value: (sc_flops, sc_acc, sc_esc)
        }
        metrics_at_pi: dict[str, dict[str, float]] = {
            Stage1Arm.SOLVE_SCRATCH.value: {
                "flops_ratio": sc_flops,
                "acc": sc_acc,
                "escape_rate": sc_esc,
                "mean_reader_gen_tokens": float(sc["mean_reader_gen_tokens"]),
            }
        }
        for arm in ALL_POLICIES:
            if arm is Stage1Arm.SOLVE_SCRATCH:
                continue
            sp = arm_slices[arm][DraftPolarity.TRUE_PASS.value]
            sm = arm_slices[arm][DraftPolarity.HIDDEN_ESCAPE.value]
            acc = pi * float(sp["full_pass_rate"]) + (1.0 - pi) * float(sm["full_pass_rate"])
            esc = pi * float(sp["hidden_escape_rate"]) + (1.0 - pi) * float(sm["hidden_escape_rate"])
            flp = pi * float(sp["param_weighted_flops_ratio_vs_scratch"]) + (1.0 - pi) * float(
                sm["param_weighted_flops_ratio_vs_scratch"]
            )
            rgen = pi * float(sp["mean_reader_gen_tokens"]) + (1.0 - pi) * float(sm["mean_reader_gen_tokens"])
            pts[arm.value] = (flp, acc, esc)
            metrics_at_pi[arm.value] = {
                "flops_ratio": flp,
                "acc": acc,
                "escape_rate": esc,
                "mean_reader_gen_tokens": rgen,
            }

        names = list(pts.keys())

        def _dom_2d(p: tuple[float, float, float], q: tuple[float, float, float]) -> bool:
            return (p[0] <= q[0] + 1e-12 and p[1] >= q[1] - 1e-12) and (
                p[0] < q[0] - 1e-12 or p[1] > q[1] + 1e-12
            )

        def _dom_3d(p: tuple[float, float, float], q: tuple[float, float, float]) -> bool:
            return (
                p[0] <= q[0] + 1e-12 and p[1] >= q[1] - 1e-12 and p[2] <= q[2] + 1e-12
            ) and (
                p[0] < q[0] - 1e-12 or p[1] > q[1] + 1e-12 or p[2] < q[2] - 1e-12
            )

        f2d = [a for a in names if not any(_dom_2d(pts[b], pts[a]) for b in names if b != a)]
        f3d = [a for a in names if not any(_dom_3d(pts[b], pts[a]) for b in names if b != a)]

        # Breakeven lambda vs solve_scratch for route_draft_self and perm_pass_accept.
        vs_scratch_tradeoff: dict[str, Any] = {}
        for pol in (Stage1Arm.ROUTE_DRAFT_SELF, Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.PERM_PASS_REWRITE):
            flp, acc, esc = pts[pol.value]
            d_acc = acc - sc_acc
            d_esc = esc - sc_esc
            if abs(d_acc) <= 1e-12 and abs(d_esc) <= 1e-12:
                regime = exp083.TradeoffRegime.TIE.value
                lam_star = None
            elif d_acc >= -1e-12 and d_esc <= 1e-12:
                regime = exp083.TradeoffRegime.DOMINATES.value
                lam_star = None
            elif d_acc <= 1e-12 and d_esc >= -1e-12:
                regime = exp083.TradeoffRegime.DOMINATED.value
                lam_star = None
            elif d_acc > 0.0 and d_esc > 0.0:
                regime = exp083.TradeoffRegime.MORE_PASSES_MORE_ESCAPES.value
                lam_star = d_acc / d_esc
            else:
                regime = exp083.TradeoffRegime.FEWER_PASSES_FEWER_ESCAPES.value
                lam_star = d_acc / d_esc
            vs_scratch_tradeoff[pol.value] = {
                "delta_acc": d_acc,
                "delta_escape_rate": d_esc,
                "flops_ratio": flp,
                "tradeoff_regime": regime,
                "breakeven_lambda_vs_scratch": lam_star,
            }

        lambda_utilities: dict[str, Any] = {}
        for lam in lambda_grid:
            utils = {a: pts[a][1] - lam * pts[a][2] for a in names}
            best_arm = max(names, key=lambda a: (utils[a], -pts[a][0]))
            lambda_utilities[f"{lam:.1f}"] = {
                "utilities": utils,
                "best_policy": best_arm,
            }

        rows.append(
            {
                "pi": pi,
                "policies": metrics_at_pi,
                "frontier_2d_flops_acc": f2d,
                "frontier_3d_flops_acc_escapes": f3d,
                "vs_scratch_tradeoff": vs_scratch_tradeoff,
                "lambda_utilities": lambda_utilities,
            }
        )
    return rows


def evaluate_reader_stage1(
    backend: Exp091Backend,
    items: Sequence[PairedTaskItem],
    *,
    writer_params_b: float,
    pi_grid: Sequence[float] = DEFAULT_PI_GRID,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    max_new_tokens: int = 512,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one reader on fixed k=1 `solve_scratch` + 4 draft arms × `{d^+, d^-}`."""
    t0 = time.perf_counter()
    pool_fp = hashlib.sha256(
        json.dumps(
            [[it.task_id, it.d_plus.code, it.d_minus.code] for it in items],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    rcache: Path | None = None
    if cache_dir is not None:
        rcache = cache_dir / f"reader_{_safe_slug(backend.model_id)}_{len(items)}_t{max_new_tokens}_{pool_fp}"
        rcache.mkdir(parents=True, exist_ok=True)

    def _run_or_load(
        arm: Stage1Arm,
        polarity: DraftPolarity | None,
        prompts: Sequence[Stage1Prompt],
    ) -> list[exp087.GenerationOutput]:
        tag = f"{arm.value}_{polarity.value if polarity else 'fixed'}"
        cpath = (rcache / f"{tag}.json") if rcache is not None else None
        if cpath is not None and cpath.exists():
            rows = json.loads(cpath.read_text(encoding="utf-8"))
            if [int(r["task_id"]) for r in rows] == [it.task_id for it in items]:
                return [
                    exp087.GenerationOutput(
                        text=str(r["text"]),
                        prompt_tokens=int(r["prompt_tokens"]),
                        gen_tokens=int(r["gen_tokens"]),
                        truncated=bool(r["truncated"]),
                        elapsed_seconds=float(r["elapsed_seconds"]),
                    )
                    for r in rows
                ]
        gens = backend.generate_greedy(prompts, max_new_tokens=max_new_tokens)
        if cpath is not None:
            cpath.write_text(
                json.dumps(
                    [{"task_id": it.task_id, **asdict(g)} for it, g in zip(items, gens, strict=True)],
                    indent=2,
                ),
                encoding="utf-8",
            )
        return gens

    # 1. Fixed solve_scratch (N calls, constant s).
    sc_prompts = [build_stage1_prompt(it.task, Stage1Arm.SOLVE_SCRATCH) for it in items]
    for pr, it in zip(sc_prompts, items, strict=True):
        assert_no_hidden_leakage_stage1(pr, it.task)
    sc_gens = _run_or_load(Stage1Arm.SOLVE_SCRATCH, None, sc_prompts)
    scratch_outcomes = score_stage1_arm(
        items,
        arm=Stage1Arm.SOLVE_SCRATCH,
        polarity=None,
        generations=sc_gens,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )

    # 2. Four draft arms × {d_plus, d_minus} (8N calls).
    outcomes_by_arm: dict[Stage1Arm, dict[DraftPolarity, list[Stage1Outcome]]] = {}
    for arm in DRAFT_ARMS:
        outcomes_by_arm[arm] = {}
        for pol in (DraftPolarity.TRUE_PASS, DraftPolarity.HIDDEN_ESCAPE):
            prompts = [build_stage1_prompt(it.task, arm, draft=it.draft_for(pol)) for it in items]
            for pr, it in zip(prompts, items, strict=True):
                assert_no_hidden_leakage_stage1(pr, it.task, draft=it.draft_for(pol))
            gens = _run_or_load(arm, pol, prompts)
            outcomes_by_arm[arm][pol] = score_stage1_arm(
                items,
                arm=arm,
                polarity=pol,
                generations=gens,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
            )

    # 3. Derived hard router `route_draft_self` (0 reader tokens on PASS_1 drafts).
    outcomes_by_arm[Stage1Arm.ROUTE_DRAFT_SELF] = {
        DraftPolarity.TRUE_PASS: build_route_draft_self_stage1_outcomes(items, polarity=DraftPolarity.TRUE_PASS),
        DraftPolarity.HIDDEN_ESCAPE: build_route_draft_self_stage1_outcomes(items, polarity=DraftPolarity.HIDDEN_ESCAPE),
    }

    # 4. Summarize each arm slice.
    arm_slices: dict[Stage1Arm, dict[str, dict[str, Any]]] = {
        Stage1Arm.SOLVE_SCRATCH: {
            "fixed": summarize_stage1_polarity_slice(
                scratch_outcomes,
                scratch_outcomes,
                writer_params_b=writer_params_b,
                reader_params_b=backend.params_b,
            )
        }
    }
    for arm in ALL_POLICIES:
        if arm is Stage1Arm.SOLVE_SCRATCH:
            continue
        arm_slices[arm] = {
            pol.value: summarize_stage1_polarity_slice(
                outcomes_by_arm[arm][pol],
                scratch_outcomes,
                writer_params_b=writer_params_b,
                reader_params_b=backend.params_b,
            )
            for pol in (DraftPolarity.TRUE_PASS, DraftPolarity.HIDDEN_ESCAPE)
        }

    # 5. H1 crossing & item-level switch law analyses.
    h1_contrasts = {
        "perm_rewrite_vs_bare": analyze_paired_crossing_contrast(
            scratch=scratch_outcomes,
            cand_plus=outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.TRUE_PASS],
            cand_minus=outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.HIDDEN_ESCAPE],
            base_plus=outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.TRUE_PASS],
            base_minus=outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.HIDDEN_ESCAPE],
            pi_grid=pi_grid,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 11,
        ),
        "perm_accept_vs_bare": analyze_paired_crossing_contrast(
            scratch=scratch_outcomes,
            cand_plus=outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.TRUE_PASS],
            cand_minus=outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.HIDDEN_ESCAPE],
            base_plus=outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.TRUE_PASS],
            base_minus=outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.HIDDEN_ESCAPE],
            pi_grid=pi_grid,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 23,
        ),
        "perm_rewrite_vs_clean": analyze_paired_crossing_contrast(
            scratch=scratch_outcomes,
            cand_plus=outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.TRUE_PASS],
            cand_minus=outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.HIDDEN_ESCAPE],
            base_plus=outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.TRUE_PASS],
            base_minus=outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.HIDDEN_ESCAPE],
            pi_grid=pi_grid,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 37,
        ),
        "perm_accept_vs_clean": analyze_paired_crossing_contrast(
            scratch=scratch_outcomes,
            cand_plus=outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.TRUE_PASS],
            cand_minus=outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.HIDDEN_ESCAPE],
            base_plus=outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.TRUE_PASS],
            base_minus=outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.HIDDEN_ESCAPE],
            pi_grid=pi_grid,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 41,
        ),
    }

    # 6. H2 Output-Interface Token-Economics Law (`perm_pass_accept` vs `perm_pass_rewrite` vs `bare_draft`).
    def _tok_sav(arm_key: Stage1Arm, base_key: Stage1Arm, pi: float) -> float:
        a_tok = pi * arm_slices[arm_key]["d_plus"]["mean_reader_gen_tokens"] + (1.0 - pi) * arm_slices[arm_key]["d_minus"][
            "mean_reader_gen_tokens"
        ]
        b_tok = pi * arm_slices[base_key]["d_plus"]["mean_reader_gen_tokens"] + (1.0 - pi) * arm_slices[base_key]["d_minus"][
            "mean_reader_gen_tokens"
        ]
        return (1.0 - a_tok / b_tok) if b_tok > 0 else 0.0

    h2_token_economics = {
        "d_plus": {
            "bare_gen_tokens": arm_slices[Stage1Arm.BARE_DRAFT]["d_plus"]["mean_reader_gen_tokens"],
            "rewrite_gen_tokens": arm_slices[Stage1Arm.PERM_PASS_REWRITE]["d_plus"]["mean_reader_gen_tokens"],
            "accept_gen_tokens": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_plus"]["mean_reader_gen_tokens"],
            "rewrite_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.BARE_DRAFT, 1.0),
            "accept_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.BARE_DRAFT, 1.0),
            "accept_savings_vs_rewrite": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.PERM_PASS_REWRITE, 1.0),
            "rewrite_adopted_rate": arm_slices[Stage1Arm.PERM_PASS_REWRITE]["d_plus"]["adopted_rate"],
            "accept_adopted_rate": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_plus"]["adopted_rate"],
            "accept_sentinel_rate": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_plus"]["sentinel_accept_rate"],
            "accept_vs_rewrite_accuracy": compute_paired_binary_contrast(
                outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.TRUE_PASS],
                outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.TRUE_PASS],
            ),
        },
        "d_minus": {
            "bare_gen_tokens": arm_slices[Stage1Arm.BARE_DRAFT]["d_minus"]["mean_reader_gen_tokens"],
            "rewrite_gen_tokens": arm_slices[Stage1Arm.PERM_PASS_REWRITE]["d_minus"]["mean_reader_gen_tokens"],
            "accept_gen_tokens": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_minus"]["mean_reader_gen_tokens"],
            "rewrite_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.BARE_DRAFT, 0.0),
            "accept_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.BARE_DRAFT, 0.0),
            "accept_savings_vs_rewrite": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.PERM_PASS_REWRITE, 0.0),
            "rewrite_adopted_rate": arm_slices[Stage1Arm.PERM_PASS_REWRITE]["d_minus"]["adopted_rate"],
            "accept_adopted_rate": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_minus"]["adopted_rate"],
            "accept_sentinel_rate": arm_slices[Stage1Arm.PERM_PASS_ACCEPT]["d_minus"]["sentinel_accept_rate"],
            "accept_vs_rewrite_accuracy": compute_paired_binary_contrast(
                outcomes_by_arm[Stage1Arm.PERM_PASS_ACCEPT][DraftPolarity.HIDDEN_ESCAPE],
                outcomes_by_arm[Stage1Arm.PERM_PASS_REWRITE][DraftPolarity.HIDDEN_ESCAPE],
            ),
        },
        "equal_mix_pi_0_50": {
            "rewrite_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.BARE_DRAFT, 0.50),
            "accept_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.BARE_DRAFT, 0.50),
            "accept_savings_vs_rewrite": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.PERM_PASS_REWRITE, 0.50),
        },
        "by_pi": [
            {
                "pi": pi,
                "rewrite_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_REWRITE, Stage1Arm.BARE_DRAFT, pi),
                "accept_savings_vs_bare": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.BARE_DRAFT, pi),
                "accept_savings_vs_rewrite": _tok_sav(Stage1Arm.PERM_PASS_ACCEPT, Stage1Arm.PERM_PASS_REWRITE, pi),
            }
            for pi in pi_grid
        ],
    }

    # 7. H3 Neutral `clean_pass` vs `bare_draft` + Pareto / lambda frontier.
    clean_vs_bare = {
        "d_plus": compute_paired_binary_contrast(
            outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.TRUE_PASS],
            outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.TRUE_PASS],
        ),
        "d_minus": compute_paired_binary_contrast(
            outcomes_by_arm[Stage1Arm.CLEAN_PASS][DraftPolarity.HIDDEN_ESCAPE],
            outcomes_by_arm[Stage1Arm.BARE_DRAFT][DraftPolarity.HIDDEN_ESCAPE],
        ),
    }
    pareto_by_pi = compute_stage1_pareto_and_lambda_frontier(
        arm_slices=arm_slices,
        pi_grid=pi_grid,
        lambda_grid=lambda_grid,
    )

    return {
        "reader_model": backend.model_id,
        "backend": backend.backend_kind.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "constant_scratch_accuracy_s": float(arm_slices[Stage1Arm.SOLVE_SCRATCH]["fixed"]["full_pass_rate"]),
        "constant_scratch_escape_rate": float(arm_slices[Stage1Arm.SOLVE_SCRATCH]["fixed"]["hidden_escape_rate"]),
        "arms": {arm.value: slices for arm, slices in arm_slices.items()},
        "h1_signflip_crossing": h1_contrasts,
        "h2_output_interface_economics": h2_token_economics,
        "h3_clean_vs_bare": clean_vs_bare,
        "h3_pareto_by_pi": pareto_by_pi,
        "elapsed_seconds": time.perf_counter() - t0,
    }


def evaluate_stage1_verdicts_and_kills(
    *,
    pool_meta: dict[str, Any],
    readers_out: dict[str, Any],
    min_paired_tasks: int,
    target_paired_tasks: int,
) -> dict[str, Any]:
    """Compute cross-reader Holm p-values, H1/H2/H3 hypothesis checks, and preregistered kill triggers."""
    n_paired = int(pool_meta["n_paired"])
    reader_ids = list(readers_out.keys())
    n_readers = len(reader_ids)
    majority_thr = max(1, math.ceil(2 * n_readers / 3))

    # Cross-reader Holm for clean_pass vs bare_draft on d_plus and d_minus.
    clean_holm: dict[str, dict[str, float]] = {}
    for pol_key in ("d_plus", "d_minus"):
        raw_ps = {r: float(readers_out[r]["h3_clean_vs_bare"][pol_key]["mcnemar_p_two_sided"]) for r in reader_ids}
        clean_holm[pol_key] = exp085.holm_adjust_pvalues(raw_ps)

    # H1 kill check (both primary perm_rewrite_vs_bare and perm_accept_vs_bare).
    h1_checks: dict[str, Any] = {}
    for cname in ("perm_rewrite_vs_bare", "perm_accept_vs_bare"):
        slope_excl_1 = 0
        cross_miss_5pp = 0
        per_reader: dict[str, Any] = {}
        pooled_sw: list[float] = []
        pooled_obs: list[float] = []
        for r in reader_ids:
            cblk = readers_out[r]["h1_signflip_crossing"][cname]
            sl_ok = bool(cblk["slopes"]["beta_switch_curve_ci95_includes_1"])
            cr_ok = bool(cblk["crossing"]["within_5pp_of_s"])
            if not sl_ok:
                slope_excl_1 += 1
            if not cr_ok:
                cross_miss_5pp += 1
            per_reader[r] = {
                "constant_s": cblk["constant_s"],
                "pi_hat_0": cblk["crossing"]["pi_hat_0"],
                "abs_pi_hat_0_minus_s": cblk["crossing"]["abs_pi_hat_0_minus_s"],
                "within_5pp_of_s": cr_ok,
                "beta_switch_curve_scratch": cblk["slopes"]["beta_switch_curve_scratch"],
                "beta_ci95_includes_1": sl_ok,
            }
            for pt in cblk["pi_curve"]:
                pooled_sw.append(float(pt["item_switch_pred_scratch"]))
                pooled_obs.append(float(pt["obs_delta_acc"]))

        pooled_ols = _ols_with_naive_ci(pooled_sw, pooled_obs)
        kill_law = (slope_excl_1 >= majority_thr) or (cross_miss_5pp >= majority_thr)
        h1_checks[cname] = {
            "readers_slope_ci_excludes_1": slope_excl_1,
            "readers_crossing_misses_5pp": cross_miss_5pp,
            "majority_threshold": majority_thr,
            "kill_law_label": kill_law,
            "pooled_curve_ols": pooled_ols,
            "per_reader": per_reader,
        }

    # H2 Output-Interface Token-Economics check (equal mix pi=0.50 AND d_plus / d_minus).
    rewrite_nonpos = 0
    accept_ge_30 = 0
    h2_per_reader: dict[str, Any] = {}
    for r in reader_ids:
        h2 = readers_out[r]["h2_output_interface_economics"]
        rw_sav = float(h2["equal_mix_pi_0_50"]["rewrite_savings_vs_bare"])
        ac_sav = float(h2["equal_mix_pi_0_50"]["accept_savings_vs_bare"])
        if rw_sav <= 0.0:
            rewrite_nonpos += 1
        if ac_sav >= 0.30:
            accept_ge_30 += 1
        h2_per_reader[r] = {
            "rewrite_savings_pi050": rw_sav,
            "accept_savings_pi050": ac_sav,
            "accept_savings_d_plus": float(h2["d_plus"]["accept_savings_vs_bare"]),
            "accept_savings_d_minus": float(h2["d_minus"]["accept_savings_vs_bare"]),
            "accept_sentinel_rate_d_plus": float(h2["d_plus"]["accept_sentinel_rate"]),
            "accept_sentinel_rate_d_minus": float(h2["d_minus"]["accept_sentinel_rate"]),
            "acc_parity_d_plus_net": float(h2["d_plus"]["accept_vs_rewrite_accuracy"]["net_rate"]),
            "acc_parity_d_minus_net": float(h2["d_minus"]["accept_vs_rewrite_accuracy"]["net_rate"]),
        }

    # Quality kill triggers.
    max_unparseable = 0.0
    max_scratch_trunc = 0.0
    max_timeout = 0.0
    for r in reader_ids:
        arms_r = readers_out[r]["arms"]
        sc_sl = arms_r[Stage1Arm.SOLVE_SCRATCH.value]["fixed"]
        max_unparseable = max(max_unparseable, float(sc_sl["unparseable_rate"]))
        max_scratch_trunc = max(max_scratch_trunc, float(sc_sl["truncation_rate"]))
        max_timeout = max(max_timeout, float(sc_sl["timeout_rate"]))
        for arm in DRAFT_ARMS:
            for pol_key in ("d_plus", "d_minus"):
                sl = arms_r[arm.value][pol_key]
                max_unparseable = max(max_unparseable, float(sl["unparseable_rate"]))
                max_timeout = max(max_timeout, float(sl["timeout_rate"]))

    clean_null_all = all(
        p > 0.05 for pol_map in clean_holm.values() for p in pol_map.values()
    )

    quality_triggers = {
        "paired_pool_lt_min": n_paired < min_paired_tasks,
        "paired_pool_below_target_100": n_paired < target_paired_tasks,
        "unparseable_gt_10pct": max_unparseable > 0.10,
        "scratch_truncation_gt_15pct": max_scratch_trunc > 0.15,
        "timeout_gt_10pct": max_timeout > 0.10,
    }
    hard_kill = (
        quality_triggers["paired_pool_lt_min"]
        or quality_triggers["unparseable_gt_10pct"]
        or quality_triggers["scratch_truncation_gt_15pct"]
        or quality_triggers["timeout_gt_10pct"]
    )

    return {
        "h1_signflip_law": h1_checks,
        "h2_output_interface": {
            "readers_rewrite_savings_le_0": rewrite_nonpos,
            "readers_accept_savings_ge_30pct": accept_ge_30,
            "majority_threshold": majority_thr,
            "h2_accept_flip_confirmed": accept_ge_30 >= majority_thr,
            "per_reader": h2_per_reader,
        },
        "h3_clean_pass_holm": clean_holm,
        "h3_clean_pass_null_confirmed": clean_null_all,
        "quality_kill_triggers": {
            "hard_kill_triggered": hard_kill,
            "triggers": quality_triggers,
            "observed": {
                "n_paired": n_paired,
                "max_unparseable_rate": max_unparseable,
                "max_scratch_truncation_rate": max_scratch_trunc,
                "max_timeout_rate": max_timeout,
            },
        },
    }


def run_stage1_paired_crossing(
    *,
    mode: RunMode,
    writer_model: str,
    readers: Sequence[str],
    backend_kind: exp087.BackendKind,
    task_source: exp087.TaskSource,
    max_tasks: int,
    n_samples: int = DEFAULT_N_SAMPLES,
    temperature: float = DEFAULT_WRITER_TEMP,
    top_p: float = DEFAULT_WRITER_TOP_P,
    min_paired_tasks: int = DEFAULT_MIN_PAIRED_REAL,
    target_paired_tasks: int = DEFAULT_TARGET_PAIRED_REAL,
    pi_grid: Sequence[float] = DEFAULT_PI_GRID,
    lambda_grid: Sequence[float] = DEFAULT_LAMBDA_GRID,
    writer_max_new_tokens: int = 384,
    max_new_tokens: int = 512,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
    batch_size: int = 8,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
    output_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 1 (Paired Draft Pool + Fixed-Prompt All-pi Crossing + ACCEPT_DRAFT Interface)."""
    t_start = time.perf_counter()

    # Load all structurally eligible reference-clean tasks up to max_tasks (gracefully clamping to available).
    if task_source is exp087.TaskSource.SYNTHETIC:
        tasks, task_meta = exp087.load_graded_code_tasks(
            task_source=exp087.TaskSource.SYNTHETIC,
            n_tasks=max_tasks,
            k_levels=(1,),
            seed=seed,
            verify_reference=True,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
        )
    else:
        # Load all available verified tasks from MBPP+ (367 of 378 pass reference check cleanly).
        raw_rows, origin_desc = (
            exp087._fetch_mbppplus_rows(cache_dir=cache_dir)
            if task_source in (exp087.TaskSource.AUTO, exp087.TaskSource.MBPPPLUS)
            else exp087._fetch_mbpp_full_rows(cache_dir=cache_dir)
        )
        parsed: list[exp087.GradedCodeTask] = []
        seen_ids: set[int] = set()
        skip_reasons: dict[str, int] = {}
        for row in sorted(raw_rows, key=lambda r: int(r["task_id"])):
            tid = int(row["task_id"])
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            task_obj, reason = exp087._parse_graded_row(row, max_k=1)
            if task_obj is None:
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue
            parsed.append(task_obj)

        def _check_ref(t: exp087.GradedCodeTask) -> bool:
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
        tasks = [t for t, ok in zip(parsed, ref_flags, strict=True) if ok][:max_tasks]
        task_meta = {
            "task_source": origin_desc,
            "n_scanned": len(seen_ids),
            "n_structurally_eligible": len(parsed),
            "n_reference_verified": len(tasks),
            "tasks_skipped_bad_ref": sum(not ok for ok in ref_flags),
            "skip_reasons": skip_reasons,
            "seed": seed,
        }

    # Build/load verified paired draft pool (d_i^+ AND d_i^-).
    paired_items, pool_meta = build_or_load_paired_draft_pool(
        tasks,
        writer_model_id=writer_model,
        backend_kind=backend_kind,
        n_samples=n_samples,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        writer_max_new_tokens=writer_max_new_tokens,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
        cache_dir=cache_dir,
        batch_size=batch_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=enforce_eager,
    )

    paired_manifest = [
        {
            "task_id": it.task_id,
            "fn_name": it.task.fn_name,
            "d_plus_sample_index": it.d_plus.sample_index,
            "d_minus_sample_index": it.d_minus.sample_index,
            "d_plus_writer_gen_tokens": it.d_plus.writer_gen_tokens,
            "d_minus_writer_gen_tokens": it.d_minus.writer_gen_tokens,
        }
        for it in paired_items
    ]

    # Fail-fast kill gate before burning reader GPU hours!
    if len(paired_items) < min_paired_tasks:
        elapsed = time.perf_counter() - t_start
        aborted_payload: dict[str, Any] = {
            "schema_type": "exp091_stage1_designed_pi_interface",
            "exp_id": "EXP-091",
            "stage": Exp091Stage.PAIRED_CROSSING.value,
            "mode": mode.value,
            "status": "KILLED_INSUFFICIENT_PAIRED_POOL",
            "task_source": task_meta,
            "paired_pool": pool_meta,
            "paired_manifest": paired_manifest,
            "readers": {},
            "verdicts": {
                "quality_kill_triggers": {
                    "hard_kill_triggered": True,
                    "triggers": {
                        "paired_pool_lt_min": True,
                        "paired_pool_below_target_100": len(paired_items) < target_paired_tasks,
                    },
                    "observed": {
                        "n_paired": len(paired_items),
                        "min_paired_tasks": min_paired_tasks,
                    },
                }
            },
            "total_seconds": elapsed,
            "total_gpu_hours": elapsed / 3600.0,
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(aborted_payload, indent=2), encoding="utf-8")
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_stage1_markdown(aborted_payload), encoding="utf-8")
        return aborted_payload

    # Evaluate each reader sequentially (clean GPU release between readers).
    readers_out: dict[str, Any] = {}
    for r_idx, reader_id in enumerate(readers):
        backend = create_exp091_backend(
            reader_id,
            backend_kind=backend_kind,
            role="reader",
            batch_size=batch_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
        try:
            readers_out[reader_id] = evaluate_reader_stage1(
                backend,
                paired_items,
                writer_params_b=float(pool_meta["writer_params_b"]),
                pi_grid=pi_grid,
                lambda_grid=lambda_grid,
                max_new_tokens=max_new_tokens,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
                bootstrap_iters=bootstrap_iters,
                seed=seed + 100 * (r_idx + 1),
                cache_dir=cache_dir,
            )
        finally:
            backend.close()

    verdicts = evaluate_stage1_verdicts_and_kills(
        pool_meta=pool_meta,
        readers_out=readers_out,
        min_paired_tasks=min_paired_tasks,
        target_paired_tasks=target_paired_tasks,
    )

    elapsed = time.perf_counter() - t_start
    payload: dict[str, Any] = {
        "schema_type": "exp091_stage1_designed_pi_interface",
        "exp_id": "EXP-091",
        "stage": Exp091Stage.PAIRED_CROSSING.value,
        "mode": mode.value,
        "status": "COMPLETED",
        "config": {
            "writer_model": writer_model,
            "readers": list(readers),
            "backend": backend_kind.value,
            "n_samples": n_samples,
            "temperature": temperature,
            "top_p": top_p,
            "fixed_visible_tests_k": 1,
            "pi_grid": list(pi_grid),
            "lambda_grid": list(lambda_grid),
            "min_paired_tasks": min_paired_tasks,
            "target_paired_tasks": target_paired_tasks,
            "bootstrap_iters": bootstrap_iters,
            "seed": seed,
            "accept_sentinel": ACCEPT_SENTINEL,
            "badge_line": BADGE_LINE,
        },
        "task_source": task_meta,
        "paired_pool": pool_meta,
        "paired_manifest": paired_manifest,
        "readers": readers_out,
        "verdicts": verdicts,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_stage1_markdown(payload), encoding="utf-8")
    return payload


def render_stage1_markdown(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary for Stage 1."""
    pool = payload["paired_pool"]
    lines = [
        "# EXP-091 Stage 1 — Designed-π Fixed-Prompt Crossing & `ACCEPT_DRAFT` Interface Law",
        "",
        f"- Status: **`{payload['status']}`** (`mode={payload['mode']}`, `n_paired={pool['n_paired']}/{pool['n_tasks_scanned']}`, `M={pool['n_samples_per_task']}`).",
        f"- Writer: `{pool['writer_model']}` (`mean d^+ len={pool['mean_d_plus_gen_tokens']:.1f} tok`, `mean d^- len={pool['mean_d_minus_gen_tokens']:.1f} tok`).",
    ]
    if payload["status"] != "COMPLETED":
        lines.append(f"- Fail-fast kill triggered: `{payload['verdicts']['quality_kill_triggers']}`")
        return "\n".join(lines) + "\n"

    v = payload["verdicts"]
    lines.extend(
        [
            f"- Quality kills: `hard_kill={v['quality_kill_triggers']['hard_kill_triggered']}` (`triggers={v['quality_kill_triggers']['triggers']}`).",
            f"- `H1` kill-law flag (`perm_rewrite_vs_bare`): **`{v['h1_signflip_law']['perm_rewrite_vs_bare']['kill_law_label']}`**; `H2` `ACCEPT_DRAFT >= +30%` flip confirmed: **`{v['h2_output_interface']['h2_accept_flip_confirmed']}`**; `H3` `clean_pass` null confirmed: **`{v['h3_clean_pass_null_confirmed']}`**.",
            "",
            "## 1. H1 — Constant-`s` Crossing & Item-Level Switch Slope (`perm_rewrite_vs_bare`)",
            "",
            "| Reader | Constant `s` | Crossing `π̂₀` | `|π̂₀ − s|` | ≤5 pp? | `β_switch` (95% CI) | Includes 1? |",
            "| :--- | ---: | ---: | ---: | :---: | :---: | :---: |",
        ]
    )
    for r_id, rdata in payload["readers"].items():
        h1 = rdata["h1_signflip_crossing"]["perm_rewrite_vs_bare"]
        p0 = h1["crossing"]["pi_hat_0"]
        err = h1["crossing"]["abs_pi_hat_0_minus_s"]
        sl = h1["slopes"]["beta_switch_curve_scratch"]
        lo = h1["slopes"]["beta_switch_curve_scratch_ci95_low"]
        hi = h1["slopes"]["beta_switch_curve_scratch_ci95_high"]
        p0_s = f"{p0*100:.1f}%" if p0 is not None else "none"
        err_s = f"{err*100:.2f} pp" if err is not None else "n/a"
        sl_s = f"{sl:.3f} [{lo:.2f}, {hi:.2f}]" if (sl is not None and lo is not None and hi is not None) else "n/a"
        lines.append(
            f"| `{r_id}` | {h1['constant_s']*100:.1f}% | {p0_s} | {err_s} | `{h1['crossing']['within_5pp_of_s']}` | {sl_s} | `{h1['slopes']['beta_switch_curve_ci95_includes_1']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. H2 — Output-Interface Token Economics (`π = 0.50` equal mix & accuracy parity)",
            "",
            "| Reader | Rewrite Sav vs Bare | `ACCEPT_DRAFT` Sav vs Bare | Sentinel Rate (`d^+`/`d^-`) | Acc Parity (`d^+` / `d^-`) |",
            "| :--- | ---: | ---: | :---: | :---: |",
        ]
    )
    for r_id, rd in v["h2_output_interface"]["per_reader"].items():
        lines.append(
            f"| `{r_id}` | {rd['rewrite_savings_pi050']*100:+.1f}% | {rd['accept_savings_pi050']*100:+.1f}% | "
            f"{rd['accept_sentinel_rate_d_plus']*100:.1f}% / {rd['accept_sentinel_rate_d_minus']*100:.1f}% | "
            f"{rd['acc_parity_d_plus_net']*100:+.1f} pp / {rd['acc_parity_d_minus_net']*100:+.1f} pp |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EXP-091: $0 EXP-087 Item-Switch Audit + Designed-pi Fixed-Prompt Crossing + ACCEPT_DRAFT Interface Law"
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=[s.value for s in Exp091Stage],
        default=Exp091Stage.BOTH.value,
        help="Which stage(s) to execute.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in RunMode],
        default=RunMode.SYNTHETIC_SMOKE.value,
        help="synthetic_smoke (CPU fake backend) vs real (evalplus/mbppplus + GPU).",
    )
    parser.add_argument("--exp087-json", type=Path, default=DEFAULT_EXP087_JSON)
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT_OUTPUT)
    parser.add_argument("--audit-report", type=Path, default=None)
    parser.add_argument("--stage1-output", type=Path, default=DEFAULT_STAGE1_OUTPUT)
    parser.add_argument("--stage1-report", type=Path, default=None)
    parser.add_argument("--writer-model", type=str, default=None)
    parser.add_argument("--readers", nargs="+", default=None)
    parser.add_argument(
        "--backend",
        type=str,
        choices=[b.value for b in exp087.BackendKind],
        default=None,
    )
    parser.add_argument(
        "--task-source",
        type=str,
        choices=[t.value for t in exp087.TaskSource],
        default=None,
    )
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    parser.add_argument("--temperature", type=float, default=DEFAULT_WRITER_TEMP)
    parser.add_argument("--top-p", type=float, default=DEFAULT_WRITER_TOP_P)
    parser.add_argument("--min-paired-tasks", type=int, default=None)
    parser.add_argument("--target-paired-tasks", type=int, default=None)
    parser.add_argument("--pi-grid", nargs="+", type=float, default=list(DEFAULT_PI_GRID))
    parser.add_argument("--lambda-grid", nargs="+", type=float, default=list(DEFAULT_LAMBDA_GRID))
    parser.add_argument("--writer-max-new-tokens", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    parser.add_argument("--sandbox-workers", type=int, default=8)
    parser.add_argument("--bootstrap-iters", type=int, default=DEFAULT_BOOTSTRAP_ITERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--enforce-eager", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    stage = Exp091Stage(args.stage)
    mode = RunMode(args.mode)

    if stage in (Exp091Stage.AUDIT_EXP087, Exp091Stage.BOTH):
        audit_payload = run_stage0_audit_exp087(
            args.exp087_json,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
            output_path=args.audit_output,
            report_path=args.audit_report,
        )
        pb_mf = audit_payload["fits"]["perm_vs_bare"]["mean_field"]
        pb_sw = audit_payload["fits"]["perm_vs_bare"]["item_switch_scratch"]
        print(
            f"[EXP-091 Stage 0] Done in {audit_payload['elapsed_seconds']:.2f}s | "
            f"mean-field slope={pb_mf['ols_slope']:.4f} -> item-switch slope={pb_sw['ols_slope']:.4f} "
            f"(boot CI [{pb_sw['task_bootstrap_slope_ci95_low']:.3f}, {pb_sw['task_bootstrap_slope_ci95_high']:.3f}]) | "
            f"scratch_prompt_changes_with_k={audit_payload['scratch_prompt_drift_audit']['prompt_mechanism']['solve_scratch_prompt_changes_with_k']}"
        )

    if stage in (Exp091Stage.PAIRED_CROSSING, Exp091Stage.BOTH):
        is_smoke = mode is RunMode.SYNTHETIC_SMOKE
        writer_model = args.writer_model or ("fake" if is_smoke else DEFAULT_WRITER_MODEL)
        readers = tuple(args.readers) if args.readers else (DEFAULT_FAKE_READERS if is_smoke else DEFAULT_READERS)
        backend_kind = exp087.BackendKind(args.backend) if args.backend else (
            exp087.BackendKind.FAKE if is_smoke else exp087.BackendKind.AUTO
        )
        task_source = exp087.TaskSource(args.task_source) if args.task_source else (
            exp087.TaskSource.SYNTHETIC if is_smoke else exp087.TaskSource.MBPPPLUS
        )
        max_tasks = args.max_tasks if args.max_tasks is not None else (
            DEFAULT_MAX_TASKS_SMOKE if is_smoke else DEFAULT_MAX_TASKS_REAL
        )
        min_paired = args.min_paired_tasks if args.min_paired_tasks is not None else (
            DEFAULT_MIN_PAIRED_SMOKE if is_smoke else DEFAULT_MIN_PAIRED_REAL
        )
        target_paired = args.target_paired_tasks if args.target_paired_tasks is not None else (
            DEFAULT_TARGET_PAIRED_SMOKE if is_smoke else DEFAULT_TARGET_PAIRED_REAL
        )

        s1_payload = run_stage1_paired_crossing(
            mode=mode,
            writer_model=writer_model,
            readers=readers,
            backend_kind=backend_kind,
            task_source=task_source,
            max_tasks=max_tasks,
            n_samples=args.n_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            min_paired_tasks=min_paired,
            target_paired_tasks=target_paired,
            pi_grid=args.pi_grid,
            lambda_grid=args.lambda_grid,
            writer_max_new_tokens=args.writer_max_new_tokens,
            max_new_tokens=args.max_new_tokens,
            sandbox_timeout_s=args.sandbox_timeout,
            sandbox_workers=args.sandbox_workers,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
            cache_dir=args.cache_dir,
            batch_size=args.batch_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            enforce_eager=args.enforce_eager,
            output_path=args.stage1_output,
            report_path=args.stage1_report,
        )
        print(
            f"[EXP-091 Stage 1] status={s1_payload['status']} mode={mode.value} "
            f"n_paired={s1_payload['paired_pool']['n_paired']}/{s1_payload['paired_pool']['n_tasks_scanned']} "
            f"in {s1_payload['total_seconds']:.2f}s"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
