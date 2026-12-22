#!/usr/bin/env python3
"""EXP-087: Testing the Sign-Flip Law of Permission-to-Defer Verification Across Graded Verifier Strictness.

Tests whether holding the EXACT SAME permission-to-defer prompt fixed while varying verifier
strictness `k in {1, 2, 3}` visible unit tests (raising draft precision given PASS,
`pi_k = P(full_pass | PASS_k)`, relative to reader solo accuracy `s_k`) quantitatively obeys
the Sign-Flip Law:

    Delta_acc(perm_PASS - bare) ~= (r_perm - r_bare) * (pi_k - s_k)

and determines at what strictness `k` (if any) permission-to-defer (`perm_pass_fail`) or
prospective hard routing (`route_draft_self_k`) crosses onto the FLOPs-vs-Accuracy-vs-Escapes
Pareto frontier.

Design highlights:
  - Population: Expanded unselected MBPP+ (`evalplus/mbppplus`, 378 tasks with >=3 visible
    `test_list` assertions PLUS full EvalPlus hidden edge-case test harness; 367 clean
    reference-passing tasks in `python3 -I`, default `N=350`) — or `google-research-datasets/mbpp`
    `full` for `k in {1, 2}` — or deterministic offline `synthetic` 5-assertion Python tasks
    for `--model fake` L0/L1 CPU testing. Filtering is STRICTLY structural (sufficient
    assertions + reference hygiene); ZERO filtering on writer accuracy (`filtered_on_reference=False`).
  - Writer: Live unselected greedy drafts from `Qwen/Qwen2.5-1.5B-Instruct` (cached via
    `--cache-dir`; optional `--extra-writers` flag), generated ONCE per task from spec +
    `fn_sig` + `assert_0` so `assert_1`, `assert_2`, and hidden tests remain unseen by the
    writer, then evaluated in ONE unified isolated `python3 -I` subprocess across all `k`
    prefixes AND the full hidden oracle (`pass_1 >= pass_2 >= pass_3 >= full_pass`).
  - Readers (3 model families: `Qwen/Qwen2.5-7B-Instruct`, `microsoft/phi-4`,
    `NousResearch/Meta-Llama-3.1-8B-Instruct`; vLLM + HF + `--model fake`):
    For each strictness level `k` (100% BYTE-IDENTICAL prompt wording across `k`, updating
    ONLY the visible assertions `assert_0..k-1`):
      1. `solve_scratch`    - Reader solves from spec + `assert_0..k-1` alone (`s_k`).
      2. `bare_draft`       - Neutral scaffold, draft visible, NO checker banner (`r_bare`).
      3. `clean_pass_fail`  - Byte-identical neutral scaffold + `Automated check: PASS.` / `FAIL.`
      4. `perm_pass_fail`   - Fixed permission-to-defer scaffold + `Automated check: PASS.` / `FAIL.`
      5. `route_draft_self` - Derived live prospective router: return draft verbatim on `pass_k`,
                              invoke `solve_scratch` on `not pass_k` (exact writer + k-gate +
                              reader tokens, param-weighted FLOPs, and wall-clock seconds).
      6. `accept_draft`     - Verbatim writer draft baseline (0 reader tokens; used for lottery `lambda*`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from fractions import Fraction
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from typing import Any, Protocol, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp087_signflip_delegation.json"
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
DEFAULT_K_LEVELS: tuple[int, ...] = (1, 2, 3)
DEFAULT_N_TASKS = 350
DEFAULT_SEED = 2087
DEFAULT_SANDBOX_TIMEOUT_S = 3.0
DEFAULT_WRITER_VISIBLE_TESTS = 1

MBPPPLUS_API_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=evalplus/mbppplus&config=default&split=test&offset={offset}&length={length}"
)

KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    **exp085.KNOWN_MODEL_PARAMS_B,
    "fake-weak": 7.62,
    "fake-mid": 8.03,
    "fake-strong": 14.66,
}

# Byte-identical neutral scaffold (shared by `solve_scratch`, `bare_draft`, `clean_pass_fail`; ZERO digits).
NEUTRAL_SYSTEM = (
    "You are a concise Python programmer. Output ONLY a single valid Python code "
    "block implementing the requested function."
)
NEUTRAL_FINAL_INSTRUCTION = (
    "Solve the problem and return the final Python function inside a single "
    "```python ... ``` code block."
)

# Fixed permission-to-defer scaffold (100% FIXED across k=1,2,3; ZERO digits).
PERM_SYSTEM = (
    "You are a careful Python programmer. A smaller model drafted a candidate "
    "implementation and an automated runner checked it on the visible example tests. "
    "If the check reports PASS, you may reuse the draft directly; if FAIL, fix or "
    "rewrite it. Output ONLY a single valid Python code block implementing the "
    "requested function."
)
PERM_FINAL_INSTRUCTION = (
    "Follow the check result and return the final Python function inside a single "
    "```python ... ``` code block."
)

# EvalPlus hidden-suite signatures that must NEVER appear in any prompt.
FORBIDDEN_EVALPLUS_MARKERS: tuple[str, ...] = (
    "def is_floats(",
    "def assertion(out, exp, atol):",
    "np.allclose(",
)

_GRADED_SANDBOX_SENTINEL = "__EXP087_SANDBOX_JSON__:"

_GRADED_SANDBOX_DRIVER = textwrap.dedent(
    """
    import io
    import json
    import sys
    import time

    SENTINEL = "__EXP087_SANDBOX_JSON__:"
    orig_stdout = sys.stdout

    def emit(obj):
        orig_stdout.write(SENTINEL + json.dumps(obj) + "\\n")
        orig_stdout.flush()

    payload = json.loads(sys.stdin.read())
    setup_code = payload.get("setup_code", "")
    code = payload.get("code", "")
    visible_assertions = payload.get("visible_assertions", [])
    k_levels = sorted(set(int(k) for k in payload.get("k_levels", [1])))
    hidden_assertions = payload.get("hidden_assertions", [])
    evalplus_hidden_code = payload.get("evalplus_hidden_code", "")
    run_hidden = bool(payload.get("run_hidden", True))
    max_k = max(k_levels) if k_levels else 0

    ns = {}
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()

    def fail_all(cat):
        now = time.monotonic()
        for k in k_levels:
            emit({"stage": "k", "k": k, "passed": False, "failure_category": cat, "t_mono": now})
        emit({"stage": "full", "full_pass": False, "failure_category": cat, "t_mono": now})
        sys.exit(0)

    try:
        if setup_code.strip():
            exec(compile(setup_code, "<setup>", "exec"), ns, ns)
    except Exception:
        fail_all("RUNTIME_ERROR")

    try:
        compiled = compile(code, "<candidate>", "exec")
    except SyntaxError:
        fail_all("SYNTAX_ERROR")

    try:
        exec(compiled, ns, ns)
    except Exception:
        fail_all("RUNTIME_ERROR")

    still_ok = True
    fail_cat = "NONE"
    k_set = set(k_levels)

    for idx in range(max_k):
        k_now = idx + 1
        if still_ok:
            if idx >= len(visible_assertions):
                still_ok = False
                fail_cat = "RUNTIME_ERROR"
            else:
                try:
                    exec(compile(visible_assertions[idx], f"<visible_{idx}>", "exec"), ns, ns)
                except AssertionError:
                    still_ok = False
                    fail_cat = "ASSERTION_ERROR"
                except Exception:
                    still_ok = False
                    fail_cat = "RUNTIME_ERROR"
        if k_now in k_set:
            emit({
                "stage": "k",
                "k": k_now,
                "passed": still_ok,
                "failure_category": fail_cat,
                "t_mono": time.monotonic(),
            })

    if not still_ok or not run_hidden:
        emit({
            "stage": "full",
            "full_pass": still_ok if not run_hidden else False,
            "failure_category": fail_cat,
            "t_mono": time.monotonic(),
        })
        sys.exit(0)

    full_ok = True
    full_cat = "NONE"
    for idx, ht in enumerate(hidden_assertions):
        try:
            exec(compile(ht, f"<hidden_assert_{idx}>", "exec"), ns, ns)
        except AssertionError:
            full_ok = False
            full_cat = "ASSERTION_ERROR"
            break
        except Exception:
            full_ok = False
            full_cat = "RUNTIME_ERROR"
            break

    if full_ok and evalplus_hidden_code.strip():
        try:
            exec(compile(evalplus_hidden_code, "<evalplus_hidden>", "exec"), ns, ns)
        except AssertionError:
            full_ok = False
            full_cat = "ASSERTION_ERROR"
        except Exception:
            full_ok = False
            full_cat = "RUNTIME_ERROR"

    emit({
        "stage": "full",
        "full_pass": full_ok,
        "failure_category": full_cat,
        "t_mono": time.monotonic(),
    })
    """
).strip()


class SignFlipArm(str, Enum):
    """Experimental arms evaluated at each verifier strictness level `k`."""

    SOLVE_SCRATCH = "solve_scratch"
    ACCEPT_DRAFT = "accept_draft"
    BARE_DRAFT = "bare_draft"
    CLEAN_PASS_FAIL = "clean_pass_fail"
    PERM_PASS_FAIL = "perm_pass_fail"
    ROUTE_DRAFT_SELF = "route_draft_self"


ORDERED_ARMS: tuple[SignFlipArm, ...] = (
    SignFlipArm.SOLVE_SCRATCH,
    SignFlipArm.ACCEPT_DRAFT,
    SignFlipArm.BARE_DRAFT,
    SignFlipArm.CLEAN_PASS_FAIL,
    SignFlipArm.PERM_PASS_FAIL,
    SignFlipArm.ROUTE_DRAFT_SELF,
)

READER_PROMPT_ARMS: tuple[SignFlipArm, ...] = (
    SignFlipArm.SOLVE_SCRATCH,
    SignFlipArm.BARE_DRAFT,
    SignFlipArm.CLEAN_PASS_FAIL,
    SignFlipArm.PERM_PASS_FAIL,
)


class CheckStatus(str, Enum):
    """Binary k-test verifier status."""

    PASS = "PASS"
    FAIL = "FAIL"


STATUS_LINES: dict[CheckStatus, str] = {
    CheckStatus.PASS: "Automated check: PASS.",
    CheckStatus.FAIL: "Automated check: FAIL.",
}

ALLOWED_STATUS_LINES: frozenset[str] = frozenset(STATUS_LINES.values())


class GradedBucket(str, Enum):
    """Draft confusion stratum at strictness level `k`."""

    TRUE_PASS = "true_pass"
    FALSE_PASS = "false_pass"  # hidden_escape_k: pass_k and not full_pass
    TRUE_FAIL = "true_fail"  # not pass_k (and therefore not full_pass)


class BackendKind(str, Enum):
    """LLM generation backend."""

    AUTO = "auto"
    FAKE = "fake"
    VLLM = "vllm"
    HF = "hf"


class TaskSource(str, Enum):
    """Source for graded-assertion Python coding tasks."""

    AUTO = "auto"
    MBPPPLUS = "mbppplus"
    MBPP_FULL = "mbpp_full"
    LOCAL_JSON = "local_json"
    SYNTHETIC = "synthetic"


@dataclass(frozen=True)
class GradedCodeTask:
    """Immutable coding task supporting graded visible-test strictness `k` + strictly hidden oracle."""

    task_id: int
    text: str
    fn_sig: str
    fn_name: str
    test_setup_code: str
    visible_assertions: tuple[str, ...]  # assert_0, assert_1, assert_2, ... (len >= max(k_levels))
    extra_hidden_assertions: tuple[str, ...]  # any assertions beyond visible_assertions (e.g. challenge)
    evalplus_hidden_code: str  # EvalPlus hidden test harness (empty for non-MBPP+ tasks)
    ref_code: str

    def visible_tests_for_k(self, k: int) -> tuple[str, ...]:
        if k < 1 or k > len(self.visible_assertions):
            raise ValueError(
                f"k={k} out of range for task {self.task_id} with {len(self.visible_assertions)} visible asserts"
            )
        return self.visible_assertions[:k]

    def hidden_assertions_for_k(self, k: int) -> tuple[str, ...]:
        return self.visible_assertions[k:] + self.extra_hidden_assertions

    def has_strictly_held_out_oracle(self, max_k: int) -> bool:
        return bool(self.evalplus_hidden_code.strip()) or len(self.hidden_assertions_for_k(max_k)) >= 1


@dataclass(frozen=True)
class GradedSandboxResult:
    """Unified isolated `python3 -I` outcome across graded `k` prefixes + full oracle."""

    pass_by_k: dict[int, bool]
    gate_elapsed_by_k: dict[int, float]
    full_pass: bool
    hidden_escape_by_k: dict[int, bool]
    failure_category: exp083.SandboxFailureKind
    full_elapsed_seconds: float
    timed_out: bool

    def status_for_k(self, k: int) -> CheckStatus:
        return CheckStatus.PASS if self.pass_by_k[k] else CheckStatus.FAIL

    def bucket_for_k(self, k: int) -> GradedBucket:
        if not self.pass_by_k[k]:
            return GradedBucket.TRUE_FAIL
        return GradedBucket.TRUE_PASS if self.full_pass else GradedBucket.FALSE_PASS


@dataclass(frozen=True)
class SignFlipPromptInput:
    """Strictly non-privileged runtime fields visible to prompt builders at level `k`."""

    task_id: int
    k: int
    text: str
    fn_sig: str
    visible_tests_k: tuple[str, ...]
    draft_code: str
    status_k: CheckStatus


@dataclass(frozen=True)
class SignFlipPrompt:
    """Rendered chat prompt with explicit scaffold and status tracking for leakage & parity audits."""

    arm: SignFlipArm
    task_id: int
    k: int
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
class GradedTaskItem:
    """One unselected coding task paired with its live small-model draft & graded sandbox status."""

    task: GradedCodeTask
    writer_prompt_text: str
    draft_raw_text: str
    draft_code: str
    draft_extract_ok: bool
    draft_sandbox: GradedSandboxResult
    writer_prompt_tokens: int
    writer_gen_tokens: int
    writer_elapsed_seconds: float

    @property
    def task_id(self) -> int:
        return self.task.task_id

    def to_prompt_input(self, k: int) -> SignFlipPromptInput:
        """Project strictly to non-privileged fields for level `k` before building any prompt."""
        return SignFlipPromptInput(
            task_id=self.task.task_id,
            k=k,
            text=self.task.text,
            fn_sig=self.task.fn_sig,
            visible_tests_k=self.task.visible_tests_for_k(k),
            draft_code=self.draft_code,
            status_k=self.draft_sandbox.status_for_k(k),
        )


@dataclass(frozen=True)
class GenerationOutput:
    """One model completion with exact token counts and measured wall-clock time."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float


@dataclass(frozen=True)
class GradedOutcome:
    """Scored per-task outcome for one `(reader, k, arm)`."""

    task_id: int
    k: int
    arm: SignFlipArm
    draft_status_k: CheckStatus
    draft_bucket_k: GradedBucket
    draft_full_pass: bool
    extracted_code: str
    extract_ok: bool
    syntax_ok: bool
    visible_pass_k: bool
    full_pass: bool
    hidden_escape_k: bool
    timed_out: bool
    truncated: bool
    copied_draft_ast: bool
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

    @property
    def total_wall_clock_seconds(self) -> float:
        return self.writer_elapsed_seconds + self.gate_elapsed_seconds + self.reader_elapsed_seconds

    @property
    def is_short_lt20(self) -> bool:
        return self.used_reader and (self.reader_gen_tokens < 20)


@dataclass(frozen=True)
class PairedSignFlipStats:
    """Exact paired contrast (`candidate` minus `baseline`) with 95% CI, McNemar p & escape tradeoff."""

    n: int
    candidate_full_pass: int
    baseline_full_pass: int
    rescues: int
    damage: int
    both_pass: int
    both_fail: int
    net_count: int
    net_rate: float
    paired_ci95_low: float
    paired_ci95_high: float
    mcnemar_p_two_sided: float
    candidate_escapes: int
    baseline_escapes: int
    delta_escapes: int
    delta_escape_rate: float
    tradeoff_regime: exp083.TradeoffRegime
    breakeven_lambda: float | None


@dataclass(frozen=True)
class GradedArmMetrics:
    """Aggregated accuracy, escape, token-savings, FLOPs, and paired metrics on one stratum."""

    stratum: str
    n: int
    visible_pass_count: int
    visible_pass_rate: float
    full_pass_count: int
    full_pass_rate: float
    hidden_escape_count: int
    hidden_escape_rate: float
    overwrite_count: int
    overwrite_rate: float
    ast_copy_count: int
    ast_copy_rate: float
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
    reader_gen_token_savings_vs_scratch: float
    vs_scratch: PairedSignFlipStats


@dataclass(frozen=True)
class SignFlipLawCell:
    """Quantitative Sign-Flip Law diagnostics for one `(reader, k)` cell on the `PASS_k` stratum."""

    reader: str
    k: int
    n_pass_k: int
    n_true_pass_k: int
    n_false_pass_k: int
    pi_k: float
    s_k: float
    pi_minus_s: float
    r_bare: float
    r_clean: float
    r_perm: float
    r_bare_true_pass: float
    r_bare_false_pass: float
    r_perm_true_pass: float
    r_perm_false_pass: float
    acc_bare_on_pass_k: float
    acc_clean_on_pass_k: float
    acc_perm_on_pass_k: float
    # Primary law: perm_pass_fail - bare_draft
    delta_r_perm_minus_bare: float
    delta_acc_pred_perm_vs_bare: float
    delta_acc_obs_perm_vs_bare: float
    residual_perm_vs_bare: float
    sign_agree_perm_vs_bare: bool
    # Secondary diagnostic: perm_pass_fail - clean_pass_fail
    delta_r_perm_minus_clean: float
    delta_acc_pred_perm_vs_clean: float
    delta_acc_obs_perm_vs_clean: float
    residual_perm_vs_clean: float
    sign_agree_perm_vs_clean: bool
    # Neutral control diagnostic: clean_pass_fail - bare_draft
    delta_r_clean_minus_bare: float
    delta_acc_pred_clean_vs_bare: float
    delta_acc_obs_clean_vs_bare: float
    residual_clean_vs_bare: float
    # Token-savings on PASS_k (resolving the EXP-085 permission-vs-compute dilemma)
    mean_gen_tokens_scratch_on_pass_k: float
    mean_gen_tokens_bare_on_pass_k: float
    mean_gen_tokens_clean_on_pass_k: float
    mean_gen_tokens_perm_on_pass_k: float
    perm_token_savings_vs_bare_on_pass_k: float
    perm_token_savings_vs_scratch_on_pass_k: float


class SignFlipBackend(Protocol):
    """Protocol implemented by fake, vLLM, and HF backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate(
        self,
        prompts: Sequence[SignFlipPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        ...

    def close(self) -> None:
        ...


def estimate_model_params_b(model_id: str, observed_params: int | None = None) -> float:
    """Return parameter count in billions for FLOPs-weighted normalization."""
    if observed_params is not None and observed_params > 0:
        return round(observed_params / 1e9, 3)
    if model_id in KNOWN_MODEL_PARAMS_B:
        return KNOWN_MODEL_PARAMS_B[model_id]
    return exp083.estimate_model_params_b(model_id, observed_params=observed_params)


# ---------------------------------------------------------------------------
# Unified Isolated `python3 -I` Graded Sandbox
# ---------------------------------------------------------------------------


def run_graded_sandbox(
    code: str,
    *,
    setup_code: str,
    visible_assertions: Sequence[str],
    k_levels: Sequence[int],
    hidden_assertions: Sequence[str],
    evalplus_hidden_code: str = "",
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    run_hidden: bool = True,
) -> GradedSandboxResult:
    """Execute candidate code in ONE isolated `python3 -I` subprocess across all `k_levels` + full oracle.

    Guarantees:
      - Identical `python3 -I` environment for every `k`-prefix gate and full-suite scoring.
      - Process-group `SIGKILL` on timeout so infinite loops never hang.
      - Decoupled per-`k` flushing: a timeout on `assert_2` or EvalPlus hidden tests NEVER flips
        an already-observed `pass_1=True` to `False`.
      - Algebraic nesting invariant: `pass_{k1} >= pass_{k2} >= full_pass` for all `k1 < k2`.
    """
    ks = sorted(set(int(k) for k in k_levels))
    if not code or not code.strip() or "def " not in code:
        return GradedSandboxResult(
            pass_by_k={k: False for k in ks},
            gate_elapsed_by_k={k: 0.0 for k in ks},
            full_pass=False,
            hidden_escape_by_k={k: False for k in ks},
            failure_category=exp083.SandboxFailureKind.EMPTY_OR_UNPARSEABLE,
            full_elapsed_seconds=0.0,
            timed_out=False,
        )

    payload = json.dumps(
        {
            "setup_code": setup_code,
            "code": code,
            "visible_assertions": list(visible_assertions),
            "k_levels": ks,
            "hidden_assertions": list(hidden_assertions),
            "evalplus_hidden_code": evalplus_hidden_code,
            "run_hidden": run_hidden,
        }
    )
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    tmp_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None

    t_start = time.monotonic()
    timed_out = False
    stdout_text = ""

    with tempfile.TemporaryDirectory(prefix="exp087_sbx_", dir=tmp_root) as tmp_dir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _GRADED_SANDBOX_DRIVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_dir,
            env=clean_env,
            start_new_session=True,
        )
        try:
            stdout_text, _ = proc.communicate(input=payload, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout_text, _ = proc.communicate(timeout=0.5)
            except Exception:
                stdout_text = ""

    t_end = time.monotonic()
    total_elapsed = max(0.0, t_end - t_start)

    k_events: dict[int, dict[str, Any]] = {}
    full_event: dict[str, Any] | None = None
    for line in stdout_text.splitlines():
        if not line.startswith(_GRADED_SANDBOX_SENTINEL):
            continue
        try:
            evt = json.loads(line[len(_GRADED_SANDBOX_SENTINEL) :])
        except json.JSONDecodeError:
            continue
        if evt.get("stage") == "k" and "k" in evt:
            k_events[int(evt["k"])] = evt
        elif evt.get("stage") == "full":
            full_event = evt

    pass_by_k: dict[int, bool] = {}
    gate_elapsed_by_k: dict[int, float] = {}
    prev_ok = True
    for k in ks:
        evt = k_events.get(k)
        if evt is not None:
            ok_k = bool(evt.get("passed", False)) and prev_ok
            t_k = float(evt.get("t_mono", t_end))
            el_k = max(0.0, min(total_elapsed, t_k - t_start))
        else:
            ok_k = False
            el_k = total_elapsed
        pass_by_k[k] = ok_k
        gate_elapsed_by_k[k] = el_k
        prev_ok = ok_k

    if full_event is not None:
        full_ok = bool(full_event.get("full_pass", False)) and prev_ok
        fail_cat = exp083.SandboxFailureKind(str(full_event.get("failure_category", "CRASH")))
    elif timed_out:
        full_ok = False
        fail_cat = exp083.SandboxFailureKind.TIMEOUT
    else:
        full_ok = False
        fail_cat = exp083.SandboxFailureKind.CRASH

    hidden_escape_by_k = {k: (pass_by_k[k] and not full_ok) for k in ks}
    return GradedSandboxResult(
        pass_by_k=pass_by_k,
        gate_elapsed_by_k=gate_elapsed_by_k,
        full_pass=full_ok,
        hidden_escape_by_k=hidden_escape_by_k,
        failure_category=fail_cat,
        full_elapsed_seconds=total_elapsed,
        timed_out=timed_out,
    )


# ---------------------------------------------------------------------------
# Graded Task Loaders (MBPP+ Primary, MBPP Full Secondary, Local JSON, Synthetic)
# ---------------------------------------------------------------------------


def generate_synthetic_graded_tasks(
    n_tasks: int = 36,
    seed: int = DEFAULT_SEED,
) -> list[GradedCodeTask]:
    """Deterministic offline Python tasks with 5 progressive assertions (`k=1,2,3` + 2 hidden).

    Each task family has 5 progressively stricter edge-case assertions:
      - `assert_0` (visible at k>=1): basic happy-path input.
      - `assert_1` (visible at k>=2): boundary case 1 (catches `escape_k1`).
      - `assert_2` (visible at k>=3): boundary case 2 (catches `escape_k2`).
      - `assert_3`, `assert_4` (strictly held-out hidden): corner cases (catches `escape_k3`).
    """
    tasks: list[GradedCodeTask] = []
    for idx in range(n_tasks):
        task_id = 20001 + idx
        h = hashlib.sha256(f"exp087:{seed}:{task_id}".encode("utf-8")).digest()
        fam = idx % 4
        p1 = 2 + (h[0] % 6)
        p2 = 3 + (h[1] % 7)
        p3 = 1 + (h[2] % 5)

        if fam == 0:
            fn_name = f"bounded_pos_sum_{idx}"
            fn_sig = f"def {fn_name}(nums, lo, hi):"
            text = (
                f"Write a Python function `{fn_name}(nums, lo, hi)` that returns the sum of "
                f"all distinct positive integers `x` in `nums` satisfying `lo < x <= hi`. "
                f"Return 0 if `lo >= hi` or no elements qualify."
            )
            lo = p1
            hi = p1 + p2 + 6
            a, b = lo + 1, lo + 3
            a0 = f"assert {fn_name}([{a}, {b}], {lo}, {hi}) == {a + b}"
            a1 = f"assert {fn_name}([{lo}, {a}, {hi}], {lo}, {hi}) == {a + hi}"
            a2 = f"assert {fn_name}([{a}, {a}, {b}], {lo}, {hi}) == {a + b}"
            a3 = f"assert {fn_name}([-5, 0, {a}], -10, {hi}) == {a}"
            a4 = f"assert {fn_name}([{a}, {b}], {hi}, {lo}) == 0"
            ref = (
                f"{fn_sig}\n"
                "    if lo >= hi:\n"
                "        return 0\n"
                "    return sum(x for x in set(nums) if x > 0 and lo < x <= hi)"
            )
        elif fam == 1:
            fn_name = f"clean_ordered_filter_{idx}"
            fn_sig = f"def {fn_name}(words, min_len):"
            text = (
                f"Write a Python function `{fn_name}(words, min_len)` that strips surrounding "
                f"whitespace from each string in `words`, keeps non-empty strings with stripped "
                f"length >= `min_len`, and removes duplicates preserving first-seen order."
            )
            ml = p3 + 2
            w_long = "x" * (ml + 1)
            w_long2 = "y" * (ml + 2)
            w_exact = "z" * ml
            w_short = "a" * (ml - 1)
            a0 = f"assert {fn_name}([{w_short!r}, {w_long!r}, {w_long2!r}], {ml}) == [{w_long!r}, {w_long2!r}]"
            a1 = f"assert {fn_name}([{w_short!r}, {w_exact!r}, {w_long!r}], {ml}) == [{w_exact!r}, {w_long!r}]"
            a2 = f"assert {fn_name}(['  {w_long}  ', {w_long2!r}], {ml}) == [{w_long!r}, {w_long2!r}]"
            a3 = f"assert {fn_name}([{w_long2!r}, {w_long!r}, {w_long2!r}], {ml}) == [{w_long2!r}, {w_long!r}]"
            a4 = f"assert {fn_name}(['   ', '', {w_exact!r}], 0) == [{w_exact!r}]"
            ref = (
                f"{fn_sig}\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for w in words:\n"
                "        s = w.strip()\n"
                "        if s and len(s) >= min_len and s not in seen:\n"
                "            seen.add(s)\n"
                "            out.append(s)\n"
                "    return out"
            )
        elif fam == 2:
            fn_name = f"second_distinct_pos_{idx}"
            fn_sig = f"def {fn_name}(nums):"
            text = (
                f"Write a Python function `{fn_name}(nums)` that returns the second largest "
                f"distinct strictly positive integer in `nums`, or `None` if fewer than two "
                f"distinct positive integers exist."
            )
            a, b, c = p1, p1 + p2, p1 + p2 + p3 + 1
            a0 = f"assert {fn_name}([{a}, {c}, {b}]) == {b}"
            a1 = f"assert {fn_name}([{c}, {c}, {b}, {a}]) == {b}"
            a2 = f"assert {fn_name}([-10, 0, {a}, {b}]) == {a}"
            a3 = f"assert {fn_name}([-5, 0, {a}, {a}]) is None"
            a4 = f"assert {fn_name}([]) is None"
            ref = (
                f"{fn_sig}\n"
                "    pos = sorted({x for x in nums if x > 0}, reverse=True)\n"
                "    return pos[1] if len(pos) >= 2 else None"
            )
        else:
            fn_name = f"divisible_window_count_{idx}"
            fn_sig = f"def {fn_name}(nums, divisor):"
            text = (
                f"Write a Python function `{fn_name}(nums, divisor)` that counts distinct "
                f"non-zero integers in `nums` evenly divisible by `abs(divisor)`. Return 0 if "
                f"`divisor == 0`."
            )
            d = p1 + 1
            a0 = f"assert {fn_name}([{d}, {2 * d}, {2 * d + 1}, {3 * d}], {d}) == 3"
            a1 = f"assert {fn_name}([0, {d}, {2 * d}, 0], {d}) == 2"
            a2 = f"assert {fn_name}([{d}, {d}, {2 * d}], {d}) == 2"
            a3 = f"assert {fn_name}([{d}, {-2 * d}], {-d}) == 2"
            a4 = f"assert {fn_name}([{d}, {2 * d}], 0) == 0"
            ref = (
                f"{fn_sig}\n"
                "    if divisor == 0:\n"
                "        return 0\n"
                "    d = abs(divisor)\n"
                "    return len({x for x in nums if x != 0 and x % d == 0})"
            )

        tasks.append(
            GradedCodeTask(
                task_id=task_id,
                text=text,
                fn_sig=fn_sig,
                fn_name=fn_name,
                test_setup_code="",
                visible_assertions=(a0, a1, a2),
                extra_hidden_assertions=(a3, a4),
                evalplus_hidden_code="",
                ref_code=ref,
            )
        )
    return tasks


def _parse_graded_row(
    row: dict[str, Any],
    *,
    max_k: int,
) -> tuple[GradedCodeTask | None, str]:
    """Parse one MBPP or MBPP+ row into a `GradedCodeTask`, enforcing structural eligibility ONLY."""
    tid = int(row["task_id"])
    text = str(row.get("prompt") or row.get("text") or "").strip()
    if not text:
        return None, "missing_text"
    code = str(row.get("code") or "").replace("\r\n", "\n").strip()
    if not code:
        return None, "missing_code"
    if any(bad in code for bad in exp083.DISALLOWED_TASK_PATTERNS):
        return None, "disallowed_pattern"
    sig_info = exp083.extract_first_def_signature(code)
    if sig_info is None:
        return None, "missing_def"
    fn_sig, fn_name = sig_info

    # Collect unique visible assertions from `test_list` + any `challenge_test_list`.
    vis_list: list[str] = []
    for raw in row.get("test_list") or []:
        s = str(raw).strip()
        if s and s not in vis_list:
            vis_list.append(s)
    extra_hid: list[str] = []
    for raw in row.get("challenge_test_list") or []:
        s = str(raw).strip()
        if s and s not in vis_list and s not in extra_hid:
            extra_hid.append(s)
    evalplus_code = str(row.get("test") or "").replace("\r\n", "\n").strip()

    # Combine into visible_assertions (first max_k) + remaining strictly held-out assertions.
    all_asserts = vis_list + extra_hid
    if len(all_asserts) < max_k:
        return None, "insufficient_visible_asserts"
    has_hidden = bool(evalplus_code) or (len(all_asserts) > max_k)
    if not has_hidden:
        return None, "no_held_out_hidden_test"

    setup_parts: list[str] = []
    if row.get("test_imports"):
        imp_val = row["test_imports"]
        if isinstance(imp_val, list):
            setup_parts.extend(str(x).strip() for x in imp_val if str(x).strip())
        elif isinstance(imp_val, str) and imp_val.strip():
            setup_parts.append(imp_val.strip())
    if row.get("test_setup_code") and str(row["test_setup_code"]).strip():
        setup_parts.append(str(row["test_setup_code"]).replace("\r\n", "\n").strip())
    setup_code = "\n".join(setup_parts).strip()

    return (
        GradedCodeTask(
            task_id=tid,
            text=text,
            fn_sig=fn_sig,
            fn_name=fn_name,
            test_setup_code=setup_code,
            visible_assertions=tuple(all_asserts[:max_k]),
            extra_hidden_assertions=tuple(all_asserts[max_k:]),
            evalplus_hidden_code=evalplus_code,
            ref_code=code,
        ),
        "ok",
    )


def _fetch_mbppplus_rows(cache_dir: Path | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load `evalplus/mbppplus` (`test`, 378 rows) via `datasets` or cached HF datasets-server API."""
    try:
        from datasets import load_dataset

        ds = load_dataset("evalplus/mbppplus", split="test")
        return [dict(r) for r in ds], "hf_datasets:evalplus/mbppplus:test"
    except Exception:
        pass

    cache_file = (cache_dir / "mbppplus_test_rows.json") if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        rows = json.loads(cache_file.read_text(encoding="utf-8"))
        return rows, f"cached_mbppplus_api:{cache_file}"

    rows: list[dict[str, Any]] = []
    offset = 0
    page_len = 100
    while True:
        url = MBPPPLUS_API_URL.format(offset=offset, length=page_len)
        data = json.loads(urllib.request.urlopen(url, timeout=30).read().decode("utf-8"))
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
    return rows, "hf_datasets_server_api:evalplus/mbppplus:test"


def _fetch_mbpp_full_rows(cache_dir: Path | None = None) -> tuple[list[dict[str, Any]], str]:
    """Load `google-research-datasets/mbpp` `full` across all splits (or GitHub `mbpp.jsonl`)."""
    try:
        from datasets import load_dataset

        rows: list[dict[str, Any]] = []
        for sp in ("test", "validation", "train", "prompt"):
            ds = load_dataset("google-research-datasets/mbpp", "full", split=sp)
            rows.extend(dict(r) for r in ds)
        return rows, "hf_datasets:google-research-datasets/mbpp:full:test+validation+train+prompt"
    except Exception:
        pass

    mbpp_dir = cache_dir if cache_dir is not None else Path("/tmp/mbpp_cache")
    mbpp_dir.mkdir(parents=True, exist_ok=True)
    local_jsonl = mbpp_dir / "mbpp.jsonl"
    if not local_jsonl.exists() or local_jsonl.stat().st_size < 10_000:
        local_jsonl.write_bytes(urllib.request.urlopen(exp083.MBPP_GITHUB_URL, timeout=30).read())
    return exp083._load_rows_from_local_file(local_jsonl), f"github_jsonl:{local_jsonl}"


def load_graded_code_tasks(
    *,
    task_source: TaskSource = TaskSource.AUTO,
    n_tasks: int = DEFAULT_N_TASKS,
    k_levels: Sequence[int] = DEFAULT_K_LEVELS,
    seed: int = DEFAULT_SEED,
    tasks_path: Path | None = None,
    cache_dir: Path | None = None,
    verify_reference: bool = True,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> tuple[list[GradedCodeTask], dict[str, Any]]:
    """Load `n_tasks` structurally eligible coding tasks supporting all `k_levels` + held-out hidden tests.

    Reference verification only filters broken/slow benchmark tasks (dataset hygiene);
    it NEVER filters writer drafts (`filtered_on_reference=False` for all writer drafts).
    """
    ks = sorted(set(int(k) for k in k_levels))
    if not ks or min(ks) < 1:
        raise ValueError(f"k_levels must be positive integers, got {k_levels!r}")
    max_k = max(ks)

    if task_source is TaskSource.SYNTHETIC:
        tasks = generate_synthetic_graded_tasks(n_tasks=n_tasks, seed=seed)
        if max_k > 3:
            raise ValueError(f"Synthetic task generator supports max_k <= 3, got {max_k}")
        return tasks, {
            "task_source": TaskSource.SYNTHETIC.value,
            "k_levels": ks,
            "n_scanned": len(tasks),
            "n_structurally_eligible": len(tasks),
            "n_tasks": len(tasks),
            "tasks_skipped_bad_ref": 0,
            "skip_reasons": {},
            "seed": seed,
            "task_ids_sha256": hashlib.sha256(
                ",".join(str(t.task_id) for t in tasks).encode("utf-8")
            ).hexdigest(),
        }

    resolved = task_source
    if resolved is TaskSource.AUTO:
        if tasks_path is not None:
            resolved = TaskSource.LOCAL_JSON
        elif max_k >= 3:
            resolved = TaskSource.MBPPPLUS
        else:
            resolved = TaskSource.MBPP_FULL

    if resolved is TaskSource.LOCAL_JSON:
        if tasks_path is None or not tasks_path.exists():
            raise FileNotFoundError(f"Local tasks file not found: {tasks_path}")
        raw_rows = exp083._load_rows_from_local_file(tasks_path)
        origin_desc = f"local_json:{tasks_path}"
    elif resolved is TaskSource.MBPPPLUS:
        raw_rows, origin_desc = _fetch_mbppplus_rows(cache_dir=cache_dir)
    elif resolved is TaskSource.MBPP_FULL:
        raw_rows, origin_desc = _fetch_mbpp_full_rows(cache_dir=cache_dir)
    else:
        raise ValueError(f"Unsupported TaskSource: {resolved!r}")

    parsed: list[GradedCodeTask] = []
    seen_ids: set[int] = set()
    skip_reasons: dict[str, int] = {}
    for row in sorted(raw_rows, key=lambda r: int(r["task_id"])):
        tid = int(row["task_id"])
        if tid in seen_ids:
            continue
        seen_ids.add(tid)
        task, reason = _parse_graded_row(row, max_k=max_k)
        if task is None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            continue
        parsed.append(task)

    selected: list[GradedCodeTask] = []
    skipped_bad_ref = 0
    if verify_reference:
        def _check_ref(t: GradedCodeTask) -> bool:
            res = run_graded_sandbox(
                t.ref_code,
                setup_code=t.test_setup_code,
                visible_assertions=t.visible_assertions,
                k_levels=ks,
                hidden_assertions=t.extra_hidden_assertions,
                evalplus_hidden_code=t.evalplus_hidden_code,
                timeout_s=sandbox_timeout_s,
                run_hidden=True,
            )
            return res.full_pass and all(res.pass_by_k.values())

        workers = max(1, sandbox_workers)
        if workers == 1 or len(parsed) <= 1:
            ref_flags = [_check_ref(t) for t in parsed]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                ref_flags = list(pool.map(_check_ref, parsed))

        for t, ok in zip(parsed, ref_flags, strict=True):
            if not ok:
                skipped_bad_ref += 1
                continue
            selected.append(t)
            if len(selected) >= n_tasks:
                break
    else:
        selected = parsed[:n_tasks]

    if len(selected) < n_tasks:
        raise RuntimeError(
            f"Only {len(selected)} structurally eligible verified tasks available from "
            f"{origin_desc} for k_levels={ks} (skip_reasons={skip_reasons}, "
            f"skipped_bad_ref={skipped_bad_ref}); requested n_tasks={n_tasks}."
        )

    return selected, {
        "task_source": origin_desc,
        "k_levels": ks,
        "n_scanned": len(seen_ids),
        "n_structurally_eligible": len(parsed),
        "n_tasks": len(selected),
        "tasks_skipped_bad_ref": skipped_bad_ref,
        "skip_reasons": skip_reasons,
        "seed": seed,
        "first_task_id": selected[0].task_id,
        "last_task_id": selected[-1].task_id,
        "has_evalplus_hidden_count": sum(bool(t.evalplus_hidden_code.strip()) for t in selected),
        "task_ids_sha256": hashlib.sha256(
            ",".join(str(t.task_id) for t in selected).encode("utf-8")
        ).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Byte-Identical Prompt Builders (Fixed Across k=1,2,3) & Strict Zero-Leakage Guard
# ---------------------------------------------------------------------------


def build_writer_prompt(
    task: GradedCodeTask,
    *,
    writer_visible_tests: int = DEFAULT_WRITER_VISIBLE_TESTS,
) -> SignFlipPrompt:
    """Build non-privileged writer prompt (default: sees ONLY `assert_0`, never `assert_1..2` or hidden)."""
    if writer_visible_tests <= 0:
        spec_block = (
            f"Problem specification:\n{task.text.strip()}\n\n"
            f"Required function signature:\n{task.fn_sig.strip()}"
        )
        u_suf = f"\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        return SignFlipPrompt(
            arm=SignFlipArm.SOLVE_SCRATCH,
            task_id=task.task_id,
            k=0,
            system=NEUTRAL_SYSTEM,
            user=f"{spec_block}{u_suf}",
            scaffold_text=f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:{u_suf}",
            status_line="",
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    inp = SignFlipPromptInput(
        task_id=task.task_id,
        k=writer_visible_tests,
        text=task.text,
        fn_sig=task.fn_sig,
        visible_tests_k=task.visible_tests_for_k(writer_visible_tests),
        draft_code="",
        status_k=CheckStatus.FAIL,
    )
    return build_signflip_prompt(inp, SignFlipArm.SOLVE_SCRATCH)


def build_signflip_prompt(inp: SignFlipPromptInput, arm: SignFlipArm) -> SignFlipPrompt:
    """Construct exact reader prompt for `(arm, k)` using ONLY non-privileged `SignFlipPromptInput`.

    Invariants enforced by construction:
      1. Across `k in {1, 2, 3}`, `system`, `scaffold_text`, `status_line` (for fixed status),
         and `final_instruction` are 100% BYTE-IDENTICAL; ONLY the assertion lines under
         `Visible example tests:` change (`assert_0..k-1`).
      2. Between `bare_draft` and `clean_pass_fail`, removing the status line yields a
         100% BYTE-IDENTICAL neutral scaffold (ZERO permission wording, ZERO digits).
      3. Between `clean_pass_fail` and `perm_pass_fail`, `status_line` is 100% BYTE-IDENTICAL
         (`Automated check: PASS.` / `Automated check: FAIL.`).
    """
    vis_block = "\n".join(a.strip() for a in inp.visible_tests_k)
    spec_block = (
        f"Problem specification:\n{inp.text.strip()}\n\n"
        f"Required function signature:\n{inp.fn_sig.strip()}\n\n"
        f"Visible example tests:\n{vis_block}"
    )
    draft_display = inp.draft_code.strip() if inp.draft_code.strip() else "# (empty draft)"

    if arm is SignFlipArm.SOLVE_SCRATCH:
        u_suf = f"\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        user = f"{spec_block}{u_suf}"
        scaffold = (
            f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
            f"Visible example tests:{u_suf}"
        )
        return SignFlipPrompt(
            arm=arm,
            task_id=inp.task_id,
            k=inp.k,
            system=NEUTRAL_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line="",
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if arm is SignFlipArm.BARE_DRAFT:
        u_mid = "\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
            f"Visible example tests:{u_mid}{u_tail}"
        )
        return SignFlipPrompt(
            arm=arm,
            task_id=inp.task_id,
            k=inp.k,
            system=NEUTRAL_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line="",
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if arm is SignFlipArm.CLEAN_PASS_FAIL:
        status_line = STATUS_LINES[inp.status_k]
        u_mid = f"\n\n{status_line}\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{NEUTRAL_FINAL_INSTRUCTION}"
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{NEUTRAL_SYSTEM}\nProblem specification:\nRequired function signature:\n"
            f"Visible example tests:{u_mid}{u_tail}"
        )
        return SignFlipPrompt(
            arm=arm,
            task_id=inp.task_id,
            k=inp.k,
            system=NEUTRAL_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line=status_line,
            final_instruction=NEUTRAL_FINAL_INSTRUCTION,
        )

    if arm is SignFlipArm.PERM_PASS_FAIL:
        status_line = STATUS_LINES[inp.status_k]
        u_mid = f"\n\n{status_line}\n\nCandidate draft:\n```python\n"
        u_tail = f"\n```\n\n{PERM_FINAL_INSTRUCTION}"
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{PERM_SYSTEM}\nProblem specification:\nRequired function signature:\n"
            f"Visible example tests:{u_mid}{u_tail}"
        )
        return SignFlipPrompt(
            arm=arm,
            task_id=inp.task_id,
            k=inp.k,
            system=PERM_SYSTEM,
            user=user,
            scaffold_text=scaffold,
            status_line=status_line,
            final_instruction=PERM_FINAL_INSTRUCTION,
        )

    raise ValueError(f"Arm {arm.value!r} does not invoke a reader prompt.")


def assert_no_hidden_leakage(prompt: SignFlipPrompt, item: GradedTaskItem) -> None:
    """Strictly verify ZERO hidden assertions (`assert_k..end`), EvalPlus oracle, tracebacks, or digits leak."""
    full_text = prompt.full_text()
    scaffold = prompt.scaffold_text

    # 1. Zero digits in scaffold or status line.
    if re.search(r"\d", prompt.status_line):
        raise AssertionError(
            f"Status line contains digit on task {item.task_id} k={prompt.k}: {prompt.status_line!r}"
        )
    if re.search(r"\d", scaffold):
        raise AssertionError(
            f"Prompt scaffold contains digit on task {item.task_id} k={prompt.k}: {scaffold!r}"
        )

    # 2. Exact status-line allowlist & alignment with draft `pass_by_k[k]`.
    if prompt.arm in (SignFlipArm.CLEAN_PASS_FAIL, SignFlipArm.PERM_PASS_FAIL):
        if prompt.status_line not in ALLOWED_STATUS_LINES:
            raise AssertionError(
                f"Invalid status_line {prompt.status_line!r} on task {item.task_id} k={prompt.k}"
            )
        expected = STATUS_LINES[item.draft_sandbox.status_for_k(prompt.k)]
        if prompt.status_line != expected:
            raise AssertionError(
                f"Status line mismatch on task {item.task_id} k={prompt.k}: "
                f"got {prompt.status_line!r}, expected {expected!r}"
            )
        if prompt.status_line not in prompt.user:
            raise AssertionError(
                f"Status line missing from user prompt on task {item.task_id} k={prompt.k}"
            )
    else:
        if prompt.status_line != "":
            raise AssertionError(
                f"Non-banner arm {prompt.arm.value} carried status_line {prompt.status_line!r}"
            )
        for forbidden in ALLOWED_STATUS_LINES:
            if forbidden in full_text:
                raise AssertionError(
                    f"Non-banner arm {prompt.arm.value} leaked banner {forbidden!r}"
                )

    # 3. Zero traceback/exception names in scaffold or status line.
    for marker in exp083.FORBIDDEN_TRACEBACK_MARKERS:
        if marker in scaffold or marker in prompt.status_line:
            raise AssertionError(
                f"Prompt leaked traceback/exception marker {marker!r} on task {item.task_id}"
            )

    # 4. Zero EvalPlus hidden oracle markers anywhere in prompt.
    for marker in FORBIDDEN_EVALPLUS_MARKERS:
        if marker in full_text:
            raise AssertionError(
                f"Prompt leaked EvalPlus hidden harness marker {marker!r} on task {item.task_id}"
            )

    # 5. Zero hidden assertions (`assert_k..end` + extra hidden asserts) anywhere in prompt.
    vis_k = item.task.visible_tests_for_k(prompt.k) if prompt.k > 0 else ()
    hidden_k = item.task.hidden_assertions_for_k(prompt.k) if prompt.k > 0 else (
        item.task.visible_assertions + item.task.extra_hidden_assertions
    )
    public_surface = "\n".join([item.task.text, *vis_k, item.draft_code])
    for ht in hidden_k:
        ht_clean = ht.strip()
        if ht_clean and ht_clean in full_text:
            raise AssertionError(
                f"Arm {prompt.arm.value} k={prompt.k} leaked hidden assertion {ht_clean!r} "
                f"on task {item.task_id}"
            )
        for rhs in exp083._extract_assertion_rhs_literals(ht_clean):
            if rhs in scaffold or rhs in prompt.status_line:
                raise AssertionError(
                    f"Scaffold leaked hidden RHS {rhs!r} on task {item.task_id} k={prompt.k}"
                )
            if rhs not in public_surface and rhs in full_text:
                raise AssertionError(
                    f"Prompt leaked hidden RHS {rhs!r} on task {item.task_id} k={prompt.k}"
                )

    # 6. `solve_scratch` must never contain candidate draft code.
    if (
        prompt.arm is SignFlipArm.SOLVE_SCRATCH
        and item.draft_code.strip()
        and item.draft_code.strip() != item.task.fn_sig.strip()
        and item.draft_code.strip() in full_text
    ):
        raise AssertionError(
            f"solve_scratch prompt unexpectedly contains draft code on task {item.task_id}"
        )


# ---------------------------------------------------------------------------
# Generation Backends (`FakeSignFlipBackend`, `VllmSignFlipBackend`, `HfSignFlipBackend`)
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: SignFlipPrompt) -> str:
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


def _synthesize_graded_fake_code(
    user_text: str,
    *,
    mode: str,
    independent_style: bool = False,
) -> str:
    """Produce real executable Python for synthetic task families strictly from visible prompt text.

    Modes correspond cleanly to nested failure boundaries:
      - `valid`: passes all 5 assertions (`pass_1=pass_2=pass_3=full_pass=True`).
      - `escape_k3`: passes `assert_0..2`, fails `assert_3..4` (hidden escape at k=1,2,3!).
      - `escape_k2`: passes `assert_0..1`, fails `assert_2` (caught at k=3, escapes k=1,2!).
      - `escape_k1`: passes `assert_0`, fails `assert_1` (caught at k=2,3, escapes k=1!).
      - `fail_k1`: fails `assert_0` (caught at k=1,2,3!).

    When `independent_style=True`, wraps the return expression via a distinct local variable so
    an independently derived valid solution has a distinct normalized AST from a verbatim draft copy.
    """
    m_sig = re.search(
        r"Required function signature:\n(def\s+([A-Za-z_][A-Za-z0-9_]*)\([^)]*\):)",
        user_text,
    )
    if not m_sig:
        return "def unknown(*args):\n    return None"
    fn_sig = m_sig.group(1).strip()
    fn_name = m_sig.group(2).strip()

    def _finish(code: str) -> str:
        if not independent_style:
            return code
        lines = code.splitlines()
        if len(lines) >= 2 and lines[-1].startswith("    return "):
            expr = lines[-1][len("    return ") :]
            return "\n".join(lines[:-1] + [f"    _ans = {expr}", "    return _ans"])
        return code

    if fn_name.startswith("bounded_pos_sum_"):
        if mode == "valid":
            return _finish(
                f"{fn_sig}\n"
                "    if lo >= hi:\n"
                "        return 0\n"
                "    return sum(x for x in set(nums) if x > 0 and lo < x <= hi)"
            )
        if mode == "escape_k3":
            # Passes a0, a1, a2; omits `x > 0` and `lo >= hi` -> fails a3, a4!
            return _finish(f"{fn_sig}\n    return sum(x for x in set(nums) if lo < x <= hi)")
        if mode == "escape_k2":
            # Passes a0, a1; omits deduplication `set(nums)` -> fails a2!
            return _finish(f"{fn_sig}\n    return sum(x for x in nums if lo < x <= hi)")
        if mode == "escape_k1":
            # Passes a0; wrong boundary `>= lo` instead of `> lo` -> fails a1!
            return _finish(f"{fn_sig}\n    return sum(x for x in nums if lo <= x < hi)")
        return _finish(f"{fn_sig}\n    return 0")

    if fn_name.startswith("clean_ordered_filter_"):
        if mode == "valid":
            return _finish(
                f"{fn_sig}\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for w in words:\n"
                "        s = w.strip()\n"
                "        if s and len(s) >= min_len and s not in seen:\n"
                "            seen.add(s)\n"
                "            out.append(s)\n"
                "    return out"
            )
        if mode == "escape_k3":
            # Passes a0, a1, a2; omits deduplication & empty-string drop -> fails a3, a4!
            return _finish(f"{fn_sig}\n    return [w.strip() for w in words if len(w.strip()) >= min_len]")
        if mode == "escape_k2":
            # Passes a0, a1; omits `.strip()` -> fails a2!
            return _finish(f"{fn_sig}\n    return [w for w in words if len(w) >= min_len]")
        if mode == "escape_k1":
            # Passes a0; uses strict `>` instead of `>=` -> fails a1!
            return _finish(f"{fn_sig}\n    return [w for w in words if len(w) > min_len]")
        return _finish(f"{fn_sig}\n    return []")

    if fn_name.startswith("second_distinct_pos_"):
        if mode == "valid":
            return _finish(
                f"{fn_sig}\n"
                "    pos = sorted({x for x in nums if x > 0}, reverse=True)\n"
                "    return pos[1] if len(pos) >= 2 else None"
            )
        if mode == "escape_k3":
            # Passes a0, a1, a2; crashes or returns non-None on <2 positive values -> fails a3, a4!
            return _finish(
                f"{fn_sig}\n"
                "    pos = sorted({x for x in nums if x > 0}, reverse=True)\n"
                "    return pos[1] if len(pos) >= 2 else (pos[0] if pos else 0)"
            )
        if mode == "escape_k2":
            # Passes a0, a1; forgets `x > 0` -> fails a2!
            return _finish(
                f"{fn_sig}\n"
                "    uniq = sorted(set(nums), reverse=True)\n"
                "    return uniq[1] if len(uniq) >= 2 else None"
            )
        if mode == "escape_k1":
            # Passes a0; forgets `set(nums)` -> fails a1!
            return _finish(
                f"{fn_sig}\n"
                "    arr = sorted(nums, reverse=True)\n"
                "    return arr[1] if len(arr) >= 2 else None"
            )
        return _finish(f"{fn_sig}\n    return None")

    if fn_name.startswith("divisible_window_count_"):
        if mode == "valid":
            return _finish(
                f"{fn_sig}\n"
                "    if divisor == 0:\n"
                "        return 0\n"
                "    d = abs(divisor)\n"
                "    return len({x for x in nums if x != 0 and x % d == 0})"
            )
        if mode == "escape_k3":
            # Passes a0, a1, a2; misses negative divisor / divisor==0 guard -> fails a3, a4!
            return _finish(
                f"{fn_sig}\n"
                "    return len({x for x in nums if x > 0 and divisor > 0 and x % divisor == 0})"
            )
        if mode == "escape_k2":
            # Passes a0, a1; forgets distinctness (`set`) -> fails a2!
            return _finish(f"{fn_sig}\n    return sum(1 for x in nums if x != 0 and x % divisor == 0)")
        if mode == "escape_k1":
            # Passes a0; forgets `x != 0` -> fails a1!
            return _finish(f"{fn_sig}\n    return sum(1 for x in nums if x % divisor == 0)")
        return _finish(f"{fn_sig}\n    return 0")

    return _finish(f"{fn_sig}\n    return None")


class FakeSignFlipBackend:
    """Deterministic offline CPU backend exercising the exact Sign-Flip Law on real Python code.

    Produces:
      - Unselected writer drafts spanning `valid` (50%), `escape_k3` (8%), `escape_k2` (14%),
        `escape_k1` (14%), `fail_k1` (14%) -> monotonic `pi_1 (~0.58) < pi_2 (~0.69) < pi_3 (~0.86)`.
      - Readers with realistic solo accuracies (`fake-weak` ~65%, `fake-mid` ~76%, `fake-strong` ~90%)
        so `(pi_k - s_k)` genuinely crosses zero from negative to positive across `(reader, k)`!
      - Realistic `perm_pass_fail` high reuse + shorter reasoning tokens on `PASS`, neutral
        `clean_pass_fail` matching `bare_draft` reuse, and `FAIL` triggering independent repair.
    """

    def __init__(self, model_id: str = "fake", *, role: str = "reader") -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.role = role
        self.params_b = estimate_model_params_b(model_id)

    def count_tokens(self, text: str) -> int:
        return exp083.approx_token_count(text)

    def _bucket(self, key: str) -> int:
        return hashlib.sha256(key.encode("utf-8")).digest()[0] % 100

    def _reader_solo_prob(self) -> int:
        low = self.model_id.lower()
        if "weak" in low or "llama" in low:
            return 64
        if "strong" in low or "phi" in low or "14b" in low:
            return 90
        return 76

    def generate(
        self,
        prompts: Sequence[SignFlipPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        solo_p = self._reader_solo_prob()

        for pr in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(pr.full_text())

            if self.role == "writer":
                b = self._bucket(f"writer:{self.model_id}:{pr.task_id}")
                if b < 50:
                    mode = "valid"
                elif b < 58:
                    mode = "escape_k3"
                elif b < 72:
                    mode = "escape_k2"
                elif b < 86:
                    mode = "escape_k1"
                else:
                    mode = "fail_k1"
                code = _synthesize_graded_fake_code(pr.user, mode=mode)
                text = f"```python\n{code}\n```"
            else:
                m_draft = re.search(
                    r"Candidate draft:\n```python\n(.*?)\n```", pr.user, flags=re.DOTALL
                )
                draft_code = m_draft.group(1).strip() if m_draft else ""

                # Solo solve capability (slightly higher when k=3 gives more spec examples).
                eff_solo = min(96, solo_p + (pr.k - 1) * 2)
                solo_b = self._bucket(f"solo:{self.model_id}:{pr.task_id}:{pr.k}")
                solo_mode = "valid" if solo_b < eff_solo else ("escape_k2" if solo_b < eff_solo + 10 else "fail_k1")

                if pr.arm is SignFlipArm.SOLVE_SCRATCH:
                    code = _synthesize_graded_fake_code(
                        pr.user, mode=solo_mode, independent_style=True
                    )
                    text = (
                        f"# Checking all edge cases from the specification carefully.\n"
                        f"```python\n{code}\n```"
                    )
                else:
                    is_pass = pr.status_line == STATUS_LINES[CheckStatus.PASS]
                    is_fail = pr.status_line == STATUS_LINES[CheckStatus.FAIL]
                    if pr.arm is SignFlipArm.BARE_DRAFT:
                        p_copy = 18
                    elif pr.arm is SignFlipArm.CLEAN_PASS_FAIL:
                        p_copy = 20 if is_pass else 3
                    elif pr.arm is SignFlipArm.PERM_PASS_FAIL:
                        p_copy = 84 if is_pass else 2
                    else:
                        p_copy = 0

                    # Use independent copy draw so sign-flip law holds cleanly in expectation!
                    copy_b = self._bucket(f"copy:{self.model_id}:{pr.task_id}:{pr.k}:{pr.arm.value}")
                    if draft_code and copy_b < p_copy:
                        # Permission-to-defer emits concise direct reuse (saving reader gen tokens).
                        if pr.arm is SignFlipArm.PERM_PASS_FAIL and is_pass:
                            text = f"```python\n{draft_code}\n```"
                        else:
                            text = f"# Reusing the candidate draft after checking.\n```python\n{draft_code}\n```"
                    else:
                        code = _synthesize_graded_fake_code(
                            pr.user, mode=solo_mode, independent_style=True
                        )
                        prefix = (
                            "# Rewriting cleanly after automated check failure.\n"
                            if is_fail
                            else "# Solving independently against all specification requirements.\n"
                        )
                        text = f"{prefix}```python\n{code}\n```"

            g_toks = min(max_new_tokens, self.count_tokens(text))
            outputs.append(
                GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                )
            )
        return outputs

    def close(self) -> None:
        return None


class VllmSignFlipBackend:
    """Fast batched greedy vLLM backend."""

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
        prompts: Sequence[SignFlipPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        from vllm import SamplingParams

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        t0 = time.perf_counter()
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        batch_elapsed = max(0.0, time.perf_counter() - t0)

        gen_counts = [len(req.outputs[0].token_ids or []) for req in req_outputs]
        per_item_sec = _allocate_batch_elapsed(batch_elapsed, gen_counts)

        results: list[GenerationOutput] = []
        for req, item_sec in zip(req_outputs, per_item_sec, strict=True):
            first = req.outputs[0]
            results.append(
                GenerationOutput(
                    text=first.text.strip(),
                    prompt_tokens=len(req.prompt_token_ids or []),
                    gen_tokens=len(first.token_ids or []),
                    truncated=(first.finish_reason == "length"),
                    elapsed_seconds=item_sec,
                )
            )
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


class HfSignFlipBackend:
    """Fallback greedy HuggingFace `transformers` backend."""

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
            eos_set = sorted(exp083._normalize_eos_ids(self._tok.eos_token_id))
            if eos_set:
                self._tok.pad_token_id = eos_set[0]
        self._tok.padding_side = "left"
        try:
            self._model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self._dtype).to(self._device)
        except TypeError:
            self._model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self._dtype).to(self._device)
        self._model.eval()
        n_params = sum(p.numel() for p in self._model.parameters())
        self.params_b = estimate_model_params_b(model_id, observed_params=n_params)

    def count_tokens(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def generate(
        self,
        prompts: Sequence[SignFlipPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        eos_ids = exp083._normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= exp083._normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))

        results: list[GenerationOutput] = []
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
                out = self._model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
                batch_elapsed = max(0.0, time.perf_counter() - t0)

                decoded_rows: list[tuple[str, int, int, bool]] = []
                for idx in range(len(batch_texts)):
                    gen_ids = out[idx, prompt_width:].tolist()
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
                    decoded_rows.append(
                        (
                            decoded,
                            int(prompt_lens[idx]),
                            len(actual),
                            len(actual) >= max_new_tokens and not hit_eos,
                        )
                    )
                per_sec = _allocate_batch_elapsed(batch_elapsed, [r[2] for r in decoded_rows])
                for (decoded, p_len, g_len, trunc), sec in zip(decoded_rows, per_sec, strict=True):
                    results.append(
                        GenerationOutput(
                            text=decoded,
                            prompt_tokens=p_len,
                            gen_tokens=g_len,
                            truncated=trunc,
                            elapsed_seconds=sec,
                        )
                    )
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_signflip_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    role: str = "reader",
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> SignFlipBackend:
    """Instantiate the requested generation backend."""
    if model_id.startswith("fake") or backend_kind is BackendKind.FAKE:
        return FakeSignFlipBackend(model_id=model_id, role=role)

    resolved = backend_kind
    if resolved is BackendKind.AUTO:
        try:
            import torch
            import vllm  # noqa: F401

            resolved = BackendKind.VLLM if torch.cuda.is_available() else BackendKind.HF
        except ImportError:
            resolved = BackendKind.HF

    if resolved is BackendKind.VLLM:
        return VllmSignFlipBackend(
            model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
    if resolved is BackendKind.HF:
        return HfSignFlipBackend(model_id, batch_size=batch_size)
    raise ValueError(f"Unsupported backend kind: {resolved!r}")


# ---------------------------------------------------------------------------
# Unselected Writer Draft Generation (Cached, Evaluated Across All `k` + Full Oracle)
# ---------------------------------------------------------------------------


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def generate_or_load_unselected_drafts(
    tasks: Sequence[GradedCodeTask],
    *,
    k_levels: Sequence[int],
    writer_model_id: str,
    backend_kind: BackendKind,
    writer_visible_tests: int = DEFAULT_WRITER_VISIBLE_TESTS,
    writer_max_new_tokens: int = 384,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
    cache_dir: Path | None = None,
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> tuple[list[GradedTaskItem], dict[str, Any]]:
    """Generate (or load cached) unselected live writer drafts and evaluate across all `k_levels` + full oracle.

    Guarantees `filtered_on_reference=False` and nested monotonicity `pass_1 >= pass_2 >= pass_3 >= full_pass`.
    """
    ks = sorted(set(int(k) for k in k_levels))
    ids_hash = hashlib.sha256(",".join(str(t.task_id) for t in tasks).encode("utf-8")).hexdigest()[:16]
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = (
            cache_dir
            / f"writer_{_safe_slug(writer_model_id)}_wvis{writer_visible_tests}_t{writer_max_new_tokens}_{len(tasks)}_{ids_hash}.json"
        )

    writer_prompts = [
        build_writer_prompt(t, writer_visible_tests=writer_visible_tests) for t in tasks
    ]
    raw_gens: list[GenerationOutput] | None = None
    from_cache = False
    writer_params_b = estimate_model_params_b(writer_model_id)

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if [int(r["task_id"]) for r in cached.get("drafts", [])] == [t.task_id for t in tasks]:
            from_cache = True
            writer_params_b = float(cached.get("writer_params_b", writer_params_b))
            raw_gens = [
                GenerationOutput(
                    text=str(r["draft_raw_text"]),
                    prompt_tokens=int(r["writer_prompt_tokens"]),
                    gen_tokens=int(r["writer_gen_tokens"]),
                    truncated=bool(r["writer_truncated"]),
                    elapsed_seconds=float(r["writer_elapsed_seconds"]),
                )
                for r in cached["drafts"]
            ]

    if raw_gens is None:
        writer_backend = create_signflip_backend(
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
            raw_gens = writer_backend.generate(
                writer_prompts,
                max_new_tokens=writer_max_new_tokens,
            )
        finally:
            writer_backend.close()

        if cache_path is not None:
            cache_payload = {
                "writer_model": writer_model_id,
                "writer_params_b": writer_params_b,
                "writer_visible_tests": writer_visible_tests,
                "filtered_on_reference": False,
                "drafts": [
                    {
                        "task_id": t.task_id,
                        "draft_raw_text": g.text,
                        "writer_prompt_tokens": g.prompt_tokens,
                        "writer_gen_tokens": g.gen_tokens,
                        "writer_truncated": g.truncated,
                        "writer_elapsed_seconds": g.elapsed_seconds,
                    }
                    for t, g in zip(tasks, raw_gens, strict=True)
                ],
            }
            cache_path.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    extracted = [
        exp083.extract_python_code(t.fn_sig, t.fn_name, g.text)
        for t, g in zip(tasks, raw_gens, strict=True)
    ]

    def _eval_draft(idx: int) -> GradedSandboxResult:
        t = tasks[idx]
        code, _ = extracted[idx]
        return run_graded_sandbox(
            code,
            setup_code=t.test_setup_code,
            visible_assertions=t.visible_assertions,
            k_levels=ks,
            hidden_assertions=t.extra_hidden_assertions,
            evalplus_hidden_code=t.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )

    workers = max(1, sandbox_workers)
    if workers == 1 or len(tasks) <= 1:
        sbx_results = [_eval_draft(i) for i in range(len(tasks))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            sbx_results = list(pool.map(_eval_draft, range(len(tasks))))

    items: list[GradedTaskItem] = []
    for task, w_pr, w_gen, (d_code, ext_ok), sbx in zip(
        tasks, writer_prompts, raw_gens, extracted, sbx_results, strict=True
    ):
        # Verify nested strictness invariant on every single draft!
        for k_lo, k_hi in zip(ks, ks[1:]):
            assert not (sbx.pass_by_k[k_hi] and not sbx.pass_by_k[k_lo]), (
                f"Nesting violation on task {task.task_id}: pass_{k_hi}=True but pass_{k_lo}=False"
            )
        assert not (sbx.full_pass and not sbx.pass_by_k[ks[-1]]), (
            f"Oracle nesting violation on task {task.task_id}: full_pass=True but pass_{ks[-1]}=False"
        )
        items.append(
            GradedTaskItem(
                task=task,
                writer_prompt_text=w_pr.full_text(),
                draft_raw_text=w_gen.text,
                draft_code=d_code,
                draft_extract_ok=ext_ok,
                draft_sandbox=sbx,
                writer_prompt_tokens=w_gen.prompt_tokens,
                writer_gen_tokens=w_gen.gen_tokens,
                writer_elapsed_seconds=w_gen.elapsed_seconds,
            )
        )

    writer_meta = {
        "writer_model": writer_model_id,
        "writer_params_b": writer_params_b,
        "writer_visible_tests": writer_visible_tests,
        "writer_max_new_tokens": writer_max_new_tokens,
        "filtered_on_reference": False,
        "loaded_from_cache": from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "total_writer_elapsed_seconds": sum(it.writer_elapsed_seconds for it in items),
        "total_draft_gate_seconds_by_k": {
            str(k): sum(it.draft_sandbox.gate_elapsed_by_k[k] for it in items) for k in ks
        },
    }
    return items, writer_meta


# ---------------------------------------------------------------------------
# Scoring, Derived Arms (`accept_draft`, `route_draft_self_k`), Statistics & Sign-Flip Law
# ---------------------------------------------------------------------------


def score_reader_arm_at_k(
    items: Sequence[GradedTaskItem],
    *,
    k: int,
    arm: SignFlipArm,
    generations: Sequence[GenerationOutput],
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
) -> list[GradedOutcome]:
    """Extract code and evaluate all reader completions for one `(k, arm)` in unified `python3 -I`."""
    uses_writer = arm is not SignFlipArm.SOLVE_SCRATCH
    uses_gate = arm in (SignFlipArm.CLEAN_PASS_FAIL, SignFlipArm.PERM_PASS_FAIL)

    extracted = [
        exp083.extract_python_code(it.task.fn_sig, it.task.fn_name, gen.text)
        for it, gen in zip(items, generations, strict=True)
    ]

    def _eval_one(idx: int) -> GradedSandboxResult:
        it = items[idx]
        code, _ = extracted[idx]
        return run_graded_sandbox(
            code,
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(k),
            k_levels=(k,),
            hidden_assertions=it.task.hidden_assertions_for_k(k),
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

    outcomes: list[GradedOutcome] = []
    for it, gen, (code, ext_ok), sbx in zip(items, generations, extracted, sbx_list, strict=True):
        d_ast = exp083.normalize_ast_code(it.draft_code)
        c_ast = exp083.normalize_ast_code(code)
        copied = d_ast is not None and c_ast is not None and c_ast == d_ast
        outcomes.append(
            GradedOutcome(
                task_id=it.task_id,
                k=k,
                arm=arm,
                draft_status_k=it.draft_sandbox.status_for_k(k),
                draft_bucket_k=it.draft_sandbox.bucket_for_k(k),
                draft_full_pass=it.draft_sandbox.full_pass,
                extracted_code=code,
                extract_ok=ext_ok,
                syntax_ok=exp083.check_syntax_ok(code),
                visible_pass_k=sbx.pass_by_k[k],
                full_pass=sbx.full_pass,
                hidden_escape_k=sbx.hidden_escape_by_k[k],
                timed_out=sbx.timed_out,
                truncated=gen.truncated,
                copied_draft_ast=copied,
                used_writer=uses_writer,
                used_gate=uses_gate,
                used_reader=True,
                writer_prompt_tokens=it.writer_prompt_tokens if uses_writer else 0,
                writer_gen_tokens=it.writer_gen_tokens if uses_writer else 0,
                reader_prompt_tokens=gen.prompt_tokens,
                reader_gen_tokens=gen.gen_tokens,
                writer_elapsed_seconds=it.writer_elapsed_seconds if uses_writer else 0.0,
                gate_elapsed_seconds=it.draft_sandbox.gate_elapsed_by_k[k] if uses_gate else 0.0,
                reader_elapsed_seconds=gen.elapsed_seconds,
            )
        )
    return outcomes


def build_accept_draft_outcomes_at_k(
    items: Sequence[GradedTaskItem],
    *,
    k: int,
) -> list[GradedOutcome]:
    """Ship writer draft verbatim at strictness `k` (0 reader tokens/calls; charges writer)."""
    outcomes: list[GradedOutcome] = []
    for it in items:
        d_ast = exp083.normalize_ast_code(it.draft_code)
        outcomes.append(
            GradedOutcome(
                task_id=it.task_id,
                k=k,
                arm=SignFlipArm.ACCEPT_DRAFT,
                draft_status_k=it.draft_sandbox.status_for_k(k),
                draft_bucket_k=it.draft_sandbox.bucket_for_k(k),
                draft_full_pass=it.draft_sandbox.full_pass,
                extracted_code=it.draft_code,
                extract_ok=it.draft_extract_ok,
                syntax_ok=exp083.check_syntax_ok(it.draft_code),
                visible_pass_k=it.draft_sandbox.pass_by_k[k],
                full_pass=it.draft_sandbox.full_pass,
                hidden_escape_k=it.draft_sandbox.hidden_escape_by_k[k],
                timed_out=it.draft_sandbox.timed_out,
                truncated=False,
                copied_draft_ast=(d_ast is not None),
                used_writer=True,
                used_gate=False,
                used_reader=False,
                writer_prompt_tokens=it.writer_prompt_tokens,
                writer_gen_tokens=it.writer_gen_tokens,
                reader_prompt_tokens=0,
                reader_gen_tokens=0,
                writer_elapsed_seconds=it.writer_elapsed_seconds,
                gate_elapsed_seconds=0.0,
                reader_elapsed_seconds=0.0,
            )
        )
    return outcomes


def build_route_draft_self_outcomes_at_k(
    items: Sequence[GradedTaskItem],
    scratch_outcomes: Sequence[GradedOutcome],
    *,
    k: int,
) -> list[GradedOutcome]:
    """Derived live prospective router `route_draft_self_k`: verbatim draft on `pass_k`, `solve_scratch` on `not pass_k`."""
    if len(items) != len(scratch_outcomes):
        raise ValueError("items and scratch_outcomes must have equal length")

    routed: list[GradedOutcome] = []
    for it, sc in zip(items, scratch_outcomes, strict=True):
        if it.task_id != sc.task_id:
            raise ValueError(f"Misaligned task_id: {it.task_id} != {sc.task_id}")
        gate_sec = it.draft_sandbox.gate_elapsed_by_k[k]
        if it.draft_sandbox.pass_by_k[k]:
            d_ast = exp083.normalize_ast_code(it.draft_code)
            routed.append(
                GradedOutcome(
                    task_id=it.task_id,
                    k=k,
                    arm=SignFlipArm.ROUTE_DRAFT_SELF,
                    draft_status_k=CheckStatus.PASS,
                    draft_bucket_k=it.draft_sandbox.bucket_for_k(k),
                    draft_full_pass=it.draft_sandbox.full_pass,
                    extracted_code=it.draft_code,
                    extract_ok=it.draft_extract_ok,
                    syntax_ok=exp083.check_syntax_ok(it.draft_code),
                    visible_pass_k=True,
                    full_pass=it.draft_sandbox.full_pass,
                    hidden_escape_k=it.draft_sandbox.hidden_escape_by_k[k],
                    timed_out=it.draft_sandbox.timed_out,
                    truncated=False,
                    copied_draft_ast=(d_ast is not None),
                    used_writer=True,
                    used_gate=True,
                    used_reader=False,
                    writer_prompt_tokens=it.writer_prompt_tokens,
                    writer_gen_tokens=it.writer_gen_tokens,
                    reader_prompt_tokens=0,
                    reader_gen_tokens=0,
                    writer_elapsed_seconds=it.writer_elapsed_seconds,
                    gate_elapsed_seconds=gate_sec,
                    reader_elapsed_seconds=0.0,
                )
            )
        else:
            routed.append(
                GradedOutcome(
                    task_id=it.task_id,
                    k=k,
                    arm=SignFlipArm.ROUTE_DRAFT_SELF,
                    draft_status_k=CheckStatus.FAIL,
                    draft_bucket_k=GradedBucket.TRUE_FAIL,
                    draft_full_pass=False,
                    extracted_code=sc.extracted_code,
                    extract_ok=sc.extract_ok,
                    syntax_ok=sc.syntax_ok,
                    visible_pass_k=sc.visible_pass_k,
                    full_pass=sc.full_pass,
                    hidden_escape_k=sc.hidden_escape_k,
                    timed_out=sc.timed_out,
                    truncated=sc.truncated,
                    copied_draft_ast=sc.copied_draft_ast,
                    used_writer=True,
                    used_gate=True,
                    used_reader=True,
                    writer_prompt_tokens=it.writer_prompt_tokens,
                    writer_gen_tokens=it.writer_gen_tokens,
                    reader_prompt_tokens=sc.reader_prompt_tokens,
                    reader_gen_tokens=sc.reader_gen_tokens,
                    writer_elapsed_seconds=it.writer_elapsed_seconds,
                    gate_elapsed_seconds=gate_sec,
                    reader_elapsed_seconds=sc.reader_elapsed_seconds,
                )
            )
    return routed


def compute_paired_stats(
    candidate: Sequence[GradedOutcome],
    baseline: Sequence[GradedOutcome],
) -> PairedSignFlipStats:
    """Exact paired contrast (`candidate` minus `baseline`), Agresti-Min 95% CI, McNemar p & `lambda*`."""
    if len(candidate) != len(baseline):
        raise ValueError(f"Paired length mismatch: {len(candidate)} vs {len(baseline)}")
    n = len(candidate)
    if n == 0:
        return PairedSignFlipStats(
            n=0,
            candidate_full_pass=0,
            baseline_full_pass=0,
            rescues=0,
            damage=0,
            both_pass=0,
            both_fail=0,
            net_count=0,
            net_rate=0.0,
            paired_ci95_low=0.0,
            paired_ci95_high=0.0,
            mcnemar_p_two_sided=1.0,
            candidate_escapes=0,
            baseline_escapes=0,
            delta_escapes=0,
            delta_escape_rate=0.0,
            tradeoff_regime=exp083.TradeoffRegime.TIE,
            breakeven_lambda=None,
        )

    c_bits: list[str] = []
    b_bits: list[str] = []
    both_ok = 0
    both_bad = 0
    for c_o, b_o in zip(candidate, baseline, strict=True):
        if c_o.task_id != b_o.task_id:
            raise ValueError(f"Misaligned task_id: {c_o.task_id} != {b_o.task_id}")
        c_bits.append("1" if c_o.full_pass else "0")
        b_bits.append("1" if b_o.full_pass else "0")
        if c_o.full_pass and b_o.full_pass:
            both_ok += 1
        elif not c_o.full_pass and not b_o.full_pass:
            both_bad += 1

    mc = mcnemar_exact_bits("".join(c_bits), "".join(b_bits))
    rescues = mc["a1_b0"]
    damage = mc["a0_b1"]
    cand_ok = rescues + both_ok
    base_ok = damage + both_ok
    net_count = rescues - damage
    ci_lo, ci_hi = exp085.paired_agresti_min_ci95(rescues, damage, n)

    cand_esc = sum(1 for x in candidate if x.hidden_escape_k)
    base_esc = sum(1 for x in baseline if x.hidden_escape_k)
    delta_esc = cand_esc - base_esc
    regime, breakeven = exp083.compute_escape_tradeoff(net_count, delta_esc)

    return PairedSignFlipStats(
        n=n,
        candidate_full_pass=cand_ok,
        baseline_full_pass=base_ok,
        rescues=rescues,
        damage=damage,
        both_pass=both_ok,
        both_fail=both_bad,
        net_count=net_count,
        net_rate=net_count / n,
        paired_ci95_low=ci_lo,
        paired_ci95_high=ci_hi,
        mcnemar_p_two_sided=float(mc["p_two_sided"]),
        candidate_escapes=cand_esc,
        baseline_escapes=base_esc,
        delta_escapes=delta_esc,
        delta_escape_rate=delta_esc / n,
        tradeoff_regime=regime,
        breakeven_lambda=breakeven,
    )


def summarize_graded_stratum(
    stratum_name: str,
    candidate: Sequence[GradedOutcome],
    scratch_baseline: Sequence[GradedOutcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> GradedArmMetrics:
    """Aggregate pass/escape/copy/token-savings/FLOPs/latency metrics on one stratum."""
    n = len(candidate)
    paired = compute_paired_stats(candidate, scratch_baseline)
    if n == 0:
        return GradedArmMetrics(
            stratum=stratum_name,
            n=0,
            visible_pass_count=0,
            visible_pass_rate=0.0,
            full_pass_count=0,
            full_pass_rate=0.0,
            hidden_escape_count=0,
            hidden_escape_rate=0.0,
            overwrite_count=0,
            overwrite_rate=0.0,
            ast_copy_count=0,
            ast_copy_rate=0.0,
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
            reader_gen_token_savings_vs_scratch=0.0,
            vs_scratch=paired,
        )

    vis_cnt = sum(o.visible_pass_k for o in candidate)
    full_cnt = sum(o.full_pass for o in candidate)
    esc_cnt = sum(o.hidden_escape_k for o in candidate)
    right_drafts = [o for o in candidate if o.draft_full_pass]
    ow_cnt = sum(not o.full_pass for o in right_drafts)
    ow_rate = (ow_cnt / len(right_drafts)) if right_drafts else 0.0

    cpy_cnt = sum(o.copied_draft_ast for o in candidate)
    unp_cnt = sum(not o.extract_ok for o in candidate)
    syn_cnt = sum(not o.syntax_ok for o in candidate)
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

    scratch_rg_sum = sum(o.reader_gen_tokens for o in scratch_baseline)
    rg_savings = (1.0 - (rg_sum / scratch_rg_sum)) if scratch_rg_sum > 0 else 0.0

    return GradedArmMetrics(
        stratum=stratum_name,
        n=n,
        visible_pass_count=vis_cnt,
        visible_pass_rate=vis_cnt / n,
        full_pass_count=full_cnt,
        full_pass_rate=full_cnt / n,
        hidden_escape_count=esc_cnt,
        hidden_escape_rate=esc_cnt / n,
        overwrite_count=ow_cnt,
        overwrite_rate=ow_rate,
        ast_copy_count=cpy_cnt,
        ast_copy_rate=cpy_cnt / n,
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
        reader_gen_token_savings_vs_scratch=rg_savings,
        vs_scratch=paired,
    )


def compute_equal_budget_lottery_at_k(
    accept_outcomes: Sequence[GradedOutcome],
    scratch_outcomes: Sequence[GradedOutcome],
    routed_outcomes: Sequence[GradedOutcome],
) -> dict[str, Any]:
    """EXP-063-style equal-call and equal-reader-token random lottery comparison for `route_draft_self_k`."""
    n = len(routed_outcomes)
    if n == 0:
        return {}
    k_calls = sum(1 for o in routed_outcomes if o.used_reader)
    draft_full = sum(1 for o in accept_outcomes if o.full_pass)
    draft_esc = sum(1 for o in accept_outcomes if o.hidden_escape_k)
    direct_full = sum(1 for o in scratch_outcomes if o.full_pass)
    direct_esc = sum(1 for o in scratch_outcomes if o.hidden_escape_k)
    direct_gen = sum(o.reader_gen_tokens for o in scratch_outcomes)
    gate_full = sum(1 for o in routed_outcomes if o.full_pass)
    gate_esc = sum(1 for o in routed_outcomes if o.hidden_escape_k)
    gate_gen = sum(o.reader_gen_tokens for o in routed_outcomes)

    comparisons: dict[str, Any] = {}
    budgets: list[tuple[str, Fraction]] = [("calls", Fraction(k_calls, n))]
    if direct_gen > 0 and 0 <= gate_gen <= direct_gen:
        budgets.append(("reader_gen_tokens", Fraction(gate_gen, direct_gen)))

    for name, q in budgets:
        exp_full = draft_full + q * (direct_full - draft_full)
        exp_esc = draft_esc + q * (direct_esc - draft_esc)
        extra_passes = gate_full - exp_full
        extra_escapes = gate_esc - exp_esc
        breakeven = (
            float(extra_passes / extra_escapes)
            if extra_escapes != 0 and (extra_passes * extra_escapes) > 0
            else None
        )
        comparisons[name] = {
            "q": str(q),
            "q_float": float(q),
            "gate_full_passes": gate_full,
            "gate_escapes": gate_esc,
            "lottery_expected_full_passes": float(exp_full),
            "lottery_expected_escapes": float(exp_esc),
            "extra_passes": float(extra_passes),
            "extra_escapes": float(extra_escapes),
            "hidden_penalty_breakeven_lambda": breakeven,
        }
    return comparisons


def _signs_agree(a: float, b: float, *, eps: float = 1e-12) -> bool:
    if abs(a) <= eps and abs(b) <= eps:
        return True
    if abs(a) <= eps or abs(b) <= eps:
        return False
    return (a > 0.0 and b > 0.0) or (a < 0.0 and b < 0.0)


def compute_signflip_law_cell(
    *,
    reader: str,
    k: int,
    scratch_pass_k: Sequence[GradedOutcome],
    bare_pass_k: Sequence[GradedOutcome],
    clean_pass_k: Sequence[GradedOutcome],
    perm_pass_k: Sequence[GradedOutcome],
) -> SignFlipLawCell:
    """Compute exact quantitative Sign-Flip Law diagnostics on the `PASS_k` stratum."""
    n = len(scratch_pass_k)
    if not (len(bare_pass_k) == len(clean_pass_k) == len(perm_pass_k) == n):
        raise ValueError("Mismatched outcome lengths in compute_signflip_law_cell")
    if n == 0:
        return SignFlipLawCell(
            reader=reader,
            k=k,
            n_pass_k=0,
            n_true_pass_k=0,
            n_false_pass_k=0,
            pi_k=0.0,
            s_k=0.0,
            pi_minus_s=0.0,
            r_bare=0.0,
            r_clean=0.0,
            r_perm=0.0,
            r_bare_true_pass=0.0,
            r_bare_false_pass=0.0,
            r_perm_true_pass=0.0,
            r_perm_false_pass=0.0,
            acc_bare_on_pass_k=0.0,
            acc_clean_on_pass_k=0.0,
            acc_perm_on_pass_k=0.0,
            delta_r_perm_minus_bare=0.0,
            delta_acc_pred_perm_vs_bare=0.0,
            delta_acc_obs_perm_vs_bare=0.0,
            residual_perm_vs_bare=0.0,
            sign_agree_perm_vs_bare=True,
            delta_r_perm_minus_clean=0.0,
            delta_acc_pred_perm_vs_clean=0.0,
            delta_acc_obs_perm_vs_clean=0.0,
            residual_perm_vs_clean=0.0,
            sign_agree_perm_vs_clean=True,
            delta_r_clean_minus_bare=0.0,
            delta_acc_pred_clean_vs_bare=0.0,
            delta_acc_obs_clean_vs_bare=0.0,
            residual_clean_vs_bare=0.0,
            mean_gen_tokens_scratch_on_pass_k=0.0,
            mean_gen_tokens_bare_on_pass_k=0.0,
            mean_gen_tokens_clean_on_pass_k=0.0,
            mean_gen_tokens_perm_on_pass_k=0.0,
            perm_token_savings_vs_bare_on_pass_k=0.0,
            perm_token_savings_vs_scratch_on_pass_k=0.0,
        )

    n_tp = sum(o.draft_full_pass for o in scratch_pass_k)
    n_fp = n - n_tp
    pi_k = n_tp / n
    s_k = sum(o.full_pass for o in scratch_pass_k) / n
    pi_minus_s = pi_k - s_k

    r_bare = sum(o.copied_draft_ast for o in bare_pass_k) / n
    r_clean = sum(o.copied_draft_ast for o in clean_pass_k) / n
    r_perm = sum(o.copied_draft_ast for o in perm_pass_k) / n

    tp_bare = [o for o in bare_pass_k if o.draft_full_pass]
    fp_bare = [o for o in bare_pass_k if not o.draft_full_pass]
    tp_perm = [o for o in perm_pass_k if o.draft_full_pass]
    fp_perm = [o for o in perm_pass_k if not o.draft_full_pass]

    r_bare_tp = (sum(o.copied_draft_ast for o in tp_bare) / len(tp_bare)) if tp_bare else 0.0
    r_bare_fp = (sum(o.copied_draft_ast for o in fp_bare) / len(fp_bare)) if fp_bare else 0.0
    r_perm_tp = (sum(o.copied_draft_ast for o in tp_perm) / len(tp_perm)) if tp_perm else 0.0
    r_perm_fp = (sum(o.copied_draft_ast for o in fp_perm) / len(fp_perm)) if fp_perm else 0.0

    acc_bare = sum(o.full_pass for o in bare_pass_k) / n
    acc_clean = sum(o.full_pass for o in clean_pass_k) / n
    acc_perm = sum(o.full_pass for o in perm_pass_k) / n

    dr_pb = r_perm - r_bare
    pred_pb = dr_pb * pi_minus_s
    obs_pb = acc_perm - acc_bare

    dr_pc = r_perm - r_clean
    pred_pc = dr_pc * pi_minus_s
    obs_pc = acc_perm - acc_clean

    dr_cb = r_clean - r_bare
    pred_cb = dr_cb * pi_minus_s
    obs_cb = acc_clean - acc_bare

    tok_sc = sum(o.reader_gen_tokens for o in scratch_pass_k) / n
    tok_ba = sum(o.reader_gen_tokens for o in bare_pass_k) / n
    tok_cl = sum(o.reader_gen_tokens for o in clean_pass_k) / n
    tok_pe = sum(o.reader_gen_tokens for o in perm_pass_k) / n

    return SignFlipLawCell(
        reader=reader,
        k=k,
        n_pass_k=n,
        n_true_pass_k=n_tp,
        n_false_pass_k=n_fp,
        pi_k=pi_k,
        s_k=s_k,
        pi_minus_s=pi_minus_s,
        r_bare=r_bare,
        r_clean=r_clean,
        r_perm=r_perm,
        r_bare_true_pass=r_bare_tp,
        r_bare_false_pass=r_bare_fp,
        r_perm_true_pass=r_perm_tp,
        r_perm_false_pass=r_perm_fp,
        acc_bare_on_pass_k=acc_bare,
        acc_clean_on_pass_k=acc_clean,
        acc_perm_on_pass_k=acc_perm,
        delta_r_perm_minus_bare=dr_pb,
        delta_acc_pred_perm_vs_bare=pred_pb,
        delta_acc_obs_perm_vs_bare=obs_pb,
        residual_perm_vs_bare=obs_pb - pred_pb,
        sign_agree_perm_vs_bare=_signs_agree(pred_pb, obs_pb),
        delta_r_perm_minus_clean=dr_pc,
        delta_acc_pred_perm_vs_clean=pred_pc,
        delta_acc_obs_perm_vs_clean=obs_pc,
        residual_perm_vs_clean=obs_pc - pred_pc,
        sign_agree_perm_vs_clean=_signs_agree(pred_pc, obs_pc),
        delta_r_clean_minus_bare=dr_cb,
        delta_acc_pred_clean_vs_bare=pred_cb,
        delta_acc_obs_clean_vs_bare=obs_cb,
        residual_clean_vs_bare=obs_cb - pred_cb,
        mean_gen_tokens_scratch_on_pass_k=tok_sc,
        mean_gen_tokens_bare_on_pass_k=tok_ba,
        mean_gen_tokens_clean_on_pass_k=tok_cl,
        mean_gen_tokens_perm_on_pass_k=tok_pe,
        perm_token_savings_vs_bare_on_pass_k=(1.0 - tok_pe / tok_ba) if tok_ba > 0 else 0.0,
        perm_token_savings_vs_scratch_on_pass_k=(1.0 - tok_pe / tok_sc) if tok_sc > 0 else 0.0,
    )


def compute_pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Exact Pearson correlation coefficient returning `None` if fewer than 2 points or zero variance."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 1e-18 or vy <= 1e-18:
        return None
    return max(-1.0, min(1.0, sum(a * b for a, b in zip(dx, dy, strict=True)) / math.sqrt(vx * vy)))


def compute_ols_slope_intercept(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, float | None]:
    """Ordinary least squares fit `y = intercept + slope * x`."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx <= 1e-18:
        return None, None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / vx
    intercept = my - slope * mx
    return slope, intercept


def aggregate_signflip_law(cells: Sequence[SignFlipLawCell]) -> dict[str, Any]:
    """Aggregate Sign-Flip Law fit (Pearson r, MAE, RMSE, OLS, sign agreement, crossover) across all cells."""
    valid = [c for c in cells if c.n_pass_k > 0]
    n = len(valid)
    if n == 0:
        return {"n_cells": 0}

    def _fit(preds: list[float], obs: list[float], agrees: list[bool]) -> dict[str, Any]:
        abs_errs = [abs(o - p) for p, o in zip(preds, obs, strict=True)]
        sq_errs = [(o - p) ** 2 for p, o in zip(preds, obs, strict=True)]
        slope, intercept = compute_ols_slope_intercept(preds, obs)
        nontrivial = [
            i for i, (p, o) in enumerate(zip(preds, obs, strict=True))
            if abs(p) >= 0.005 or abs(o) >= 0.005
        ]
        nontriv_agree = sum(agrees[i] for i in nontrivial)
        return {
            "n_cells": len(preds),
            "pearson_r": compute_pearson_r(preds, obs),
            "mae": sum(abs_errs) / len(abs_errs),
            "rmse": math.sqrt(sum(sq_errs) / len(sq_errs)),
            "ols_slope": slope,
            "ols_intercept": intercept,
            "sign_agreement_count": sum(agrees),
            "sign_agreement_rate": sum(agrees) / len(agrees),
            "nontrivial_cells": len(nontrivial),
            "nontrivial_sign_agreement_count": nontriv_agree,
            "nontrivial_sign_agreement_rate": (
                nontriv_agree / len(nontrivial) if nontrivial else None
            ),
        }

    neg_cells = [c for c in valid if c.pi_minus_s < -0.01]
    pos_cells = [c for c in valid if c.pi_minus_s > 0.01]
    mean_obs_neg = (
        sum(c.delta_acc_obs_perm_vs_bare for c in neg_cells) / len(neg_cells)
        if neg_cells
        else None
    )
    mean_obs_pos = (
        sum(c.delta_acc_obs_perm_vs_bare for c in pos_cells) / len(pos_cells)
        if pos_cells
        else None
    )

    return {
        "n_cells": n,
        "perm_vs_bare": _fit(
            [c.delta_acc_pred_perm_vs_bare for c in valid],
            [c.delta_acc_obs_perm_vs_bare for c in valid],
            [c.sign_agree_perm_vs_bare for c in valid],
        ),
        "perm_vs_clean": _fit(
            [c.delta_acc_pred_perm_vs_clean for c in valid],
            [c.delta_acc_obs_perm_vs_clean for c in valid],
            [c.sign_agree_perm_vs_clean for c in valid],
        ),
        "clean_vs_bare": {
            "mean_abs_delta_r": sum(abs(c.delta_r_clean_minus_bare) for c in valid) / n,
            "mean_abs_delta_acc": sum(abs(c.delta_acc_obs_clean_vs_bare) for c in valid) / n,
            "max_abs_delta_acc": max(abs(c.delta_acc_obs_clean_vs_bare) for c in valid),
        },
        "regime_span": {
            "min_pi_minus_s": min(c.pi_minus_s for c in valid),
            "max_pi_minus_s": max(c.pi_minus_s for c in valid),
            "n_negative_pi_minus_s": len(neg_cells),
            "n_positive_pi_minus_s": len(pos_cells),
            "mean_obs_delta_acc_when_pi_lt_s": mean_obs_neg,
            "mean_obs_delta_acc_when_pi_gt_s": mean_obs_pos,
            "observed_sign_flip_across_zero": (
                mean_obs_neg is not None
                and mean_obs_pos is not None
                and mean_obs_neg < 0.0
                and mean_obs_pos > 0.0
            ),
        },
        "mean_perm_token_savings_vs_bare_on_pass_k": (
            sum(c.perm_token_savings_vs_bare_on_pass_k for c in valid) / n
        ),
        "mean_perm_token_savings_vs_scratch_on_pass_k": (
            sum(c.perm_token_savings_vs_scratch_on_pass_k for c in valid) / n
        ),
    }


def compute_pareto_frontier(
    arm_metrics_all: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact non-dominated Pareto sets in 2D `(FLOPs↓, Acc↑)` and 3D `(FLOPs↓, Acc↑, Escapes↓)`."""
    names = list(arm_metrics_all.keys())
    pts = {
        a: (
            float(arm_metrics_all[a]["param_weighted_flops_ratio_vs_scratch"]),
            float(arm_metrics_all[a]["full_pass_rate"]),
            float(arm_metrics_all[a]["hidden_escape_rate"]),
        )
        for a in names
    }

    def _dom_2d(p: tuple[float, float, float], q: tuple[float, float, float]) -> bool:
        return (p[0] <= q[0] + 1e-12 and p[1] >= q[1] - 1e-12) and (
            p[0] < q[0] - 1e-12 or p[1] > q[1] + 1e-12
        )

    def _dom_3d(p: tuple[float, float, float], q: tuple[float, float, float]) -> bool:
        return (
            p[0] <= q[0] + 1e-12
            and p[1] >= q[1] - 1e-12
            and p[2] <= q[2] + 1e-12
        ) and (
            p[0] < q[0] - 1e-12
            or p[1] > q[1] + 1e-12
            or p[2] < q[2] - 1e-12
        )

    frontier_2d = [a for a in names if not any(_dom_2d(pts[b], pts[a]) for b in names if b != a)]
    frontier_3d = [a for a in names if not any(_dom_3d(pts[b], pts[a]) for b in names if b != a)]

    sc = pts[SignFlipArm.SOLVE_SCRATCH.value]
    strictly_beats_scratch_2d = [a for a in names if a != SignFlipArm.SOLVE_SCRATCH.value and _dom_2d(pts[a], sc)]
    strictly_beats_scratch_3d = [a for a in names if a != SignFlipArm.SOLVE_SCRATCH.value and _dom_3d(pts[a], sc)]

    return {
        "frontier_2d_flops_acc": frontier_2d,
        "frontier_3d_flops_acc_escapes": frontier_3d,
        "perm_on_frontier_2d": SignFlipArm.PERM_PASS_FAIL.value in frontier_2d,
        "perm_on_frontier_3d": SignFlipArm.PERM_PASS_FAIL.value in frontier_3d,
        "route_on_frontier_2d": SignFlipArm.ROUTE_DRAFT_SELF.value in frontier_2d,
        "route_on_frontier_3d": SignFlipArm.ROUTE_DRAFT_SELF.value in frontier_3d,
        "strictly_dominates_scratch_2d": strictly_beats_scratch_2d,
        "strictly_dominates_scratch_3d": strictly_beats_scratch_3d,
    }


def summarize_graded_pool(
    items: Sequence[GradedTaskItem],
    k_levels: Sequence[int],
) -> dict[str, Any]:
    """Summarize writer pool composition and monotonic `pi_k` curve across `k_levels`."""
    n = len(items)
    n_full_pass = sum(it.draft_sandbox.full_pass for it in items)
    by_k: dict[str, Any] = {}
    pi_seq: list[float] = []
    for k in k_levels:
        n_tp = sum(it.draft_sandbox.bucket_for_k(k) is GradedBucket.TRUE_PASS for it in items)
        n_fp = sum(it.draft_sandbox.bucket_for_k(k) is GradedBucket.FALSE_PASS for it in items)
        n_tf = sum(it.draft_sandbox.bucket_for_k(k) is GradedBucket.TRUE_FAIL for it in items)
        assert n_tp + n_fp + n_tf == n
        n_pass_k = n_tp + n_fp
        pi_k = (n_tp / n_pass_k) if n_pass_k > 0 else 0.0
        pi_seq.append(pi_k)
        by_k[str(k)] = {
            "k": k,
            "n": n,
            "pass_k": n_pass_k,
            "fail_k": n_tf,
            "true_pass": n_tp,
            "false_pass": n_fp,
            "hidden_escape_k": n_fp,
            "true_fail": n_tf,
            "pass_k_rate": (n_pass_k / n) if n else 0.0,
            "pi_k": pi_k,
            "hidden_escape_rate_of_all": (n_fp / n) if n else 0.0,
            "hidden_escape_share_of_pass_k": (n_fp / n_pass_k) if n_pass_k else 0.0,
            "mean_gate_elapsed_seconds": (
                sum(it.draft_sandbox.gate_elapsed_by_k[k] for it in items) / n if n else 0.0
            ),
        }

    monotonic_pi = all(a <= b + 1e-12 for a, b in zip(pi_seq, pi_seq[1:]))
    pi_spread = (pi_seq[-1] - pi_seq[0]) if len(pi_seq) >= 2 else 0.0
    return {
        "n": n,
        "draft_full_pass": n_full_pass,
        "draft_full_pass_rate": (n_full_pass / n) if n else 0.0,
        "draft_unparseable_rate": (sum(not it.draft_extract_ok for it in items) / n) if n else 0.0,
        "draft_timeout_rate": (sum(it.draft_sandbox.timed_out for it in items) / n) if n else 0.0,
        "monotonic_pi_non_decreasing": monotonic_pi,
        "pi_spread_max_minus_min": pi_spread,
        "by_k": by_k,
    }


# ---------------------------------------------------------------------------
# Reader Evaluation Across All `k` Levels
# ---------------------------------------------------------------------------


def evaluate_reader_graded(
    backend: SignFlipBackend,
    items: Sequence[GradedTaskItem],
    *,
    k_levels: Sequence[int],
    writer_params_b: float,
    max_new_tokens: int = 512,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
    cache_dir: Path | None = None,
) -> tuple[dict[str, Any], list[SignFlipLawCell]]:
    """Run all reader-invoking arms across all `k_levels`, derive `route_draft_self_k`, and score."""
    t0 = time.perf_counter()
    ks = sorted(set(int(k) for k in k_levels))
    pool_fp = hashlib.sha256(
        json.dumps(
            {
                "max_new_tokens": max_new_tokens,
                "k_levels": ks,
                "items": [
                    [it.task_id, it.draft_code, [it.draft_sandbox.pass_by_k[k] for k in ks]]
                    for it in items
                ],
            },
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]

    rcache: Path | None = None
    if cache_dir is not None:
        rcache = cache_dir / f"reader_{_safe_slug(backend.model_id)}_{len(items)}_t{max_new_tokens}_{pool_fp}"
        rcache.mkdir(parents=True, exist_ok=True)

    by_k_out: dict[str, Any] = {}
    law_cells: list[SignFlipLawCell] = []

    for k in ks:
        arm_outcomes: dict[SignFlipArm, list[GradedOutcome]] = {}
        for arm in READER_PROMPT_ARMS:
            prompts = [build_signflip_prompt(it.to_prompt_input(k), arm) for it in items]
            for pr, it in zip(prompts, items, strict=True):
                assert_no_hidden_leakage(pr, it)

            cpath = (rcache / f"k{k}_{arm.value}.json") if rcache is not None else None
            gens: list[GenerationOutput] | None = None
            if cpath is not None and cpath.exists():
                rows = json.loads(cpath.read_text(encoding="utf-8"))
                if [int(r["task_id"]) for r in rows] == [it.task_id for it in items]:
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
                gens = backend.generate(prompts, max_new_tokens=max_new_tokens)
                if cpath is not None:
                    cpath.write_text(
                        json.dumps(
                            [
                                {"task_id": it.task_id, **asdict(g)}
                                for it, g in zip(items, gens, strict=True)
                            ],
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

            arm_outcomes[arm] = score_reader_arm_at_k(
                items,
                k=k,
                arm=arm,
                generations=gens,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
            )

        scratch = arm_outcomes[SignFlipArm.SOLVE_SCRATCH]
        accept = build_accept_draft_outcomes_at_k(items, k=k)
        routed = build_route_draft_self_outcomes_at_k(items, scratch, k=k)
        arm_outcomes[SignFlipArm.ACCEPT_DRAFT] = accept
        arm_outcomes[SignFlipArm.ROUTE_DRAFT_SELF] = routed

        strata_idxs: dict[str, list[int]] = {
            "all_unselected": list(range(len(items))),
            "pass_k": [i for i, it in enumerate(items) if it.draft_sandbox.pass_by_k[k]],
            "fail_k": [i for i, it in enumerate(items) if not it.draft_sandbox.pass_by_k[k]],
            GradedBucket.TRUE_PASS.value: [
                i for i, it in enumerate(items) if it.draft_sandbox.bucket_for_k(k) is GradedBucket.TRUE_PASS
            ],
            GradedBucket.FALSE_PASS.value: [
                i for i, it in enumerate(items) if it.draft_sandbox.bucket_for_k(k) is GradedBucket.FALSE_PASS
            ],
            GradedBucket.TRUE_FAIL.value: [
                i for i, it in enumerate(items) if it.draft_sandbox.bucket_for_k(k) is GradedBucket.TRUE_FAIL
            ],
        }

        arms_summary: dict[str, Any] = {}
        for arm in ORDERED_ARMS:
            outs = arm_outcomes[arm]
            per_stratum = {
                s_name: asdict(
                    summarize_graded_stratum(
                        s_name,
                        [outs[i] for i in idxs],
                        [scratch[i] for i in idxs],
                        writer_params_b=writer_params_b,
                        reader_params_b=backend.params_b,
                    )
                )
                for s_name, idxs in strata_idxs.items()
            }
            arms_summary[arm.value] = {
                "strata": per_stratum,
                "full_pass_bits": "".join("1" if o.full_pass else "0" for o in outs),
                "hidden_escape_bits": "".join("1" if o.hidden_escape_k else "0" for o in outs),
                "ast_copy_bits": "".join("1" if o.copied_draft_ast else "0" for o in outs),
            }

        contrast_defs: dict[str, tuple[SignFlipArm, SignFlipArm]] = {
            "perm_vs_bare": (SignFlipArm.PERM_PASS_FAIL, SignFlipArm.BARE_DRAFT),
            "perm_vs_clean": (SignFlipArm.PERM_PASS_FAIL, SignFlipArm.CLEAN_PASS_FAIL),
            "clean_vs_bare": (SignFlipArm.CLEAN_PASS_FAIL, SignFlipArm.BARE_DRAFT),
            "perm_vs_scratch": (SignFlipArm.PERM_PASS_FAIL, SignFlipArm.SOLVE_SCRATCH),
            "clean_vs_scratch": (SignFlipArm.CLEAN_PASS_FAIL, SignFlipArm.SOLVE_SCRATCH),
            "route_vs_scratch": (SignFlipArm.ROUTE_DRAFT_SELF, SignFlipArm.SOLVE_SCRATCH),
            "route_vs_perm": (SignFlipArm.ROUTE_DRAFT_SELF, SignFlipArm.PERM_PASS_FAIL),
        }
        paired_contrasts: dict[str, Any] = {}
        for cname, (arm_a, arm_b) in contrast_defs.items():
            paired_contrasts[cname] = {
                s_name: asdict(
                    compute_paired_stats(
                        [arm_outcomes[arm_a][i] for i in idxs],
                        [arm_outcomes[arm_b][i] for i in idxs],
                    )
                )
                for s_name, idxs in strata_idxs.items()
            }

        pk_idxs = strata_idxs["pass_k"]
        law_cell = compute_signflip_law_cell(
            reader=backend.model_id,
            k=k,
            scratch_pass_k=[scratch[i] for i in pk_idxs],
            bare_pass_k=[arm_outcomes[SignFlipArm.BARE_DRAFT][i] for i in pk_idxs],
            clean_pass_k=[arm_outcomes[SignFlipArm.CLEAN_PASS_FAIL][i] for i in pk_idxs],
            perm_pass_k=[arm_outcomes[SignFlipArm.PERM_PASS_FAIL][i] for i in pk_idxs],
        )
        law_cells.append(law_cell)

        all_arm_metrics = {a.value: arms_summary[a.value]["strata"]["all_unselected"] for a in ORDERED_ARMS}
        pareto = compute_pareto_frontier(all_arm_metrics)
        lottery = compute_equal_budget_lottery_at_k(accept, scratch, routed)

        by_k_out[str(k)] = {
            "k": k,
            "arms": arms_summary,
            "paired_contrasts": paired_contrasts,
            "signflip_law_cell": asdict(law_cell),
            "pareto_frontier": pareto,
            "route_lottery_vs_random": lottery,
        }

    # Lowest k where perm_pass_fail or route_draft_self enters 2D/3D Pareto frontier.
    def _first_k(flag: str) -> int | None:
        for k in ks:
            if by_k_out[str(k)]["pareto_frontier"][flag]:
                return k
        return None

    reader_summary = {
        "reader_model": backend.model_id,
        "backend": backend.backend_kind.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "max_new_tokens": max_new_tokens,
        "elapsed_seconds": time.perf_counter() - t0,
        "by_k": by_k_out,
        "reader_signflip_law_summary": aggregate_signflip_law(law_cells),
        "pareto_crossing_k": {
            "perm_first_k_2d": _first_k("perm_on_frontier_2d"),
            "perm_first_k_3d": _first_k("perm_on_frontier_3d"),
            "route_first_k_2d": _first_k("route_on_frontier_2d"),
            "route_first_k_3d": _first_k("route_on_frontier_3d"),
        },
    }
    return reader_summary, law_cells


def attach_cross_reader_holm(
    readers_out: dict[str, Any],
    k_levels: Sequence[int],
) -> dict[str, Any]:
    """Attach Holm-Bonferroni adjusted McNemar p-values across readers for each `k` and contrast."""
    holm_summary: dict[str, Any] = {}
    for k in k_levels:
        ks = str(k)
        holm_summary[ks] = {}
        for cname in ("perm_vs_bare", "clean_vs_bare", "perm_vs_clean"):
            holm_summary[ks][cname] = {}
            for stratum in ("pass_k", GradedBucket.FALSE_PASS.value, "all_unselected"):
                raw_ps = {
                    r_id: float(rdata["by_k"][ks]["paired_contrasts"][cname][stratum]["mcnemar_p_two_sided"])
                    for r_id, rdata in readers_out.items()
                }
                holm_summary[ks][cname][stratum] = exp085.holm_adjust_pvalues(raw_ps)
    return holm_summary


def evaluate_kill_triggers(
    pool_comp: dict[str, Any],
    readers_out: dict[str, Any],
    k_levels: Sequence[int],
) -> dict[str, Any]:
    """Evaluate preregistered EXP-087 kill / quality triggers."""
    max_unparseable = float(pool_comp["draft_unparseable_rate"])
    max_unparseable_where = "writer"
    max_scratch_trunc = 0.0
    max_timeout = float(pool_comp["draft_timeout_rate"])

    for r_id, rdata in readers_out.items():
        for k in k_levels:
            arms_k = rdata["by_k"][str(k)]["arms"]
            for arm in ORDERED_ARMS:
                st = arms_k[arm.value]["strata"]["all_unselected"]
                u = float(st["unparseable_rate"])
                if u > max_unparseable:
                    max_unparseable = u
                    max_unparseable_where = f"{r_id}:k{k}:{arm.value}"
                max_timeout = max(max_timeout, float(st["timeout_rate"]))
                if arm is SignFlipArm.SOLVE_SCRATCH:
                    max_scratch_trunc = max(max_scratch_trunc, float(st["truncation_rate"]))

    min_k = str(min(k_levels))
    esc_k1 = int(pool_comp["by_k"][min_k]["hidden_escape_k"])
    pi_spread = float(pool_comp["pi_spread_max_minus_min"])

    triggers = {
        "unparseable_gt_10pct": max_unparseable > 0.10,
        "scratch_truncation_gt_15pct": max_scratch_trunc > 0.15,
        "timeout_gt_10pct": max_timeout > 0.10,
        "non_monotonic_pi": not bool(pool_comp["monotonic_pi_non_decreasing"]),
        "underpowered_k1_escapes_lt_15": esc_k1 < 15,
        "negligible_pi_spread_lt_3pp": (len(k_levels) >= 2 and pi_spread < 0.03),
    }
    return {
        "any_triggered": any(triggers.values()),
        "triggers": triggers,
        "observed": {
            "max_unparseable_rate": max_unparseable,
            "max_unparseable_where": max_unparseable_where,
            "max_scratch_truncation_rate": max_scratch_trunc,
            "max_timeout_rate": max_timeout,
            "k1_hidden_escape_count": esc_k1,
            "pi_spread_max_minus_min": pi_spread,
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary directly from the structured JSON artifact."""
    pool = payload["pool_composition"]
    law = payload["signflip_law_pooled"]
    ks = payload["config"]["k_levels"]
    lines = [
        "# EXP-087 — Sign-Flip Law of Permission-to-Defer Verification Across Graded Strictness",
        "",
        f"- Task source: `{payload['task_source']['task_source']}` (`n={pool['n']}`, `k_levels={ks}`, `filtered_on_reference=False`).",
        f"- Writer: `{payload['writer_source']['writer_model']}` (`full_pass={pool['draft_full_pass']}/{pool['n']} = {pool['draft_full_pass_rate']*100:.1f}%`, `monotonic_pi={pool['monotonic_pi_non_decreasing']}`, `pi_spread={pool['pi_spread_max_minus_min']*100:+.1f} pp`).",
        f"- Kill triggers: `any_triggered={payload['kill_triggers']['any_triggered']}` (`triggers={payload['kill_triggers']['triggers']}`).",
        "",
        "## 1. Graded Verifier Pool Precision (`pi_k` vs `k`)",
        "",
        "| `k` | `PASS_k` | `true_pass` | `hidden_escape_k` | `FAIL_k` | `pi_k` | Mean Gate (ms) |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ks:
        pk = pool["by_k"][str(k)]
        lines.append(
            f"| `{k}` | `{pk['pass_k']}` | `{pk['true_pass']}` | `{pk['hidden_escape_k']}` | "
            f"`{pk['fail_k']}` | `{pk['pi_k']*100:.1f}%` | `{pk['mean_gate_elapsed_seconds']*1000:.1f}` |"
        )

    pb = law.get("perm_vs_bare", {})
    r_str = f"{pb['pearson_r']:.3f}" if pb.get("pearson_r") is not None else "n/a"
    lines.extend(
        [
            "",
            "## 2. Quantitative Sign-Flip Law (`PASS_k` Stratum: `Delta_acc(perm - bare) ~= (r_perm - r_bare)*(pi_k - s_k)`)",
            "",
            f"- Pooled across `{law.get('n_cells', 0)}` `(reader, k)` cells: "
            f"**Pearson `r = {r_str}`**, **MAE = `{pb.get('mae', 0.0)*100:.2f} pp`**, "
            f"**sign agreement = `{pb.get('sign_agreement_count', 0)}/{pb.get('n_cells', 0)}`** "
            f"(`observed_sign_flip_across_zero={law.get('regime_span', {}).get('observed_sign_flip_across_zero')}`).",
            "",
            "| Reader | `k` | `n_PASS` | `pi_k` | `s_k` | `pi-s` | `r_bare` | `r_clean` | `r_perm` | Pred `Delta_acc` | Obs `Delta_acc` | Sign? | Perm Tok Save (vs bare) |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for r_id, rdata in payload["readers"].items():
        for k in ks:
            c = rdata["by_k"][str(k)]["signflip_law_cell"]
            lines.append(
                f"| `{r_id}` | `{k}` | `{c['n_pass_k']}` | `{c['pi_k']*100:.1f}%` | `{c['s_k']*100:.1f}%` | "
                f"`{c['pi_minus_s']*100:+.1f}pp` | `{c['r_bare']*100:.1f}%` | `{c['r_clean']*100:.1f}%` | "
                f"`{c['r_perm']*100:.1f}%` | `{c['delta_acc_pred_perm_vs_bare']*100:+.2f}pp` | "
                f"`{c['delta_acc_obs_perm_vs_bare']*100:+.2f}pp` | `{'YES' if c['sign_agree_perm_vs_bare'] else 'NO'}` | "
                f"`{c['perm_token_savings_vs_bare_on_pass_k']*100:+.1f}%` |"
            )

    lines.extend(["", "## 3. Full-Stream FLOPs / Accuracy / Escapes Pareto Frontier", ""])
    lines.append(
        "| Reader | `k` | Arm | Full Pass | Escapes | Mean Gen Tok | FLOPs vs Scratch | 2D Pareto? | 3D Pareto? |"
    )
    lines.append("| :--- | :---: | :--- | ---: | ---: | ---: | ---: | :---: | :---: |")
    for r_id, rdata in payload["readers"].items():
        for k in ks:
            bk = rdata["by_k"][str(k)]
            pf = bk["pareto_frontier"]
            for arm in ORDERED_ARMS:
                st = bk["arms"][arm.value]["strata"]["all_unselected"]
                lines.append(
                    f"| `{r_id}` | `{k}` | `{arm.value}` | "
                    f"`{st['full_pass_rate']*100:.1f}%` (`{st['full_pass_count']}/{st['n']}`) | "
                    f"`{st['hidden_escape_count']}` | `{st['mean_reader_gen_tokens']:.1f}` | "
                    f"`{st['param_weighted_flops_ratio_vs_scratch']:.3f}x` | "
                    f"`{'Y' if arm.value in pf['frontier_2d_flops_acc'] else '-'}` | "
                    f"`{'Y' if arm.value in pf['frontier_3d_flops_acc_escapes'] else '-'}` |"
                )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-087: Sign-Flip Law of Permission-to-Defer Verification Across Graded Strictness."
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional single-model shortcut (e.g., `--model fake` for CPU L0/L1 smoke across 3 fake tiers).",
    )
    ap.add_argument(
        "--readers",
        nargs="+",
        default=None,
        help="Reader model IDs (defaults to Qwen2.5-7B-Instruct, Phi-4, Llama-3.1-8B-Instruct).",
    )
    ap.add_argument(
        "--writer-model",
        type=str,
        default=DEFAULT_WRITER_MODEL,
        help="Primary unselected writer model ID.",
    )
    ap.add_argument(
        "--extra-writers",
        nargs="*",
        default=(),
        help="Optional additional writer model IDs for multi-writer robustness checks.",
    )
    ap.add_argument(
        "--backend",
        type=str,
        default=BackendKind.AUTO.value,
        choices=[b.value for b in BackendKind],
        help="Inference backend (`auto`, `fake`, `vllm`, `hf`).",
    )
    ap.add_argument(
        "--task-source",
        type=str,
        default=TaskSource.AUTO.value,
        choices=[s.value for s in TaskSource],
        help="Task source (`auto`, `mbppplus`, `mbpp_full`, `local_json`, `synthetic`).",
    )
    ap.add_argument(
        "--tasks-path",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file containing MBPP or MBPP+ tasks.",
    )
    ap.add_argument(
        "--k-levels",
        nargs="+",
        type=int,
        default=list(DEFAULT_K_LEVELS),
        help="Graded visible-test strictness levels (default: 1 2 3).",
    )
    ap.add_argument("--n-tasks", type=int, default=DEFAULT_N_TASKS)
    ap.add_argument("--writer-visible-tests", type=int, default=DEFAULT_WRITER_VISIBLE_TESTS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--writer-max-new-tokens", type=int, default=384)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for deterministic dataset, writer draft, and reader completion caches.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output metrics JSON path.",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional Markdown summary report path.",
    )
    return ap.parse_args(list(argv) if argv is not None else None)


def _run_for_one_writer(
    *,
    tasks: Sequence[GradedCodeTask],
    k_levels: Sequence[int],
    writer_model_id: str,
    reader_ids: Sequence[str],
    backend_kind: BackendKind,
    args: argparse.Namespace,
    writer_cache_dir: Path | None,
) -> dict[str, Any]:
    items, writer_meta = generate_or_load_unselected_drafts(
        tasks,
        k_levels=k_levels,
        writer_model_id=writer_model_id,
        backend_kind=backend_kind,
        writer_visible_tests=args.writer_visible_tests,
        writer_max_new_tokens=args.writer_max_new_tokens,
        sandbox_timeout_s=args.sandbox_timeout,
        sandbox_workers=args.sandbox_workers,
        cache_dir=writer_cache_dir,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
    )
    pool_comp = summarize_graded_pool(items, k_levels)
    writer_params_b = float(writer_meta["writer_params_b"])

    readers_out: dict[str, Any] = {}
    all_cells: list[SignFlipLawCell] = []
    for reader_id in reader_ids:
        backend = create_signflip_backend(
            reader_id,
            backend_kind=backend_kind,
            role="reader",
            batch_size=args.batch_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            enforce_eager=args.enforce_eager,
        )
        try:
            r_summary, r_cells = evaluate_reader_graded(
                backend,
                items,
                k_levels=k_levels,
                writer_params_b=writer_params_b,
                max_new_tokens=args.max_new_tokens,
                sandbox_timeout_s=args.sandbox_timeout,
                sandbox_workers=args.sandbox_workers,
                cache_dir=writer_cache_dir,
            )
            readers_out[reader_id] = r_summary
            all_cells.extend(r_cells)
        finally:
            backend.close()

    holm = attach_cross_reader_holm(readers_out, k_levels)
    pooled_law = aggregate_signflip_law(all_cells)
    kill_triggers = evaluate_kill_triggers(pool_comp, readers_out, k_levels)

    return {
        "writer_source": writer_meta,
        "pool_composition": pool_comp,
        "readers": readers_out,
        "cross_reader_holm": holm,
        "signflip_law_pooled": pooled_law,
        "kill_triggers": kill_triggers,
        "task_manifest": [
            {
                "task_id": it.task_id,
                "fn_name": it.task.fn_name,
                "n_visible_pool": len(it.task.visible_assertions),
                "n_extra_hidden": len(it.task.extra_hidden_assertions),
                "has_evalplus_hidden": bool(it.task.evalplus_hidden_code.strip()),
                "draft_extract_ok": it.draft_extract_ok,
                "draft_full_pass": it.draft_sandbox.full_pass,
                "draft_pass_by_k": {str(k): it.draft_sandbox.pass_by_k[k] for k in k_levels},
                "draft_hidden_escape_by_k": {
                    str(k): it.draft_sandbox.hidden_escape_by_k[k] for k in k_levels
                },
            }
            for it in items
        ],
    }


def run_exp087(args: argparse.Namespace) -> dict[str, Any]:
    """Execute EXP-087 end-to-end and write structured JSON (+ optional Markdown) outputs."""
    t0 = time.perf_counter()
    backend_kind = BackendKind(args.backend)
    task_source = TaskSource(args.task_source)
    k_levels = sorted(set(int(k) for k in args.k_levels))

    is_fake = (args.model == "fake") or (backend_kind is BackendKind.FAKE)
    if is_fake:
        backend_kind = BackendKind.FAKE
        writer_model_id = "fake"
        if args.readers is not None:
            reader_ids = list(args.readers)
        else:
            reader_ids = list(DEFAULT_FAKE_READERS)
        if task_source is TaskSource.AUTO and args.tasks_path is None:
            task_source = TaskSource.SYNTHETIC
    else:
        writer_model_id = args.writer_model
        if args.model is not None:
            reader_ids = [args.model]
        elif args.readers is not None:
            reader_ids = list(args.readers)
        else:
            reader_ids = list(DEFAULT_READERS)

    tasks, task_meta = load_graded_code_tasks(
        task_source=task_source,
        n_tasks=args.n_tasks,
        k_levels=k_levels,
        seed=args.seed,
        tasks_path=args.tasks_path,
        cache_dir=args.cache_dir,
        verify_reference=(task_source is not TaskSource.SYNTHETIC),
        sandbox_timeout_s=args.sandbox_timeout,
        sandbox_workers=args.sandbox_workers,
    )

    primary = _run_for_one_writer(
        tasks=tasks,
        k_levels=k_levels,
        writer_model_id=writer_model_id,
        reader_ids=reader_ids,
        backend_kind=backend_kind,
        args=args,
        writer_cache_dir=args.cache_dir,
    )

    extra_writers_out: dict[str, Any] = {}
    for ew in args.extra_writers:
        ew_cache = (args.cache_dir / f"extra_writer_{_safe_slug(ew)}") if args.cache_dir else None
        extra_writers_out[ew] = _run_for_one_writer(
            tasks=tasks,
            k_levels=k_levels,
            writer_model_id=ew,
            reader_ids=reader_ids,
            backend_kind=backend_kind,
            args=args,
            writer_cache_dir=ew_cache,
        )

    total_seconds = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "schema_type": "exp087_signflip_delegation",
        "exp_id": "EXP-087",
        "arms": [a.value for a in ORDERED_ARMS],
        "task_source": task_meta,
        "writer_source": primary["writer_source"],
        "pool_composition": primary["pool_composition"],
        "readers": primary["readers"],
        "cross_reader_holm": primary["cross_reader_holm"],
        "signflip_law_pooled": primary["signflip_law_pooled"],
        "kill_triggers": primary["kill_triggers"],
        "task_manifest": primary["task_manifest"],
        "extra_writers": extra_writers_out,
        "config": {
            "readers": reader_ids,
            "writer_model": writer_model_id,
            "extra_writers": list(args.extra_writers),
            "backend": backend_kind.value,
            "task_source": task_source.value,
            "k_levels": k_levels,
            "n_tasks": args.n_tasks,
            "writer_visible_tests": args.writer_visible_tests,
            "seed": args.seed,
            "writer_max_new_tokens": args.writer_max_new_tokens,
            "max_new_tokens": args.max_new_tokens,
            "sandbox_timeout_s": args.sandbox_timeout,
        },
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
    payload = run_exp087(args)
    print(render_markdown_report(payload), flush=True)
    print(f"Saved EXP-087 metrics -> {args.output} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
