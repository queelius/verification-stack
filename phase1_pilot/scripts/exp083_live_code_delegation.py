#!/usr/bin/env python3
"""EXP-083: Live Prospective Code Delegation & Visible-Test PASS-Stamp vs. Generic Warning.

Prospective live counterpart to retrospective EXP-062/EXP-063 and code-domain replication
of EXP-082's `draft_warning > draft_checker` reversal (DE-029).

Design:
  - Population: Unselected live stream of N=160 held-out MBPP coding tasks (immutable
    `task_id`, 1 visible test `assert_0`, >= 2 hidden tests `assert_1..k`), with clean
    multi-source loading (`datasets` `google-research-datasets/mbpp` `sanitized`/`full`,
    local JSON/JSONL, GitHub `mbpp.jsonl` fallback, and a deterministic offline synthetic
    Python task generator for `--model fake` L0/L1 CPU testing).
  - Unselected writer drafts: Generated live from `Qwen/Qwen2.5-1.5B-Instruct` (greedy,
    cached via `--cache-dir`, `filtered_on_reference=False`).
  - Unified sandbox: ONE isolated `python3 -I` subprocess runner (`2.0s` timeout, process
    group kill on timeout, decoupled visible/hidden reporting, exact wall-clock gate
    timing) used for BOTH the visible gate and full-suite evaluation.
  - Six clean arms across 3 readers (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`,
    `microsoft/phi-4`; greedy vLLM + HF fallback + `--model fake`):
      1. `solve_scratch`    - Reader solves from spec + `assert_0` alone (0 writer tokens).
      2. `accept_draft`     - Ship 1.5B draft verbatim (0 reader tokens; charges writer).
      3. `draft_warning`    - 1.5B draft + zero-information 1-sentence warning (no banner).
      4. `draft_checker`    - 1.5B draft + non-leaking `[VISIBLE TEST CHECK: PASS|FAIL]`
                              banner ONLY (zero tracebacks, zero expected outputs).
      5. `draft_spec_check` - 1.5B draft + edge-case & spec-compliance verification prompt.
      6. `route_draft_self` - Live prospective router: return draft verbatim on visible
                              pass, invoke `solve_scratch` on visible fail (exact writer +
                              gate + reader tokens, param-weighted FLOPs, and latency).
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from fractions import Fraction
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import signal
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

from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp083_live_code_delegation.json"
DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-4",
)
DEFAULT_N_TASKS = 160
DEFAULT_SEED = 2037
DEFAULT_SANDBOX_TIMEOUT_S = 2.0
MBPP_GITHUB_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
)

WARNING_SENTENCE = (
    "This draft may contain a bug or miss edge cases; check it carefully against "
    "the problem specification."
)

KNOWN_MODEL_PARAMS_B: dict[str, float] = {
    "fake": 1.54,
    "Qwen/Qwen2.5-1.5B": 1.54,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.54,
    "Qwen/Qwen2.5-7B-Instruct": 7.62,
    "NousResearch/Meta-Llama-3.1-8B-Instruct": 8.03,
    "meta-llama/Llama-3.1-8B-Instruct": 8.03,
    "microsoft/phi-4": 14.66,
    "Qwen/Qwen2.5-14B-Instruct": 14.77,
}

FORBIDDEN_TRACEBACK_MARKERS: tuple[str, ...] = (
    "Traceback (most recent call last)",
    "AssertionError",
    "TypeError",
    "ValueError",
    "IndexError",
    "KeyError",
    "ZeroDivisionError",
    "SyntaxError",
    "TimeoutError",
    "NameError",
    "AttributeError",
    "RuntimeError",
    "RecursionError",
)

DISALLOWED_TASK_PATTERNS: tuple[str, ...] = (
    "open(",
    "urllib",
    "requests",
    "sqlite3",
    "matplotlib",
    "pandas",
    "numpy",
    "scipy",
    "cv2",
    "sklearn",
    "input(",
)

_SANDBOX_SENTINEL = "__EXP083_SANDBOX_JSON__:"

_SANDBOX_DRIVER = textwrap.dedent(
    """
    import io
    import json
    import sys
    import time

    SENTINEL = "__EXP083_SANDBOX_JSON__:"
    orig_stdout = sys.stdout

    def emit(obj):
        orig_stdout.write(SENTINEL + json.dumps(obj) + "\\n")
        orig_stdout.flush()

    payload = json.loads(sys.stdin.read())
    setup_code = payload.get("setup_code", "")
    code = payload.get("code", "")
    visible_test = payload["visible_test"]
    hidden_tests = payload.get("hidden_tests", [])
    run_hidden = bool(payload.get("run_hidden", True))

    ns = {}
    sink_out = io.StringIO()
    sink_err = io.StringIO()
    sys.stdout = sink_out
    sys.stderr = sink_err

    try:
        if setup_code.strip():
            exec(compile(setup_code, "<setup>", "exec"), ns, ns)
    except Exception:
        emit({
            "stage": "visible",
            "visible_pass": False,
            "failure_category": "RUNTIME_ERROR",
            "t_mono": time.monotonic(),
        })
        emit({
            "stage": "full",
            "visible_pass": False,
            "full_pass": False,
            "failure_category": "RUNTIME_ERROR",
            "t_mono": time.monotonic(),
        })
        sys.exit(0)

    try:
        compiled = compile(code, "<candidate>", "exec")
    except SyntaxError:
        emit({
            "stage": "visible",
            "visible_pass": False,
            "failure_category": "SYNTAX_ERROR",
            "t_mono": time.monotonic(),
        })
        emit({
            "stage": "full",
            "visible_pass": False,
            "full_pass": False,
            "failure_category": "SYNTAX_ERROR",
            "t_mono": time.monotonic(),
        })
        sys.exit(0)

    try:
        exec(compiled, ns, ns)
    except Exception:
        emit({
            "stage": "visible",
            "visible_pass": False,
            "failure_category": "RUNTIME_ERROR",
            "t_mono": time.monotonic(),
        })
        emit({
            "stage": "full",
            "visible_pass": False,
            "full_pass": False,
            "failure_category": "RUNTIME_ERROR",
            "t_mono": time.monotonic(),
        })
        sys.exit(0)

    try:
        exec(compile(visible_test, "<visible_test>", "exec"), ns, ns)
        vis_ok = True
        vis_fail_cat = "NONE"
    except AssertionError:
        vis_ok = False
        vis_fail_cat = "ASSERTION_ERROR"
    except Exception:
        vis_ok = False
        vis_fail_cat = "RUNTIME_ERROR"

    emit({
        "stage": "visible",
        "visible_pass": vis_ok,
        "failure_category": vis_fail_cat,
        "t_mono": time.monotonic(),
    })

    if not vis_ok or not run_hidden:
        emit({
            "stage": "full",
            "visible_pass": vis_ok,
            "full_pass": vis_ok if not run_hidden else False,
            "failure_category": vis_fail_cat,
            "t_mono": time.monotonic(),
        })
        sys.exit(0)

    full_ok = True
    full_fail_cat = "NONE"
    for idx, ht in enumerate(hidden_tests):
        try:
            exec(compile(ht, f"<hidden_test_{idx}>", "exec"), ns, ns)
        except AssertionError:
            full_ok = False
            full_fail_cat = "ASSERTION_ERROR"
            break
        except Exception:
            full_ok = False
            full_fail_cat = "RUNTIME_ERROR"
            break

    emit({
        "stage": "full",
        "visible_pass": True,
        "full_pass": full_ok,
        "failure_category": full_fail_cat,
        "t_mono": time.monotonic(),
    })
    """
).strip()


class CodeDelegationArm(str, Enum):
    """The six preregistered arms for EXP-083."""

    SOLVE_SCRATCH = "solve_scratch"
    ACCEPT_DRAFT = "accept_draft"
    DRAFT_WARNING = "draft_warning"
    DRAFT_CHECKER = "draft_checker"
    DRAFT_SPEC_CHECK = "draft_spec_check"
    ROUTE_DRAFT_SELF = "route_draft_self"


ORDERED_ARMS: tuple[CodeDelegationArm, ...] = (
    CodeDelegationArm.SOLVE_SCRATCH,
    CodeDelegationArm.ACCEPT_DRAFT,
    CodeDelegationArm.DRAFT_WARNING,
    CodeDelegationArm.DRAFT_CHECKER,
    CodeDelegationArm.DRAFT_SPEC_CHECK,
    CodeDelegationArm.ROUTE_DRAFT_SELF,
)

READER_PROMPT_ARMS: tuple[CodeDelegationArm, ...] = (
    CodeDelegationArm.SOLVE_SCRATCH,
    CodeDelegationArm.DRAFT_WARNING,
    CodeDelegationArm.DRAFT_CHECKER,
    CodeDelegationArm.DRAFT_SPEC_CHECK,
)


class VisibleCheckStatus(str, Enum):
    """Binary visible-test check status shown to `draft_checker`."""

    PASS = "PASS"
    FAIL = "FAIL"


VISIBLE_CHECK_BANNERS: dict[VisibleCheckStatus, str] = {
    VisibleCheckStatus.PASS: "[VISIBLE TEST CHECK: PASS]",
    VisibleCheckStatus.FAIL: "[VISIBLE TEST CHECK: FAIL]",
}

ALLOWED_CHECKER_BANNERS: frozenset[str] = frozenset(VISIBLE_CHECK_BANNERS.values())


class DraftBucket(str, Enum):
    """Ground-truth partition of unselected small-model drafts."""

    VALID = "valid"
    VISIBLE_FAIL = "visible_fail"
    HIDDEN_ESCAPE = "hidden_escape"


class SandboxFailureKind(str, Enum):
    """Internal telemetry classification of sandbox execution failures (never shown to prompts)."""

    NONE = "NONE"
    EMPTY_OR_UNPARSEABLE = "EMPTY_OR_UNPARSEABLE"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    ASSERTION_ERROR = "ASSERTION_ERROR"
    TIMEOUT = "TIMEOUT"
    CRASH = "CRASH"


class BackendKind(str, Enum):
    """LLM generation backend."""

    AUTO = "auto"
    FAKE = "fake"
    VLLM = "vllm"
    HF = "hf"


class TaskSource(str, Enum):
    """Source for held-out Python coding tasks."""

    AUTO = "auto"
    HF_DATASETS = "hf_datasets"
    LOCAL_JSON = "local_json"
    GITHUB_JSONL = "github_jsonl"
    SYNTHETIC = "synthetic"


class TradeoffRegime(str, Enum):
    """Pass-vs-escape dominance classification between candidate and baseline."""

    DOMINATES = "dominates"
    DOMINATED = "dominated"
    MORE_PASSES_MORE_ESCAPES = "more_passes_more_escapes"
    FEWER_PASSES_FEWER_ESCAPES = "fewer_passes_fewer_escapes"
    TIE = "tie"


@dataclass(frozen=True)
class RawCodeTask:
    """Immutable coding task prior to draft generation."""

    task_id: int
    text: str
    fn_sig: str
    fn_name: str
    test_setup_code: str
    visible_test: str
    hidden_tests: tuple[str, ...]
    ref_code: str


@dataclass(frozen=True)
class SandboxResult:
    """Unified isolated `python3 -I` sandbox outcome."""

    visible_pass: bool
    full_pass: bool
    hidden_escape: bool
    visible_status: VisibleCheckStatus
    failure_category: SandboxFailureKind
    gate_elapsed_seconds: float
    full_elapsed_seconds: float
    timed_out: bool


@dataclass(frozen=True)
class CodePromptInput:
    """Strictly non-privileged runtime fields visible to prompt builders."""

    task_id: int
    text: str
    fn_sig: str
    visible_test: str
    draft_code: str
    visible_status: VisibleCheckStatus
    checker_banner: str


@dataclass(frozen=True)
class CodeTaskItem:
    """One unselected coding task paired with its live 1.5B draft and ground-truth scoring fields."""

    task_id: int
    text: str
    fn_sig: str
    fn_name: str
    test_setup_code: str
    visible_test: str
    hidden_tests: tuple[str, ...]
    ref_code: str
    writer_prompt_text: str
    draft_raw_text: str
    draft_code: str
    draft_extract_ok: bool
    draft_sandbox: SandboxResult
    draft_bucket: DraftBucket
    writer_prompt_tokens: int
    writer_gen_tokens: int
    writer_elapsed_seconds: float

    def to_prompt_input(self) -> CodePromptInput:
        """Project strictly to non-privileged fields before building any arm prompt."""
        status = self.draft_sandbox.visible_status
        return CodePromptInput(
            task_id=self.task_id,
            text=self.text,
            fn_sig=self.fn_sig,
            visible_test=self.visible_test,
            draft_code=self.draft_code,
            visible_status=status,
            checker_banner=VISIBLE_CHECK_BANNERS[status],
        )


@dataclass(frozen=True)
class CodeChatPrompt:
    """Rendered chat prompt with explicit scaffold and banner tracking for leakage audits."""

    arm: CodeDelegationArm
    task_id: int
    system: str
    user: str
    scaffold_text: str
    checker_banner: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class GenerationOutput:
    """One model completion with exact token counts and measured wall-clock time."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float


@dataclass(frozen=True)
class CodeItemOutcome:
    """Scored per-task outcome for one reader and one arm."""

    task_id: int
    arm: CodeDelegationArm
    draft_bucket: DraftBucket
    draft_visible_status: VisibleCheckStatus
    extracted_code: str
    extract_ok: bool
    syntax_ok: bool
    visible_pass: bool
    full_pass: bool
    hidden_escape: bool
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
    def total_gen_tokens(self) -> int:
        return self.writer_gen_tokens + self.reader_gen_tokens

    @property
    def total_wall_clock_seconds(self) -> float:
        return self.writer_elapsed_seconds + self.gate_elapsed_seconds + self.reader_elapsed_seconds


@dataclass(frozen=True)
class PairedCodeStats:
    """Exact paired rescue/damage contrast (`candidate` minus `baseline`) plus escape tradeoff."""

    n: int
    candidate_full_pass: int
    baseline_full_pass: int
    rescues: int
    damage: int
    both_pass: int
    both_fail: int
    net_count: int
    net_rate: float
    mcnemar_p_two_sided: float
    candidate_escapes: int
    baseline_escapes: int
    delta_escapes: int
    delta_escape_rate: float
    tradeoff_regime: TradeoffRegime
    hidden_penalty_breakeven_lambda: float | None


@dataclass(frozen=True)
class CodeArmMetrics:
    """Aggregated accuracy, escape rate, cost, latency, and paired lift on one stratum."""

    stratum: str
    n: int
    visible_pass_count: int
    visible_pass_rate: float
    full_pass_count: int
    full_pass_rate: float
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
    ast_copy_count: int
    ast_copy_rate: float
    writer_calls: int
    gate_calls: int
    reader_calls: int
    mean_writer_prompt_tokens: float
    mean_writer_gen_tokens: float
    mean_reader_prompt_tokens: float
    mean_reader_gen_tokens: float
    mean_total_tokens: float
    mean_total_gen_tokens: float
    total_tokens_sum: int
    total_gen_tokens_sum: int
    total_writer_seconds: float
    total_gate_seconds: float
    total_reader_seconds: float
    total_wall_clock_seconds: float
    mean_wall_clock_seconds: float
    param_weighted_flops_ratio_vs_scratch: float
    vs_scratch: PairedCodeStats


class CodeGenBackend(Protocol):
    """Protocol implemented by fake, vLLM, and HF code generation backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate(
        self,
        prompts: Sequence[CodeChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        ...

    def close(self) -> None:
        ...


def estimate_model_params_b(model_id: str, observed_params: int | None = None) -> float:
    """Return model parameter count in billions for FLOPs normalization."""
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


def extract_first_def_signature(code: str) -> tuple[str, str] | None:
    """Extract the first top-level `def name(...):` header and function name from reference code."""
    try:
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                args_src = ast.unparse(node.args)
                return f"def {node.name}({args_src}):", node.name
    except SyntaxError:
        pass
    for line in code.replace("\r\n", "\n").splitlines():
        s = line.strip()
        m = re.match(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(.*\)\s*(?:->.*)?:\s*$", s)
        if m:
            return s, m.group(1)
    return None


def classify_draft_bucket(visible_pass: bool, full_pass: bool) -> DraftBucket:
    """Partition a draft into VALID, VISIBLE_FAIL, or HIDDEN_ESCAPE."""
    if not visible_pass:
        return DraftBucket.VISIBLE_FAIL
    if full_pass:
        return DraftBucket.VALID
    return DraftBucket.HIDDEN_ESCAPE


def normalize_ast_code(code: str) -> str | None:
    """Canonical AST dump (stripped of docstrings) for exact draft-copy detection."""
    if not code.strip():
        return None
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        return ast.dump(tree, include_attributes=False)
    except SyntaxError:
        return None


def _strip_top_level_asserts_and_main(code: str) -> str:
    """Remove top-level demo `assert` statements or `if __name__ == '__main__':` blocks."""
    cleaned = code.replace("\r\n", "\n").strip()
    if not cleaned:
        return ""
    try:
        tree = ast.parse(cleaned)
        kept: list[ast.stmt] = []
        for stmt in tree.body:
            if isinstance(stmt, ast.Assert):
                continue
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == "__name__"
            ):
                continue
            kept.append(stmt)
        if not kept:
            return cleaned
        if len(kept) == len(tree.body):
            return cleaned
        new_mod = ast.Module(body=kept, type_ignores=[])
        ast.fix_missing_locations(new_mod)
        return ast.unparse(new_mod).strip()
    except SyntaxError:
        lines = []
        for ln in cleaned.splitlines():
            if ln.startswith("assert ") or ln.startswith("if __name__"):
                break
            lines.append(ln)
        return "\n".join(lines).strip()


def extract_python_code(fn_sig: str, fn_name: str, raw_text: str) -> tuple[str, bool]:
    """Extract executable Python code from fenced or raw model output.

    Selects the LAST fenced block defining `fn_name` (or any `def `), so reasoning/review
    arms like `draft_spec_check` that discuss or quote an earlier snippet still yield their
    final corrected implementation.
    """
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return "", False

    # 1. Closed markdown fences (```python ... ``` or ``` ... ```).
    fenced = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned_blocks = [b.strip() for b in fenced if b.strip()]
        def_name_pat = re.compile(rf"^\s*def\s+{re.escape(fn_name)}\s*\(", flags=re.MULTILINE)
        matching_name = [b for b in cleaned_blocks if def_name_pat.search(b)]
        if matching_name:
            code = _strip_top_level_asserts_and_main(matching_name[-1])
            return code, bool(code and "def " in code)
        matching_def = [
            b for b in cleaned_blocks if re.search(r"^\s*def\s+[A-Za-z_]", b, flags=re.MULTILINE)
        ]
        if matching_def:
            code = _strip_top_level_asserts_and_main(matching_def[-1])
            return code, bool(code and "def " in code)
        # Body-only fenced block without `def ` header.
        last_block = cleaned_blocks[-1]
        if "return " in last_block or last_block.startswith(("    ", "\t")):
            indented = textwrap.indent(textwrap.dedent(last_block), "    ")
            code = _strip_top_level_asserts_and_main(f"{fn_sig}\n{indented}")
            return code, bool(code and "def " in code)

    # 2. Unclosed trailing markdown fence (e.g., hit max_new_tokens right before closing ```).
    unclosed = list(re.finditer(r"```(?:python|py)?[ \t]*\n", text, flags=re.IGNORECASE))
    if unclosed:
        tail = text[unclosed[-1].end() :].strip()
        if "```" in tail:
            tail = tail.split("```", 1)[0].strip()
        if tail:
            if re.search(r"^\s*def\s+[A-Za-z_]", tail, flags=re.MULTILINE):
                code = _strip_top_level_asserts_and_main(tail)
                return code, bool(code and "def " in code)
            if "return " in tail:
                indented = textwrap.indent(textwrap.dedent(tail), "    ")
                code = _strip_top_level_asserts_and_main(f"{fn_sig}\n{indented}")
                return code, bool(code and "def " in code)

    # 3. Raw unfenced Python starting at imports or `def <fn_name>`.
    def_matches = list(
        re.finditer(rf"^(?:from\s+\S+\s+import\s+.*\n|import\s+.*\n)*def\s+{re.escape(fn_name)}\s*\(", text, flags=re.MULTILINE)
    )
    if not def_matches:
        def_matches = list(
            re.finditer(r"^(?:from\s+\S+\s+import\s+.*\n|import\s+.*\n)*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", text, flags=re.MULTILINE)
        )
    if def_matches:
        candidate = text[def_matches[-1].start() :].strip()
        # Trim trailing prose paragraphs separated by blank line that are not indented or Python defs/imports.
        lines = candidate.splitlines()
        kept_lines: list[str] = []
        in_fn = False
        for ln in lines:
            stripped = ln.strip()
            if not stripped:
                kept_lines.append(ln)
                continue
            if ln.startswith((" ", "\t")) or stripped.startswith(
                ("def ", "class ", "import ", "from ", "@", "#")
            ):
                if stripped.startswith("def "):
                    in_fn = True
                kept_lines.append(ln)
            elif in_fn:
                break
            else:
                kept_lines.append(ln)
        code = _strip_top_level_asserts_and_main("\n".join(kept_lines).strip())
        return code, bool(code and "def " in code)

    return "", False


def check_syntax_ok(code: str) -> bool:
    """Return True iff `code` is non-empty and parses cleanly as Python AST."""
    if not code.strip():
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_unified_sandbox(
    code: str,
    *,
    setup_code: str,
    visible_test: str,
    hidden_tests: Sequence[str],
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    run_hidden: bool = True,
) -> SandboxResult:
    """Execute candidate code in ONE isolated `python3 -I` subprocess with decoupled reporting.

    Guarantees:
      - Identical `python3 -I` environment for visible gate and full-suite evaluation.
      - Process-group termination (`os.killpg`) on timeout so child processes cannot hang.
      - Hidden-test timeouts NEVER flip an already-observed `visible_pass=True` to `False`.
      - Exact wall-clock gate latency (`gate_elapsed_seconds`) measured from parent spawn
        to completion of `setup + code + visible_test` via shared system `CLOCK_MONOTONIC`.
    """
    if not code or not code.strip() or "def " not in code:
        return SandboxResult(
            visible_pass=False,
            full_pass=False,
            hidden_escape=False,
            visible_status=VisibleCheckStatus.FAIL,
            failure_category=SandboxFailureKind.EMPTY_OR_UNPARSEABLE,
            gate_elapsed_seconds=0.0,
            full_elapsed_seconds=0.0,
            timed_out=False,
        )

    payload = json.dumps(
        {
            "setup_code": setup_code,
            "code": code,
            "visible_test": visible_test,
            "hidden_tests": list(hidden_tests),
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

    with tempfile.TemporaryDirectory(prefix="exp083_sbx_", dir=tmp_root) as tmp_dir:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _SANDBOX_DRIVER],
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

    vis_event: dict[str, Any] | None = None
    full_event: dict[str, Any] | None = None
    for line in stdout_text.splitlines():
        if line.startswith(_SANDBOX_SENTINEL):
            try:
                evt = json.loads(line[len(_SANDBOX_SENTINEL) :])
            except json.JSONDecodeError:
                continue
            if evt.get("stage") == "visible":
                vis_event = evt
            elif evt.get("stage") == "full":
                full_event = evt

    if vis_event is not None:
        vis_ok = bool(vis_event.get("visible_pass", False))
        t_vis = float(vis_event.get("t_mono", t_end))
        gate_elapsed = max(0.0, min(total_elapsed, t_vis - t_start))
        if full_event is not None:
            full_ok = bool(full_event.get("full_pass", False))
            fail_cat = SandboxFailureKind(str(full_event.get("failure_category", "CRASH")))
        elif timed_out:
            full_ok = False
            fail_cat = SandboxFailureKind.TIMEOUT
        else:
            full_ok = False
            fail_cat = SandboxFailureKind.CRASH
    else:
        vis_ok = False
        full_ok = False
        gate_elapsed = total_elapsed
        fail_cat = SandboxFailureKind.TIMEOUT if timed_out else SandboxFailureKind.CRASH

    # Algebraic invariant: full_pass cannot be True if visible_pass is False.
    if not vis_ok:
        full_ok = False

    hidden_escape = vis_ok and (not full_ok)
    return SandboxResult(
        visible_pass=vis_ok,
        full_pass=full_ok,
        hidden_escape=hidden_escape,
        visible_status=VisibleCheckStatus.PASS if vis_ok else VisibleCheckStatus.FAIL,
        failure_category=fail_cat,
        gate_elapsed_seconds=gate_elapsed,
        full_elapsed_seconds=total_elapsed,
        timed_out=timed_out,
    )


def generate_synthetic_code_tasks(
    n_tasks: int = DEFAULT_N_TASKS,
    seed: int = DEFAULT_SEED,
) -> list[RawCodeTask]:
    """Deterministic offline synthetic Python task generator for `--model fake` L0/L1 testing.

    Every generated task has an immutable `task_id`, 1 visible test (`assert_0`), 3 hidden
    edge-case tests (`assert_1..3`), and a verified reference solution that executes cleanly
    in `python3 -I`.
    """
    tasks: list[RawCodeTask] = []
    for idx in range(n_tasks):
        task_id = 10001 + idx
        h = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
        family = idx % 8
        p1 = 2 + (h[0] % 7)
        p2 = 3 + (h[1] % 9)
        p3 = 1 + (h[2] % 5)

        if family == 0:
            fn_name = f"sum_strictly_above_{idx}"
            fn_sig = f"def {fn_name}(nums, threshold):"
            text = (
                f"Write a Python function `{fn_name}(nums, threshold)` that returns the sum "
                f"of all positive integers in `nums` that are strictly greater than `threshold`. "
                f"Return 0 if no elements qualify."
            )
            a, b, c = p1 + 3, p1 + 7, p1 + 11
            vis = f"assert {fn_name}([{a}, {b}, {c}], {p1}) == {a + b + c}"
            h1 = f"assert {fn_name}([{p1}, {p1 + 2}, {-a}], {p1}) == {p1 + 2}"
            h2 = f"assert {fn_name}([], {p1}) == 0"
            h3 = f"assert {fn_name}([-5, -2, 0, {p1}], -10) == {p1}"
            ref = (
                f"{fn_sig}\n"
                f"    return sum(x for x in nums if x > 0 and x > threshold)"
            )
        elif family == 1:
            fn_name = f"clamp_values_{idx}"
            fn_sig = f"def {fn_name}(nums, lo, hi):"
            text = (
                f"Write a Python function `{fn_name}(nums, lo, hi)` that returns a new list "
                f"where every number below `lo` becomes `lo` and every number above `hi` becomes `hi`."
            )
            lo, hi = p1, p1 + p2 + 2
            vis = f"assert {fn_name}([{lo + 1}, {hi + 4}, {lo + 2}], {lo}, {hi}) == [{lo + 1}, {hi}, {lo + 2}]"
            h1 = f"assert {fn_name}([{lo - 5}, {lo}, {hi + 2}], {lo}, {hi}) == [{lo}, {lo}, {hi}]"
            h2 = f"assert {fn_name}([], {lo}, {hi}) == []"
            h3 = f"assert {fn_name}([-10, 0, 50], -3, 3) == [-3, 0, 3]"
            ref = (
                f"{fn_sig}\n"
                f"    return [lo if x < lo else (hi if x > hi else x) for x in nums]"
            )
        elif family == 2:
            fn_name = f"unique_in_order_{idx}"
            fn_sig = f"def {fn_name}(items):"
            text = (
                f"Write a Python function `{fn_name}(items)` that removes duplicate elements "
                f"from `items` while preserving the order of first appearance."
            )
            a, b, c = p1, p1 + 2, p1 + 5
            vis = f"assert {fn_name}([{a}, {b}, {b}, {c}]) == [{a}, {b}, {c}]"
            h1 = f"assert {fn_name}([{c}, {a}, {c}, {b}, {a}]) == [{c}, {a}, {b}]"
            h2 = f"assert {fn_name}([]) == []"
            h3 = f"assert {fn_name}([{b}, {-a}, {b}, {-a}]) == [{b}, {-a}]"
            ref = (
                f"{fn_sig}\n"
                f"    seen = set()\n"
                f"    out = []\n"
                f"    for x in items:\n"
                f"        if x not in seen:\n"
                f"            seen.add(x)\n"
                f"            out.append(x)\n"
                f"    return out"
            )
        elif family == 3:
            fn_name = f"count_nonzero_multiples_{idx}"
            fn_sig = f"def {fn_name}(nums, divisor):"
            text = (
                f"Write a Python function `{fn_name}(nums, divisor)` that counts how many "
                f"non-zero integers in `nums` are evenly divisible by `divisor`. Return 0 if `divisor == 0`."
            )
            d = p1
            vis = f"assert {fn_name}([{d}, {2 * d}, {2 * d + 1}, {3 * d}], {d}) == 3"
            h1 = f"assert {fn_name}([0, {d}, {-2 * d}, 0], {d}) == 2"
            h2 = f"assert {fn_name}([], {d}) == 0"
            h3 = f"assert {fn_name}([{d}, {2 * d}], 0) == 0"
            ref = (
                f"{fn_sig}\n"
                f"    if divisor == 0:\n"
                f"        return 0\n"
                f"    return sum(1 for x in nums if x != 0 and x % divisor == 0)"
            )
        elif family == 4:
            fn_name = f"running_max_diff_{idx}"
            fn_sig = f"def {fn_name}(nums):"
            text = (
                f"Write a Python function `{fn_name}(nums)` that returns the maximum value of "
                f"`nums[j] - nums[i]` for `0 <= i < j < len(nums)`. Return 0 if the list has "
                f"fewer than 2 elements or if no positive increase exists."
            )
            a, b, c = p1, p1 + p2, p1 + p2 + p3
            vis = f"assert {fn_name}([{a}, {b}, {c}]) == {c - a}"
            h1 = f"assert {fn_name}([{c}, {b}, {a}]) == 0"
            h2 = f"assert {fn_name}([{c}, {a}, {b}]) == {b - a}"
            h3 = f"assert {fn_name}([{a}]) == 0"
            ref = (
                f"{fn_sig}\n"
                f"    if len(nums) < 2:\n"
                f"        return 0\n"
                f"    min_so_far = nums[0]\n"
                f"    best = 0\n"
                f"    for x in nums[1:]:\n"
                f"        if x - min_so_far > best:\n"
                f"            best = x - min_so_far\n"
                f"        if x < min_so_far:\n"
                f"            min_so_far = x\n"
                f"    return best"
            )
        elif family == 5:
            fn_name = f"filter_min_length_{idx}"
            fn_sig = f"def {fn_name}(words, min_len):"
            text = (
                f"Write a Python function `{fn_name}(words, min_len)` that returns all strings "
                f"in `words` whose length is greater than or equal to `min_len`, preserving order."
            )
            k = p3 + 2
            short_w = "a" * (k - 1)
            exact_w = "b" * k
            long_w = "c" * (k + 2)
            vis = f"assert {fn_name}([{short_w!r}, {long_w!r}], {k}) == [{long_w!r}]"
            h1 = f"assert {fn_name}([{short_w!r}, {exact_w!r}, {long_w!r}], {k}) == [{exact_w!r}, {long_w!r}]"
            h2 = f"assert {fn_name}([], {k}) == []"
            h3 = f"assert {fn_name}(['', {exact_w!r}], 0) == ['', {exact_w!r}]"
            ref = (
                f"{fn_sig}\n"
                f"    return [w for w in words if len(w) >= min_len]"
            )
        elif family == 6:
            fn_name = f"second_largest_distinct_{idx}"
            fn_sig = f"def {fn_name}(nums):"
            text = (
                f"Write a Python function `{fn_name}(nums)` that returns the second largest "
                f"distinct number in `nums`, or `None` if fewer than two distinct numbers exist."
            )
            a, b, c = p1, p1 + p2, p1 + p2 + p3
            vis = f"assert {fn_name}([{a}, {c}, {b}]) == {b}"
            h1 = f"assert {fn_name}([{c}, {c}, {b}, {a}]) == {b}"
            h2 = f"assert {fn_name}([{a}, {a}]) is None"
            h3 = f"assert {fn_name}([-10, -2, -5, -2]) == -5"
            ref = (
                f"{fn_sig}\n"
                f"    uniq = sorted(set(nums), reverse=True)\n"
                f"    return uniq[1] if len(uniq) >= 2 else None"
            )
        else:
            fn_name = f"collapse_adjacent_{idx}"
            fn_sig = f"def {fn_name}(items):"
            text = (
                f"Write a Python function `{fn_name}(items)` that collapses only consecutive "
                f"equal elements into a single element while keeping non-adjacent repeats."
            )
            a, b, c = p1, p1 + 1, p1 + 2
            vis = f"assert {fn_name}([{a}, {a}, {b}, {c}, {c}]) == [{a}, {b}, {c}]"
            h1 = f"assert {fn_name}([{a}, {b}, {b}, {a}, {a}]) == [{a}, {b}, {a}]"
            h2 = f"assert {fn_name}([]) == []"
            h3 = f"assert {fn_name}([{a}, {a}, {a}]) == [{a}]"
            ref = (
                f"{fn_sig}\n"
                f"    out = []\n"
                f"    for x in items:\n"
                f"        if not out or out[-1] != x:\n"
                f"            out.append(x)\n"
                f"    return out"
            )

        tasks.append(
            RawCodeTask(
                task_id=task_id,
                text=text,
                fn_sig=fn_sig,
                fn_name=fn_name,
                test_setup_code="",
                visible_test=vis,
                hidden_tests=(h1, h2, h3),
                ref_code=ref,
            )
        )
    return tasks


def _parse_mbpp_row(row: dict[str, Any]) -> RawCodeTask | None:
    """Convert one MBPP (`sanitized` or `full`) row into a clean `RawCodeTask`."""
    tid = int(row["task_id"])
    text = str(row.get("prompt") or row.get("text") or "").strip()
    if not text:
        return None
    raw_tests = row.get("test_list") or []
    tlist = [str(t).strip() for t in raw_tests if str(t).strip()]
    if len(tlist) < 3:
        return None
    code = str(row.get("code") or "").replace("\r\n", "\n").strip()
    if not code:
        return None
    if any(bad in code for bad in DISALLOWED_TASK_PATTERNS):
        return None
    sig_info = extract_first_def_signature(code)
    if sig_info is None:
        return None
    fn_sig, fn_name = sig_info

    setup_parts: list[str] = []
    if row.get("test_imports"):
        imports_val = row["test_imports"]
        if isinstance(imports_val, list):
            setup_parts.extend(str(x).strip() for x in imports_val if str(x).strip())
        elif isinstance(imports_val, str) and imports_val.strip():
            setup_parts.append(imports_val.strip())
    if row.get("test_setup_code") and str(row["test_setup_code"]).strip():
        setup_parts.append(str(row["test_setup_code"]).replace("\r\n", "\n").strip())
    setup_code = "\n".join(setup_parts).strip()

    # Keep only clean tasks where visible_test is distinct from every hidden test.
    vis = tlist[0]
    hidden = tuple(t for t in tlist[1:] if t != vis)
    if len(hidden) < 2:
        return None

    return RawCodeTask(
        task_id=tid,
        text=text,
        fn_sig=fn_sig,
        fn_name=fn_name,
        test_setup_code=setup_code,
        visible_test=vis,
        hidden_tests=hidden,
        ref_code=code,
    )


def _load_rows_from_local_file(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}")
        return data
    if raw.startswith("{") and "\n" not in raw:
        obj = json.loads(raw)
        if isinstance(obj, dict) and "tasks" in obj and isinstance(obj["tasks"], list):
            return obj["tasks"]
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_code_tasks(
    *,
    task_source: TaskSource = TaskSource.AUTO,
    n_tasks: int = DEFAULT_N_TASKS,
    seed: int = DEFAULT_SEED,
    mbpp_config: str = "sanitized",
    mbpp_split: str = "test",
    tasks_path: Path | None = None,
    cache_dir: Path | None = None,
    verify_reference: bool = True,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
) -> tuple[list[RawCodeTask], dict[str, Any]]:
    """Load `n_tasks` clean held-out Python coding tasks (`1` visible + `>= 2` hidden asserts).

    Note: Reference verification (`verify_reference=True`) only filters broken benchmark tasks
    whose ground-truth reference fails in clean `python3 -I` (e.g., missing third-party
    packages). It NEVER filters writer drafts (`filtered_on_reference=False` for all drafts).
    """
    if task_source is TaskSource.SYNTHETIC:
        tasks = generate_synthetic_code_tasks(n_tasks=n_tasks, seed=seed)
        return tasks, {
            "task_source": TaskSource.SYNTHETIC.value,
            "n_tasks": len(tasks),
            "seed": seed,
            "tasks_skipped_bad_ref": 0,
            "task_ids_sha256": hashlib.sha256(
                ",".join(str(t.task_id) for t in tasks).encode("utf-8")
            ).hexdigest(),
        }

    rows: list[dict[str, Any]] = []
    origin_desc = ""

    if task_source is TaskSource.LOCAL_JSON or (
        task_source is TaskSource.AUTO and tasks_path is not None
    ):
        if tasks_path is None or not tasks_path.exists():
            raise FileNotFoundError(f"Local tasks file not found: {tasks_path}")
        rows = _load_rows_from_local_file(tasks_path)
        origin_desc = f"local_json:{tasks_path}"
    else:
        tried_hf = False
        if task_source in (TaskSource.AUTO, TaskSource.HF_DATASETS):
            tried_hf = True
            try:
                from datasets import load_dataset

                ds = load_dataset("google-research-datasets/mbpp", mbpp_config, split=mbpp_split)
                rows = [dict(r) for r in ds]
                origin_desc = f"hf_datasets:google-research-datasets/mbpp:{mbpp_config}:{mbpp_split}"
            except Exception as exc:
                if task_source is TaskSource.HF_DATASETS:
                    raise RuntimeError(
                        f"Failed loading HF datasets MBPP ({mbpp_config}/{mbpp_split}): {exc}"
                    ) from exc

        if not rows and task_source in (TaskSource.AUTO, TaskSource.GITHUB_JSONL):
            mbpp_dir = cache_dir if cache_dir is not None else Path("/tmp/mbpp_cache")
            mbpp_dir.mkdir(parents=True, exist_ok=True)
            local_jsonl = mbpp_dir / "mbpp.jsonl"
            if not local_jsonl.exists() or local_jsonl.stat().st_size < 10_000:
                data = urllib.request.urlopen(MBPP_GITHUB_URL, timeout=30).read()
                local_jsonl.write_bytes(data)
            all_rows = _load_rows_from_local_file(local_jsonl)
            # Official MBPP test split is task_id 11..510.
            if mbpp_split == "test":
                rows = [r for r in all_rows if 11 <= int(r["task_id"]) <= 510]
            else:
                rows = [r for r in all_rows if int(r["task_id"]) >= 11]
            origin_desc = f"github_jsonl:{local_jsonl} (tried_hf={tried_hf})"

    parsed: list[RawCodeTask] = []
    seen_ids: set[int] = set()
    for row in sorted(rows, key=lambda r: int(r["task_id"])):
        t = _parse_mbpp_row(row)
        if t is None or t.task_id in seen_ids:
            continue
        seen_ids.add(t.task_id)
        parsed.append(t)

    selected: list[RawCodeTask] = []
    skipped_bad_ref = 0
    for t in parsed:
        if verify_reference:
            ref_res = run_unified_sandbox(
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

    if len(selected) < n_tasks:
        raise RuntimeError(
            f"Only {len(selected)} clean tasks available from {origin_desc}, requested {n_tasks}."
        )

    return selected, {
        "task_source": origin_desc,
        "mbpp_config": mbpp_config,
        "mbpp_split": mbpp_split,
        "n_tasks": len(selected),
        "seed": seed,
        "tasks_skipped_bad_ref": skipped_bad_ref,
        "first_task_id": selected[0].task_id,
        "last_task_id": selected[-1].task_id,
        "task_ids_sha256": hashlib.sha256(
            ",".join(str(t.task_id) for t in selected).encode("utf-8")
        ).hexdigest(),
    }


def build_writer_prompt(task: RawCodeTask) -> CodeChatPrompt:
    """Build the strictly non-privileged writer prompt (identical contract to `solve_scratch`)."""
    inp = CodePromptInput(
        task_id=task.task_id,
        text=task.text,
        fn_sig=task.fn_sig,
        visible_test=task.visible_test,
        draft_code="",
        visible_status=VisibleCheckStatus.FAIL,
        checker_banner="",
    )
    return build_arm_prompt(inp, CodeDelegationArm.SOLVE_SCRATCH)


def build_arm_prompt(inp: CodePromptInput, arm: CodeDelegationArm) -> CodeChatPrompt:
    """Construct the exact chat prompt for a reader-invoking arm using ONLY `CodePromptInput`."""
    spec_block = (
        f"Problem specification:\n{inp.text.strip()}\n\n"
        f"Required function signature:\n{inp.fn_sig.strip()}\n\n"
        f"Visible example test:\n{inp.visible_test.strip()}"
    )
    draft_display = inp.draft_code.strip() if inp.draft_code.strip() else "# (empty draft)"

    if arm is CodeDelegationArm.SOLVE_SCRATCH:
        system = (
            "You are a concise Python programmer. Output ONLY a single valid Python code "
            "block implementing the requested function."
        )
        u_suffix = (
            "\n\nWrite the complete Python function inside a single ```python ... ``` code block."
        )
        user = f"{spec_block}{u_suffix}"
        scaffold = (
            f"{system}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_suffix}"
        )
        return CodeChatPrompt(
            arm=arm,
            task_id=inp.task_id,
            system=system,
            user=user,
            scaffold_text=scaffold,
            checker_banner="",
        )

    if arm is CodeDelegationArm.DRAFT_WARNING:
        system = (
            "You are a careful Python programmer. A smaller model drafted a candidate "
            "implementation. Output ONLY a single valid Python code block implementing "
            "the requested function."
        )
        u_mid = "\n\nCandidate draft:\n```python\n"
        u_tail = (
            f"\n```\n\n{WARNING_SENTENCE}\n\n"
            "Return the final Python function inside a single ```python ... ``` code block."
        )
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{system}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_mid}{u_tail}"
        )
        return CodeChatPrompt(
            arm=arm,
            task_id=inp.task_id,
            system=system,
            user=user,
            scaffold_text=scaffold,
            checker_banner="",
        )

    if arm is CodeDelegationArm.DRAFT_CHECKER:
        banner = inp.checker_banner
        if banner not in ALLOWED_CHECKER_BANNERS:
            raise ValueError(
                f"Invalid checker_banner {banner!r}; must be strictly in {sorted(ALLOWED_CHECKER_BANNERS)}"
            )
        system = (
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
            f"{system}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_mid}{u_tail}"
        )
        return CodeChatPrompt(
            arm=arm,
            task_id=inp.task_id,
            system=system,
            user=user,
            scaffold_text=scaffold,
            checker_banner=banner,
        )

    if arm is CodeDelegationArm.DRAFT_SPEC_CHECK:
        system = (
            "You are a careful Python code reviewer. A smaller model drafted a candidate "
            "implementation that may miss edge cases or violate the specification. First "
            "list the key edge cases and verify whether the draft complies with every "
            "requirement in the specification. Then output the final corrected Python "
            "function inside a ```python ... ``` code block."
        )
        u_mid = "\n\nCandidate draft:\n```python\n"
        u_tail = (
            "\n```\n\nFirst briefly list key edge cases and verify specification compliance, "
            "then return the final Python function inside a ```python ... ``` code block."
        )
        user = f"{spec_block}{u_mid}{draft_display}{u_tail}"
        scaffold = (
            f"{system}\nProblem specification:\nRequired function signature:\n"
            f"Visible example test:{u_mid}{u_tail}"
        )
        return CodeChatPrompt(
            arm=arm,
            task_id=inp.task_id,
            system=system,
            user=user,
            scaffold_text=scaffold,
            checker_banner="",
        )

    raise ValueError(f"Arm {arm.value!r} does not invoke a reader prompt.")


def _extract_assertion_rhs_literals(assertion: str) -> list[str]:
    """Extract non-trivial RHS expected output expressions from `assert lhs == rhs`."""
    if "==" not in assertion:
        return []
    rhs = assertion.rsplit("==", 1)[1].strip()
    if len(rhs) < 3 or rhs in {"True", "False", "None", "[]", "{}", "()", '""', "''"}:
        return []
    return [rhs]


def assert_no_hidden_leakage(prompt: CodeChatPrompt, item: CodeTaskItem) -> None:
    """Programmatically verify ZERO hidden tests, tracebacks, or expected hidden outputs leak."""
    full_text = prompt.full_text()
    scaffold = prompt.scaffold_text

    # 1. Banner strictness across ALL arms.
    if prompt.arm is CodeDelegationArm.DRAFT_CHECKER:
        if prompt.checker_banner not in ALLOWED_CHECKER_BANNERS:
            raise AssertionError(
                f"draft_checker banner invalid on task {item.task_id}: {prompt.checker_banner!r}"
            )
        expected_banner = VISIBLE_CHECK_BANNERS[item.draft_sandbox.visible_status]
        if prompt.checker_banner != expected_banner:
            raise AssertionError(
                f"draft_checker banner mismatch on task {item.task_id}: "
                f"got {prompt.checker_banner!r}, expected {expected_banner!r}"
            )
        if prompt.checker_banner not in prompt.user:
            raise AssertionError(
                f"draft_checker banner missing from user prompt on task {item.task_id}"
            )
    else:
        if prompt.checker_banner != "":
            raise AssertionError(
                f"Non-checker arm {prompt.arm.value} carried banner {prompt.checker_banner!r}"
            )
        for forbidden_banner in ALLOWED_CHECKER_BANNERS:
            if forbidden_banner in full_text:
                raise AssertionError(
                    f"Non-checker arm {prompt.arm.value} leaked banner {forbidden_banner!r}"
                )

    # 2. No traceback or exception names anywhere in scaffold or checker banner.
    for marker in FORBIDDEN_TRACEBACK_MARKERS:
        if marker in scaffold or marker in prompt.checker_banner:
            raise AssertionError(
                f"Arm {prompt.arm.value} leaked traceback/exception marker {marker!r} "
                f"on task {item.task_id}"
            )

    # 3. No hidden test assertion string anywhere in the entire prompt.
    for ht in item.hidden_tests:
        ht_clean = ht.strip()
        if ht_clean and ht_clean in full_text:
            raise AssertionError(
                f"Arm {prompt.arm.value} leaked hidden assertion {ht_clean!r} on task {item.task_id}"
            )
        # Check non-trivial expected hidden RHS outputs that do not legitimately appear
        # in the public specification, visible test, or candidate draft.
        for rhs in _extract_assertion_rhs_literals(ht_clean):
            if rhs in scaffold or rhs in prompt.checker_banner:
                raise AssertionError(
                    f"Arm {prompt.arm.value} scaffold leaked hidden RHS {rhs!r} on task {item.task_id}"
                )
            public_surface = f"{item.text}\n{item.visible_test}\n{item.draft_code}"
            if rhs not in public_surface and rhs in full_text:
                raise AssertionError(
                    f"Arm {prompt.arm.value} prompt leaked hidden RHS {rhs!r} on task {item.task_id}"
                )

    # 4. Solve-scratch must never include candidate draft text.
    if (
        prompt.arm is CodeDelegationArm.SOLVE_SCRATCH
        and item.draft_code.strip()
        and item.draft_code.strip() != item.fn_sig.strip()
        and item.draft_code.strip() in full_text
    ):
        raise AssertionError(
            f"solve_scratch prompt unexpectedly contains draft code on task {item.task_id}"
        )


def _synthesize_fake_code_from_prompt(
    user_text: str,
    *,
    mode: str,
) -> str:
    """Produce executable Python strictly from visible prompt text (zero hidden-test access).

    `mode` in `{"valid", "hidden_escape", "visible_fail"}` generates realistic Python
    implementations for the synthetic task families using ONLY the visible signature and spec.
    """
    m_sig = re.search(
        r"Required function signature:\n(def\s+([A-Za-z_][A-Za-z0-9_]*)\([^)]*\):)",
        user_text,
    )
    if not m_sig:
        return "def unknown(*args):\n    return None"
    fn_sig = m_sig.group(1).strip()
    fn_name = m_sig.group(2).strip()

    if fn_name.startswith("sum_strictly_above_"):
        if mode == "valid":
            return f"{fn_sig}\n    return sum(x for x in nums if x > 0 and x > threshold)"
        if mode == "hidden_escape":
            # Subtle bug: uses `>=` and omits `x > 0` — passes positive visible test, fails hidden!
            return f"{fn_sig}\n    return sum(x for x in nums if x >= threshold)"
        return f"{fn_sig}\n    return sum(x for x in nums if x < threshold)"

    if fn_name.startswith("clamp_values_"):
        if mode == "valid":
            return f"{fn_sig}\n    return [lo if x < lo else (hi if x > hi else x) for x in nums]"
        if mode == "hidden_escape":
            # Subtle bug: clamps upper bound only, forgets lower bound!
            return f"{fn_sig}\n    return [hi if x > hi else x for x in nums]"
        return f"{fn_sig}\n    return [lo for _ in nums]"

    if fn_name.startswith("unique_in_order_"):
        if mode == "valid":
            return (
                f"{fn_sig}\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for x in items:\n"
                "        if x not in seen:\n"
                "            seen.add(x)\n"
                "            out.append(x)\n"
                "    return out"
            )
        if mode == "hidden_escape":
            # Subtle bug: `sorted(set(items))` passes sorted visible test, fails unsorted hidden!
            return f"{fn_sig}\n    return sorted(set(items))"
        return f"{fn_sig}\n    return list(items)"

    if fn_name.startswith("count_nonzero_multiples_"):
        if mode == "valid":
            return (
                f"{fn_sig}\n"
                "    if divisor == 0:\n"
                "        return 0\n"
                "    return sum(1 for x in nums if x != 0 and x % divisor == 0)"
            )
        if mode == "hidden_escape":
            # Subtle bug: counts 0 as a multiple and omits `divisor == 0` guard!
            return f"{fn_sig}\n    return sum(1 for x in nums if x % divisor == 0)"
        return f"{fn_sig}\n    return len(nums)"

    if fn_name.startswith("running_max_diff_"):
        if mode == "valid":
            return (
                f"{fn_sig}\n"
                "    if len(nums) < 2:\n"
                "        return 0\n"
                "    min_so_far = nums[0]\n"
                "    best = 0\n"
                "    for x in nums[1:]:\n"
                "        if x - min_so_far > best:\n"
                "            best = x - min_so_far\n"
                "        if x < min_so_far:\n"
                "            min_so_far = x\n"
                "    return best"
            )
        if mode == "hidden_escape":
            # Subtle bug: `max(nums) - min(nums)` ignores index order i < j!
            return f"{fn_sig}\n    return max(nums) - min(nums) if nums else 0"
        return f"{fn_sig}\n    return 0"

    if fn_name.startswith("filter_min_length_"):
        if mode == "valid":
            return f"{fn_sig}\n    return [w for w in words if len(w) >= min_len]"
        if mode == "hidden_escape":
            # Subtle bug: strict `>` instead of `>=` — passes visible test, fails exact length!
            return f"{fn_sig}\n    return [w for w in words if len(w) > min_len]"
        return f"{fn_sig}\n    return [w for w in words if len(w) < min_len]"

    if fn_name.startswith("second_largest_distinct_"):
        if mode == "valid":
            return (
                f"{fn_sig}\n"
                "    uniq = sorted(set(nums), reverse=True)\n"
                "    return uniq[1] if len(uniq) >= 2 else None"
            )
        if mode == "hidden_escape":
            # Subtle bug: does not deduplicate before taking index 1!
            return f"{fn_sig}\n    s = sorted(nums, reverse=True)\n    return s[1] if len(s) >= 2 else None"
        return f"{fn_sig}\n    return max(nums) if nums else None"

    if fn_name.startswith("collapse_adjacent_"):
        if mode == "valid":
            return (
                f"{fn_sig}\n"
                "    out = []\n"
                "    for x in items:\n"
                "        if not out or out[-1] != x:\n"
                "            out.append(x)\n"
                "    return out"
            )
        if mode == "hidden_escape":
            # Subtle bug: removes ALL duplicates globally instead of adjacent only!
            return (
                f"{fn_sig}\n"
                "    seen = set()\n"
                "    out = []\n"
                "    for x in items:\n"
                "        if x not in seen:\n"
                "            seen.add(x)\n"
                "            out.append(x)\n"
                "    return out"
            )
        return f"{fn_sig}\n    return list(items)"

    # Fallback for non-synthetic prompts in fake mode.
    return f"{fn_sig}\n    return None"


def _extract_candidate_draft_from_user(user_text: str) -> str | None:
    m = re.search(r"Candidate draft:\n```python\n(.*?)\n```", user_text, flags=re.DOTALL)
    return m.group(1).strip() if m else None


class FakeCodeBackend:
    """Deterministic CPU-only backend operating strictly on visible prompt text.

    Used for L0/L1 CPU verification with zero network downloads. Produces real executable
    Python functions exercised through the real unified `python3 -I` subprocess sandbox.
    """

    def __init__(
        self,
        model_id: str = "fake",
        *,
        role: str = "reader",
        params_b: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.role = role
        self.params_b = (
            params_b
            if params_b is not None
            else (1.54 if role == "writer" else 7.62)
        )

    def count_tokens(self, text: str) -> int:
        return approx_token_count(text)

    def _bucket100(self, task_id: int, salt: str) -> int:
        digest = hashlib.sha256(f"{self.model_id}:{self.role}:{task_id}:{salt}".encode("utf-8")).digest()
        return digest[0] % 100

    def generate(
        self,
        prompts: Sequence[CodeChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        for prompt in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(prompt.full_text())
            draft_code = _extract_candidate_draft_from_user(prompt.user)

            if self.role == "writer":
                b = self._bucket100(prompt.task_id, "writer")
                if b < 35:
                    mode = "valid"
                elif b < 57:
                    mode = "hidden_escape"
                else:
                    mode = "visible_fail"
                code = _synthesize_fake_code_from_prompt(prompt.user, mode=mode)
                text = f"```python\n{code}\n```"
            else:
                b_scratch = self._bucket100(prompt.task_id, "scratch")
                if b_scratch < 78:
                    scratch_mode = "valid"
                elif b_scratch < 88:
                    scratch_mode = "hidden_escape"
                else:
                    scratch_mode = "visible_fail"

                if prompt.arm is CodeDelegationArm.SOLVE_SCRATCH:
                    code = _synthesize_fake_code_from_prompt(prompt.user, mode=scratch_mode)
                    text = f"```python\n{code}\n```"
                elif prompt.arm is CodeDelegationArm.DRAFT_WARNING:
                    # Generic warning triggers independent edge-case inspection ~80% of the time.
                    if self._bucket100(prompt.task_id, "warn") < 80 or not draft_code:
                        code = _synthesize_fake_code_from_prompt(prompt.user, mode=scratch_mode)
                    else:
                        code = draft_code
                    text = f"```python\n{code}\n```"
                elif prompt.arm is CodeDelegationArm.DRAFT_CHECKER:
                    # PASS banner induces rubber-stamping ~80% of the time; FAIL triggers rewrite.
                    if prompt.checker_banner == VISIBLE_CHECK_BANNERS[VisibleCheckStatus.PASS]:
                        if draft_code and self._bucket100(prompt.task_id, "pass_stamp") < 80:
                            code = draft_code
                        else:
                            code = _synthesize_fake_code_from_prompt(prompt.user, mode=scratch_mode)
                    else:
                        code = _synthesize_fake_code_from_prompt(prompt.user, mode=scratch_mode)
                    text = f"```python\n{code}\n```"
                elif prompt.arm is CodeDelegationArm.DRAFT_SPEC_CHECK:
                    # Explicit edge-case review catches edge cases at higher token count.
                    b_spec = self._bucket100(prompt.task_id, "spec")
                    spec_mode = "valid" if b_spec < 84 else ("hidden_escape" if b_spec < 92 else "visible_fail")
                    code = _synthesize_fake_code_from_prompt(prompt.user, mode=spec_mode)
                    text = (
                        "Edge cases checked:\n"
                        "- Empty input or minimal length\n"
                        "- Boundary inequalities, negatives, zeros, and duplicates\n"
                        "- Order preservation vs. sorting\n\n"
                        f"```python\n{code}\n```"
                    )
                else:
                    raise ValueError(f"Unsupported reader arm in FakeCodeBackend: {prompt.arm!r}")

            g_toks = min(max_new_tokens, self.count_tokens(text))
            elapsed = max(1e-6, time.perf_counter() - t0)
            outputs.append(
                GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=elapsed,
                )
            )
        return outputs

    def close(self) -> None:
        return None


def _render_chat_template(tokenizer: Any, prompt: CodeChatPrompt) -> str:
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


def _normalize_eos_ids(eos_raw: Any) -> set[int]:
    if eos_raw is None:
        return set()
    if isinstance(eos_raw, (list, tuple, set)):
        return {int(x) for x in eos_raw if x is not None}
    return {int(eos_raw)}


def _allocate_batch_elapsed(total_elapsed: float, gen_tokens: Sequence[int]) -> list[float]:
    """Allocate measured batch wall-clock time across items proportionally to decode tokens."""
    n = len(gen_tokens)
    if n == 0:
        return []
    total_gen = sum(max(0, int(g)) for g in gen_tokens)
    if total_gen <= 0:
        return [total_elapsed / n] * n
    return [total_elapsed * (max(0, int(g)) / total_gen) for g in gen_tokens]


class VllmCodeBackend:
    """Fast batched greedy generation backend via vLLM (primary L2 GPU backend)."""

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
        prompts: Sequence[CodeChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        from vllm import SamplingParams

        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        t0 = time.perf_counter()
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        batch_elapsed = max(0.0, time.perf_counter() - t0)

        gen_counts = [len(req.outputs[0].token_ids or []) for req in req_outputs]
        per_item_elapsed = _allocate_batch_elapsed(batch_elapsed, gen_counts)

        results: list[GenerationOutput] = []
        for req, item_sec in zip(req_outputs, per_item_elapsed, strict=True):
            first = req.outputs[0]
            prompt_ids = req.prompt_token_ids or []
            gen_ids = first.token_ids or []
            results.append(
                GenerationOutput(
                    text=first.text.strip(),
                    prompt_tokens=len(prompt_ids),
                    gen_tokens=len(gen_ids),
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


class HfCodeBackend:
    """Fallback greedy HuggingFace `transformers` backend (CUDA or CPU)."""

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
            eos_set = sorted(_normalize_eos_ids(self._tok.eos_token_id))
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
        prompts: Sequence[CodeChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        import torch

        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        pad_id = int(self._tok.pad_token_id)
        eos_ids = _normalize_eos_ids(self._tok.eos_token_id)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            eos_ids |= _normalize_eos_ids(getattr(gen_cfg, "eos_token_id", None))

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

                batch_decoded: list[tuple[str, int, int, bool]] = []
                for idx in range(len(batch_texts)):
                    gen_ids = out[idx, prompt_width:].tolist()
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
                    batch_decoded.append(
                        (
                            decoded,
                            int(prompt_lens[idx]),
                            len(actual_ids),
                            len(actual_ids) >= max_new_tokens and not hit_eos,
                        )
                    )
                per_item_sec = _allocate_batch_elapsed(
                    batch_elapsed, [row[2] for row in batch_decoded]
                )
                for (decoded, p_len, g_len, trunc), item_sec in zip(
                    batch_decoded, per_item_sec, strict=True
                ):
                    results.append(
                        GenerationOutput(
                            text=decoded,
                            prompt_tokens=p_len,
                            gen_tokens=g_len,
                            truncated=trunc,
                            elapsed_seconds=item_sec,
                        )
                    )
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_code_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    role: str = "reader",
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> CodeGenBackend:
    """Instantiate the requested code generation backend."""
    if model_id == "fake" or backend_kind is BackendKind.FAKE:
        return FakeCodeBackend(model_id=model_id, role=role)

    resolved = backend_kind
    if resolved is BackendKind.AUTO:
        try:
            import torch
            import vllm  # noqa: F401

            resolved = BackendKind.VLLM if torch.cuda.is_available() else BackendKind.HF
        except ImportError:
            resolved = BackendKind.HF

    if resolved is BackendKind.VLLM:
        return VllmCodeBackend(
            model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
    if resolved is BackendKind.HF:
        return HfCodeBackend(model_id, batch_size=batch_size)
    raise ValueError(f"Unsupported backend kind: {resolved!r}")


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def generate_or_load_unselected_drafts(
    tasks: Sequence[RawCodeTask],
    *,
    writer_model_id: str,
    backend_kind: BackendKind,
    writer_max_new_tokens: int = 384,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    cache_dir: Path | None = None,
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> tuple[list[CodeTaskItem], dict[str, Any]]:
    """Generate (or load cached) unselected live small-model drafts and score via unified sandbox.

    Guarantees `filtered_on_reference=False`: every task in `tasks` is preserved in order
    regardless of draft correctness or parseability.
    """
    task_ids_hash = hashlib.sha256(
        ",".join(str(t.task_id) for t in tasks).encode("utf-8")
    ).hexdigest()[:16]
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = (
            cache_dir
            / f"writer_drafts_{_safe_slug(writer_model_id)}_{len(tasks)}_{task_ids_hash}.json"
        )

    writer_prompts = [build_writer_prompt(t) for t in tasks]
    raw_gens: list[GenerationOutput] | None = None
    from_cache = False
    writer_params_b = estimate_model_params_b(writer_model_id)

    if cache_path is not None and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_ids = [int(r["task_id"]) for r in cached.get("drafts", [])]
        if cached_ids == [t.task_id for t in tasks]:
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
        writer_backend = create_code_backend(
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

    # Run unified sandbox sequentially on drafts for clean, uncontended gate wall-clock latency.
    items: list[CodeTaskItem] = []
    for task, w_prompt, w_gen in zip(tasks, writer_prompts, raw_gens, strict=True):
        draft_code, extract_ok = extract_python_code(task.fn_sig, task.fn_name, w_gen.text)
        sbx = run_unified_sandbox(
            draft_code,
            setup_code=task.test_setup_code,
            visible_test=task.visible_test,
            hidden_tests=task.hidden_tests,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        bucket = classify_draft_bucket(sbx.visible_pass, sbx.full_pass)
        items.append(
            CodeTaskItem(
                task_id=task.task_id,
                text=task.text,
                fn_sig=task.fn_sig,
                fn_name=task.fn_name,
                test_setup_code=task.test_setup_code,
                visible_test=task.visible_test,
                hidden_tests=task.hidden_tests,
                ref_code=task.ref_code,
                writer_prompt_text=w_prompt.full_text(),
                draft_raw_text=w_gen.text,
                draft_code=draft_code,
                draft_extract_ok=extract_ok,
                draft_sandbox=sbx,
                draft_bucket=bucket,
                writer_prompt_tokens=w_gen.prompt_tokens,
                writer_gen_tokens=w_gen.gen_tokens,
                writer_elapsed_seconds=w_gen.elapsed_seconds,
            )
        )

    writer_meta = {
        "writer_model": writer_model_id,
        "writer_params_b": writer_params_b,
        "writer_max_new_tokens": writer_max_new_tokens,
        "filtered_on_reference": False,
        "loaded_from_cache": from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "total_writer_elapsed_seconds": sum(it.writer_elapsed_seconds for it in items),
        "total_draft_gate_seconds": sum(it.draft_sandbox.gate_elapsed_seconds for it in items),
    }
    return items, writer_meta


def compute_escape_tradeoff(
    delta_passes: int,
    delta_escapes: int,
) -> tuple[TradeoffRegime, float | None]:
    """Classify pass-vs-escape tradeoff and compute breakeven penalty `lambda*`."""
    if delta_passes == 0 and delta_escapes == 0:
        return TradeoffRegime.TIE, None
    if delta_passes >= 0 and delta_escapes <= 0:
        return TradeoffRegime.DOMINATES, None
    if delta_passes <= 0 and delta_escapes >= 0:
        return TradeoffRegime.DOMINATED, None
    breakeven = delta_passes / delta_escapes
    if delta_passes > 0 and delta_escapes > 0:
        return TradeoffRegime.MORE_PASSES_MORE_ESCAPES, breakeven
    return TradeoffRegime.FEWER_PASSES_FEWER_ESCAPES, breakeven


def compute_paired_code_stats(
    candidate: Sequence[CodeItemOutcome],
    baseline: Sequence[CodeItemOutcome],
) -> PairedCodeStats:
    """Compute exact paired rescue/damage, two-sided McNemar p, and hidden-escape breakeven."""
    if len(candidate) != len(baseline):
        raise ValueError(f"Paired outcome length mismatch: {len(candidate)} vs {len(baseline)}")
    if not candidate:
        return PairedCodeStats(
            n=0,
            candidate_full_pass=0,
            baseline_full_pass=0,
            rescues=0,
            damage=0,
            both_pass=0,
            both_fail=0,
            net_count=0,
            net_rate=0.0,
            mcnemar_p_two_sided=1.0,
            candidate_escapes=0,
            baseline_escapes=0,
            delta_escapes=0,
            delta_escape_rate=0.0,
            tradeoff_regime=TradeoffRegime.TIE,
            hidden_penalty_breakeven_lambda=None,
        )

    cand_bits: list[str] = []
    base_bits: list[str] = []
    both_pass = 0
    both_fail = 0
    for c_item, b_item in zip(candidate, baseline, strict=True):
        if c_item.task_id != b_item.task_id:
            raise ValueError(
                f"Misaligned task_id in paired comparison: {c_item.task_id} != {b_item.task_id}"
            )
        cand_bits.append("1" if c_item.full_pass else "0")
        base_bits.append("1" if b_item.full_pass else "0")
        if c_item.full_pass and b_item.full_pass:
            both_pass += 1
        elif not c_item.full_pass and not b_item.full_pass:
            both_fail += 1

    mc = mcnemar_exact_bits("".join(cand_bits), "".join(base_bits))
    rescues = mc["a1_b0"]
    damage = mc["a0_b1"]
    n = mc["n"]
    cand_ok = rescues + both_pass
    base_ok = damage + both_pass
    net_count = rescues - damage
    assert net_count == cand_ok - base_ok

    cand_esc = sum(1 for x in candidate if x.hidden_escape)
    base_esc = sum(1 for x in baseline if x.hidden_escape)
    delta_esc = cand_esc - base_esc
    regime, breakeven = compute_escape_tradeoff(net_count, delta_esc)

    return PairedCodeStats(
        n=n,
        candidate_full_pass=cand_ok,
        baseline_full_pass=base_ok,
        rescues=rescues,
        damage=damage,
        both_pass=both_pass,
        both_fail=both_fail,
        net_count=net_count,
        net_rate=net_count / n,
        mcnemar_p_two_sided=float(mc["p_two_sided"]),
        candidate_escapes=cand_esc,
        baseline_escapes=base_esc,
        delta_escapes=delta_esc,
        delta_escape_rate=delta_esc / n,
        tradeoff_regime=regime,
        hidden_penalty_breakeven_lambda=breakeven,
    )


def summarize_code_stratum(
    stratum_name: str,
    candidate: Sequence[CodeItemOutcome],
    scratch_baseline: Sequence[CodeItemOutcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> CodeArmMetrics:
    """Aggregate pass/escape/extraction/cost/latency metrics and paired lift on one stratum."""
    n = len(candidate)
    paired = compute_paired_code_stats(candidate, scratch_baseline)
    if n == 0:
        return CodeArmMetrics(
            stratum=stratum_name,
            n=0,
            visible_pass_count=0,
            visible_pass_rate=0.0,
            full_pass_count=0,
            full_pass_rate=0.0,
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
            ast_copy_count=0,
            ast_copy_rate=0.0,
            writer_calls=0,
            gate_calls=0,
            reader_calls=0,
            mean_writer_prompt_tokens=0.0,
            mean_writer_gen_tokens=0.0,
            mean_reader_prompt_tokens=0.0,
            mean_reader_gen_tokens=0.0,
            mean_total_tokens=0.0,
            mean_total_gen_tokens=0.0,
            total_tokens_sum=0,
            total_gen_tokens_sum=0,
            total_writer_seconds=0.0,
            total_gate_seconds=0.0,
            total_reader_seconds=0.0,
            total_wall_clock_seconds=0.0,
            mean_wall_clock_seconds=0.0,
            param_weighted_flops_ratio_vs_scratch=0.0,
            vs_scratch=paired,
        )

    vis_cnt = sum(x.visible_pass for x in candidate)
    full_cnt = sum(x.full_pass for x in candidate)
    esc_cnt = sum(x.hidden_escape for x in candidate)
    unp_cnt = sum(not x.extract_ok for x in candidate)
    syn_cnt = sum(not x.syntax_ok for x in candidate)
    tmo_cnt = sum(x.timed_out for x in candidate)
    trn_cnt = sum(x.truncated for x in candidate)
    cpy_cnt = sum(x.copied_draft_ast for x in candidate)

    w_calls = sum(x.used_writer for x in candidate)
    g_calls = sum(x.used_gate for x in candidate)
    r_calls = sum(x.used_reader for x in candidate)

    wp_sum = sum(x.writer_prompt_tokens for x in candidate)
    wg_sum = sum(x.writer_gen_tokens for x in candidate)
    rp_sum = sum(x.reader_prompt_tokens for x in candidate)
    rg_sum = sum(x.reader_gen_tokens for x in candidate)
    tot_sum = sum(x.total_tokens for x in candidate)
    tot_gen_sum = sum(x.total_gen_tokens for x in candidate)

    w_sec = sum(x.writer_elapsed_seconds for x in candidate)
    g_sec = sum(x.gate_elapsed_seconds for x in candidate)
    r_sec = sum(x.reader_elapsed_seconds for x in candidate)
    wall_sec = w_sec + g_sec + r_sec

    cand_flops = writer_params_b * (wp_sum + wg_sum) + reader_params_b * (rp_sum + rg_sum)
    scratch_flops = reader_params_b * sum(x.reader_total_tokens for x in scratch_baseline)
    flops_ratio = (cand_flops / scratch_flops) if scratch_flops > 0 else 0.0

    return CodeArmMetrics(
        stratum=stratum_name,
        n=n,
        visible_pass_count=vis_cnt,
        visible_pass_rate=vis_cnt / n,
        full_pass_count=full_cnt,
        full_pass_rate=full_cnt / n,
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
        ast_copy_count=cpy_cnt,
        ast_copy_rate=cpy_cnt / n,
        writer_calls=w_calls,
        gate_calls=g_calls,
        reader_calls=r_calls,
        mean_writer_prompt_tokens=wp_sum / n,
        mean_writer_gen_tokens=wg_sum / n,
        mean_reader_prompt_tokens=rp_sum / n,
        mean_reader_gen_tokens=rg_sum / n,
        mean_total_tokens=tot_sum / n,
        mean_total_gen_tokens=tot_gen_sum / n,
        total_tokens_sum=tot_sum,
        total_gen_tokens_sum=tot_gen_sum,
        total_writer_seconds=w_sec,
        total_gate_seconds=g_sec,
        total_reader_seconds=r_sec,
        total_wall_clock_seconds=wall_sec,
        mean_wall_clock_seconds=wall_sec / n,
        param_weighted_flops_ratio_vs_scratch=flops_ratio,
        vs_scratch=paired,
    )


def build_accept_draft_outcomes(items: Sequence[CodeTaskItem]) -> list[CodeItemOutcome]:
    """Ship unselected 1.5B drafts verbatim: 0 reader calls/tokens, charges writer cost."""
    outcomes: list[CodeItemOutcome] = []
    for it in items:
        draft_ast = normalize_ast_code(it.draft_code)
        outcomes.append(
            CodeItemOutcome(
                task_id=it.task_id,
                arm=CodeDelegationArm.ACCEPT_DRAFT,
                draft_bucket=it.draft_bucket,
                draft_visible_status=it.draft_sandbox.visible_status,
                extracted_code=it.draft_code,
                extract_ok=it.draft_extract_ok,
                syntax_ok=check_syntax_ok(it.draft_code),
                visible_pass=it.draft_sandbox.visible_pass,
                full_pass=it.draft_sandbox.full_pass,
                hidden_escape=it.draft_sandbox.hidden_escape,
                timed_out=it.draft_sandbox.timed_out,
                truncated=False,
                copied_draft_ast=(draft_ast is not None),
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


def build_route_draft_self_outcomes(
    items: Sequence[CodeTaskItem],
    scratch_outcomes: Sequence[CodeItemOutcome],
) -> list[CodeItemOutcome]:
    """Construct live prospective `route_draft_self` outcomes with exact writer+gate+reader costs.

    Rule: run unified sandbox visible test on the 1.5B draft;
      - if `visible_pass=True`: return draft verbatim (0 reader tokens/calls).
      - if `visible_pass=False`: invoke `solve_scratch` (charges writer + gate + reader).
    """
    if len(items) != len(scratch_outcomes):
        raise ValueError("items and scratch_outcomes must have equal length")

    routed: list[CodeItemOutcome] = []
    for it, sc in zip(items, scratch_outcomes, strict=True):
        if it.task_id != sc.task_id:
            raise ValueError(f"Misaligned task_id: {it.task_id} != {sc.task_id}")
        if it.draft_sandbox.visible_pass:
            draft_ast = normalize_ast_code(it.draft_code)
            routed.append(
                CodeItemOutcome(
                    task_id=it.task_id,
                    arm=CodeDelegationArm.ROUTE_DRAFT_SELF,
                    draft_bucket=it.draft_bucket,
                    draft_visible_status=it.draft_sandbox.visible_status,
                    extracted_code=it.draft_code,
                    extract_ok=it.draft_extract_ok,
                    syntax_ok=check_syntax_ok(it.draft_code),
                    visible_pass=it.draft_sandbox.visible_pass,
                    full_pass=it.draft_sandbox.full_pass,
                    hidden_escape=it.draft_sandbox.hidden_escape,
                    timed_out=it.draft_sandbox.timed_out,
                    truncated=False,
                    copied_draft_ast=(draft_ast is not None),
                    used_writer=True,
                    used_gate=True,
                    used_reader=False,
                    writer_prompt_tokens=it.writer_prompt_tokens,
                    writer_gen_tokens=it.writer_gen_tokens,
                    reader_prompt_tokens=0,
                    reader_gen_tokens=0,
                    writer_elapsed_seconds=it.writer_elapsed_seconds,
                    gate_elapsed_seconds=it.draft_sandbox.gate_elapsed_seconds,
                    reader_elapsed_seconds=0.0,
                )
            )
        else:
            routed.append(
                CodeItemOutcome(
                    task_id=it.task_id,
                    arm=CodeDelegationArm.ROUTE_DRAFT_SELF,
                    draft_bucket=it.draft_bucket,
                    draft_visible_status=it.draft_sandbox.visible_status,
                    extracted_code=sc.extracted_code,
                    extract_ok=sc.extract_ok,
                    syntax_ok=sc.syntax_ok,
                    visible_pass=sc.visible_pass,
                    full_pass=sc.full_pass,
                    hidden_escape=sc.hidden_escape,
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
                    gate_elapsed_seconds=it.draft_sandbox.gate_elapsed_seconds,
                    reader_elapsed_seconds=sc.reader_elapsed_seconds,
                )
            )
    return routed


def compute_equal_budget_lottery_comparison(
    accept_outcomes: Sequence[CodeItemOutcome],
    scratch_outcomes: Sequence[CodeItemOutcome],
    routed_outcomes: Sequence[CodeItemOutcome],
) -> dict[str, Any]:
    """EXP-063-style equal-call and equal-reader-token random lottery comparison for `route_draft_self`."""
    n = len(routed_outcomes)
    if n == 0:
        return {}
    k = sum(1 for o in routed_outcomes if o.used_reader)
    draft_full = sum(1 for o in accept_outcomes if o.full_pass)
    draft_esc = sum(1 for o in accept_outcomes if o.hidden_escape)
    direct_full = sum(1 for o in scratch_outcomes if o.full_pass)
    direct_esc = sum(1 for o in scratch_outcomes if o.hidden_escape)
    direct_gen = sum(o.reader_gen_tokens for o in scratch_outcomes)
    gate_full = sum(1 for o in routed_outcomes if o.full_pass)
    gate_esc = sum(1 for o in routed_outcomes if o.hidden_escape)
    gate_gen = sum(o.reader_gen_tokens for o in routed_outcomes)

    comparisons: dict[str, Any] = {}
    budgets: list[tuple[str, Fraction]] = [("calls", Fraction(k, n))]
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


def score_reader_arm_completions(
    items: Sequence[CodeTaskItem],
    arm: CodeDelegationArm,
    generations: Sequence[GenerationOutput],
    *,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
) -> list[CodeItemOutcome]:
    """Extract code and evaluate all completions for one reader arm in the unified sandbox."""
    uses_writer = arm is not CodeDelegationArm.SOLVE_SCRATCH
    uses_gate = arm is CodeDelegationArm.DRAFT_CHECKER

    extracted: list[tuple[str, bool]] = [
        extract_python_code(it.fn_sig, it.fn_name, gen.text)
        for it, gen in zip(items, generations, strict=True)
    ]

    def _eval_one(idx: int) -> SandboxResult:
        it = items[idx]
        code, _ = extracted[idx]
        return run_unified_sandbox(
            code,
            setup_code=it.test_setup_code,
            visible_test=it.visible_test,
            hidden_tests=it.hidden_tests,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )

    workers = max(1, sandbox_workers)
    if workers == 1 or len(items) <= 1:
        sbx_results = [_eval_one(i) for i in range(len(items))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            sbx_results = list(pool.map(_eval_one, range(len(items))))

    outcomes: list[CodeItemOutcome] = []
    for it, gen, (code, ext_ok), sbx in zip(
        items, generations, extracted, sbx_results, strict=True
    ):
        draft_ast = normalize_ast_code(it.draft_code)
        cand_ast = normalize_ast_code(code)
        copied_ast = draft_ast is not None and cand_ast is not None and cand_ast == draft_ast
        outcomes.append(
            CodeItemOutcome(
                task_id=it.task_id,
                arm=arm,
                draft_bucket=it.draft_bucket,
                draft_visible_status=it.draft_sandbox.visible_status,
                extracted_code=code,
                extract_ok=ext_ok,
                syntax_ok=check_syntax_ok(code),
                visible_pass=sbx.visible_pass,
                full_pass=sbx.full_pass,
                hidden_escape=sbx.hidden_escape,
                timed_out=sbx.timed_out,
                truncated=gen.truncated,
                copied_draft_ast=copied_ast,
                used_writer=uses_writer,
                used_gate=uses_gate,
                used_reader=True,
                writer_prompt_tokens=it.writer_prompt_tokens if uses_writer else 0,
                writer_gen_tokens=it.writer_gen_tokens if uses_writer else 0,
                reader_prompt_tokens=gen.prompt_tokens,
                reader_gen_tokens=gen.gen_tokens,
                writer_elapsed_seconds=it.writer_elapsed_seconds if uses_writer else 0.0,
                gate_elapsed_seconds=it.draft_sandbox.gate_elapsed_seconds if uses_gate else 0.0,
                reader_elapsed_seconds=gen.elapsed_seconds,
            )
        )
    return outcomes


def evaluate_reader(
    backend: CodeGenBackend,
    items: Sequence[CodeTaskItem],
    *,
    writer_params_b: float,
    max_new_tokens: int = 512,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all 6 arms on `items` for one reader backend and return full structured results."""
    t0 = time.perf_counter()
    arm_outcomes: dict[CodeDelegationArm, list[CodeItemOutcome]] = {}
    arm_outcomes[CodeDelegationArm.ACCEPT_DRAFT] = build_accept_draft_outcomes(items)

    task_ids_hash = hashlib.sha256(
        ",".join(str(it.task_id) for it in items).encode("utf-8")
    ).hexdigest()[:16]
    reader_cache_dir = (
        (cache_dir / f"{_safe_slug(backend.model_id)}_{len(items)}_{task_ids_hash}")
        if cache_dir is not None
        else None
    )
    if reader_cache_dir is not None:
        reader_cache_dir.mkdir(parents=True, exist_ok=True)

    for arm in READER_PROMPT_ARMS:
        prompts = [build_arm_prompt(it.to_prompt_input(), arm) for it in items]
        for pr, it in zip(prompts, items, strict=True):
            assert_no_hidden_leakage(pr, it)

        arm_cache_path = (
            (reader_cache_dir / f"{arm.value}.json") if reader_cache_dir is not None else None
        )
        gens: list[GenerationOutput] | None = None
        if arm_cache_path is not None and arm_cache_path.exists():
            cached_rows = json.loads(arm_cache_path.read_text(encoding="utf-8"))
            if len(cached_rows) == len(items) and [int(r["task_id"]) for r in cached_rows] == [
                it.task_id for it in items
            ]:
                gens = [
                    GenerationOutput(
                        text=str(r["text"]),
                        prompt_tokens=int(r["prompt_tokens"]),
                        gen_tokens=int(r["gen_tokens"]),
                        truncated=bool(r["truncated"]),
                        elapsed_seconds=float(r["elapsed_seconds"]),
                    )
                    for r in cached_rows
                ]

        if gens is None:
            gens = backend.generate(prompts, max_new_tokens=max_new_tokens)
            if arm_cache_path is not None:
                arm_cache_path.write_text(
                    json.dumps(
                        [
                            {"task_id": it.task_id, **asdict(g)}
                            for it, g in zip(items, gens, strict=True)
                        ],
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        arm_outcomes[arm] = score_reader_arm_completions(
            items,
            arm,
            gens,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
        )

    scratch = arm_outcomes[CodeDelegationArm.SOLVE_SCRATCH]
    arm_outcomes[CodeDelegationArm.ROUTE_DRAFT_SELF] = build_route_draft_self_outcomes(
        items, scratch
    )

    strata_masks: dict[str, list[int]] = {
        "all_unselected": list(range(len(items))),
        DraftBucket.VALID.value: [
            i for i, it in enumerate(items) if it.draft_bucket is DraftBucket.VALID
        ],
        DraftBucket.VISIBLE_FAIL.value: [
            i for i, it in enumerate(items) if it.draft_bucket is DraftBucket.VISIBLE_FAIL
        ],
        DraftBucket.HIDDEN_ESCAPE.value: [
            i for i, it in enumerate(items) if it.draft_bucket is DraftBucket.HIDDEN_ESCAPE
        ],
        "visible_pass_drafts": [
            i for i, it in enumerate(items) if it.draft_sandbox.visible_pass
        ],
    }

    arms_summary: dict[str, Any] = {}
    for arm in ORDERED_ARMS:
        outs = arm_outcomes[arm]
        per_stratum = {
            s_name: asdict(
                summarize_code_stratum(
                    s_name,
                    [outs[i] for i in idxs],
                    [scratch[i] for i in idxs],
                    writer_params_b=writer_params_b,
                    reader_params_b=backend.params_b,
                )
            )
            for s_name, idxs in strata_masks.items()
        }
        arms_summary[arm.value] = {
            "strata": per_stratum,
            "full_pass_bits": "".join("1" if o.full_pass else "0" for o in outs),
            "visible_pass_bits": "".join("1" if o.visible_pass else "0" for o in outs),
            "hidden_escape_bits": "".join("1" if o.hidden_escape else "0" for o in outs),
        }

    key_contrasts: dict[str, tuple[CodeDelegationArm, CodeDelegationArm]] = {
        "accept_vs_scratch": (CodeDelegationArm.ACCEPT_DRAFT, CodeDelegationArm.SOLVE_SCRATCH),
        "warning_vs_scratch": (CodeDelegationArm.DRAFT_WARNING, CodeDelegationArm.SOLVE_SCRATCH),
        "checker_vs_scratch": (CodeDelegationArm.DRAFT_CHECKER, CodeDelegationArm.SOLVE_SCRATCH),
        "spec_check_vs_scratch": (
            CodeDelegationArm.DRAFT_SPEC_CHECK,
            CodeDelegationArm.SOLVE_SCRATCH,
        ),
        "route_vs_scratch": (CodeDelegationArm.ROUTE_DRAFT_SELF, CodeDelegationArm.SOLVE_SCRATCH),
        "warning_vs_checker": (CodeDelegationArm.DRAFT_WARNING, CodeDelegationArm.DRAFT_CHECKER),
        "spec_check_vs_checker": (
            CodeDelegationArm.DRAFT_SPEC_CHECK,
            CodeDelegationArm.DRAFT_CHECKER,
        ),
        "spec_check_vs_warning": (
            CodeDelegationArm.DRAFT_SPEC_CHECK,
            CodeDelegationArm.DRAFT_WARNING,
        ),
        "checker_vs_accept": (CodeDelegationArm.DRAFT_CHECKER, CodeDelegationArm.ACCEPT_DRAFT),
        "warning_vs_accept": (CodeDelegationArm.DRAFT_WARNING, CodeDelegationArm.ACCEPT_DRAFT),
        "route_vs_checker": (CodeDelegationArm.ROUTE_DRAFT_SELF, CodeDelegationArm.DRAFT_CHECKER),
        "route_vs_warning": (CodeDelegationArm.ROUTE_DRAFT_SELF, CodeDelegationArm.DRAFT_WARNING),
        "route_vs_accept": (CodeDelegationArm.ROUTE_DRAFT_SELF, CodeDelegationArm.ACCEPT_DRAFT),
    }
    paired_contrasts: dict[str, Any] = {}
    for cname, (arm_a, arm_b) in key_contrasts.items():
        paired_contrasts[cname] = {
            s_name: asdict(
                compute_paired_code_stats(
                    [arm_outcomes[arm_a][i] for i in idxs],
                    [arm_outcomes[arm_b][i] for i in idxs],
                )
            )
            for s_name, idxs in (
                ("all_unselected", strata_masks["all_unselected"]),
                (DraftBucket.VALID.value, strata_masks[DraftBucket.VALID.value]),
                (DraftBucket.VISIBLE_FAIL.value, strata_masks[DraftBucket.VISIBLE_FAIL.value]),
                (DraftBucket.HIDDEN_ESCAPE.value, strata_masks[DraftBucket.HIDDEN_ESCAPE.value]),
                ("visible_pass_drafts", strata_masks["visible_pass_drafts"]),
            )
        }

    lottery_comp = compute_equal_budget_lottery_comparison(
        arm_outcomes[CodeDelegationArm.ACCEPT_DRAFT],
        arm_outcomes[CodeDelegationArm.SOLVE_SCRATCH],
        arm_outcomes[CodeDelegationArm.ROUTE_DRAFT_SELF],
    )

    elapsed = time.perf_counter() - t0
    return {
        "reader_model": backend.model_id,
        "backend": backend.backend_kind.value,
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "max_new_tokens": max_new_tokens,
        "elapsed_seconds": elapsed,
        "arms": arms_summary,
        "paired_contrasts": paired_contrasts,
        "route_vs_equal_budget_lottery": lottery_comp,
    }


def summarize_pool_composition(items: Sequence[CodeTaskItem]) -> dict[str, Any]:
    """Descriptive statistics of the unselected small-model code draft pool."""
    n = len(items)
    n_valid = sum(it.draft_bucket is DraftBucket.VALID for it in items)
    n_vis_fail = sum(it.draft_bucket is DraftBucket.VISIBLE_FAIL for it in items)
    n_hidden_esc = sum(it.draft_bucket is DraftBucket.HIDDEN_ESCAPE for it in items)
    n_vis_pass = n_valid + n_hidden_esc
    n_unparseable = sum(not it.draft_extract_ok for it in items)
    n_syntax_err = sum(not check_syntax_ok(it.draft_code) for it in items)
    n_timeout = sum(it.draft_sandbox.timed_out for it in items)
    return {
        "n": n,
        "valid": n_valid,
        "visible_fail": n_vis_fail,
        "hidden_escape": n_hidden_esc,
        "visible_pass": n_vis_pass,
        "valid_rate": (n_valid / n) if n else 0.0,
        "visible_fail_rate": (n_vis_fail / n) if n else 0.0,
        "hidden_escape_rate": (n_hidden_esc / n) if n else 0.0,
        "escape_share_among_visible_passes": (n_hidden_esc / n_vis_pass) if n_vis_pass else 0.0,
        "draft_unparseable_count": n_unparseable,
        "draft_unparseable_rate": (n_unparseable / n) if n else 0.0,
        "draft_syntax_error_count": n_syntax_err,
        "draft_timeout_count": n_timeout,
        "mean_writer_prompt_tokens": (sum(it.writer_prompt_tokens for it in items) / n) if n else 0.0,
        "mean_writer_gen_tokens": (sum(it.writer_gen_tokens for it in items) / n) if n else 0.0,
        "mean_gate_elapsed_seconds": (
            sum(it.draft_sandbox.gate_elapsed_seconds for it in items) / n
        )
        if n
        else 0.0,
    }


def evaluate_kill_triggers(
    pool_comp: dict[str, Any],
    readers_out: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate preregistered EXP-083 kill/power triggers directly from measured metrics."""
    max_unparseable = float(pool_comp["draft_unparseable_rate"])
    max_unparseable_where = "writer_drafts"
    max_timeout = (
        pool_comp["draft_timeout_count"] / pool_comp["n"] if pool_comp["n"] > 0 else 0.0
    )
    max_scratch_trunc = 0.0

    for reader_id, rdata in readers_out.items():
        for arm in ORDERED_ARMS:
            st_all = rdata["arms"][arm.value]["strata"]["all_unselected"]
            u_rate = float(st_all["unparseable_rate"])
            if u_rate > max_unparseable:
                max_unparseable = u_rate
                max_unparseable_where = f"{reader_id}:{arm.value}"
            t_rate = float(st_all["timeout_rate"])
            if t_rate > max_timeout:
                max_timeout = t_rate
            if arm is CodeDelegationArm.SOLVE_SCRATCH:
                max_scratch_trunc = max(max_scratch_trunc, float(st_all["truncation_rate"]))

    n_hidden_escape = int(pool_comp["hidden_escape"])
    triggers = {
        "unparseable_gt_10pct": max_unparseable > 0.10,
        "underpowered_hidden_escape_lt_10": n_hidden_escape < 10,
        "timeout_gt_10pct": max_timeout > 0.10,
        "scratch_truncation_gt_15pct": max_scratch_trunc > 0.15,
    }
    return {
        "any_triggered": any(triggers.values()),
        "triggers": triggers,
        "observed": {
            "max_unparseable_rate": max_unparseable,
            "max_unparseable_where": max_unparseable_where,
            "n_hidden_escape_drafts": n_hidden_escape,
            "max_timeout_rate": max_timeout,
            "max_scratch_truncation_rate": max_scratch_trunc,
        },
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a compact Markdown report directly from the structured JSON payload."""
    pool = payload["pool_composition"]
    kt = payload["kill_triggers"]
    lines = [
        "# EXP-083 — Live Prospective Code Delegation & Visible-Test PASS-Stamp vs. Warning",
        "",
        f"- Unselected draft pool (`filtered_on_reference=False`): `n={pool['n']}` "
        f"(`valid={pool['valid']}`, `visible_fail={pool['visible_fail']}`, "
        f"`hidden_escape={pool['hidden_escape']}`; escape share among visible passes = "
        f"{pool['escape_share_among_visible_passes']*100:.1f}%; draft unparseable = "
        f"{pool['draft_unparseable_rate']*100:.1f}%).",
        f"- Kill triggers: `any_triggered={kt['any_triggered']}` (`triggers={kt['triggers']}`).",
        "",
    ]
    for reader_id, rdata in payload["readers"].items():
        lines.append(f"## Reader: `{reader_id}` ({rdata['backend']}, {rdata['reader_params_b']}B)")
        lines.append("")
        lines.append(
            "| Arm | All Full-Pass | Hidden Escapes | Valid | Vis-Fail | Hidden-Esc | "
            "Net vs Scratch (R/D, p) | FLOPs vs Scratch | Wall (s) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in ORDERED_ARMS:
            st = rdata["arms"][arm.value]["strata"]
            a = st["all_unselected"]
            v = st[DraftBucket.VALID.value]
            vf = st[DraftBucket.VISIBLE_FAIL.value]
            he = st[DraftBucket.HIDDEN_ESCAPE.value]
            vs = a["vs_scratch"]
            net_str = (
                f"{vs['net_count']:+d} (+{vs['rescues']}/-{vs['damage']}, p={vs['mcnemar_p_two_sided']:.4g})"
            )
            lines.append(
                f"| `{arm.value}` | {a['full_pass_rate']*100:.1f}% ({a['full_pass_count']}/{a['n']}) "
                f"| {a['hidden_escape_rate']*100:.1f}% ({a['hidden_escape_count']}/{a['n']}) "
                f"| {v['full_pass_rate']*100:.1f}% ({v['full_pass_count']}/{v['n']}) "
                f"| {vf['full_pass_rate']*100:.1f}% ({vf['full_pass_count']}/{vf['n']}) "
                f"| {he['full_pass_rate']*100:.1f}% ({he['full_pass_count']}/{he['n']}) "
                f"| {net_str} "
                f"| {a['param_weighted_flops_ratio_vs_scratch']:.2f}x "
                f"| {a['total_wall_clock_seconds']:.2f} |"
            )
        wc_all = rdata["paired_contrasts"]["warning_vs_checker"]["all_unselected"]
        wc_he = rdata["paired_contrasts"]["warning_vs_checker"][DraftBucket.HIDDEN_ESCAPE.value]
        lines.append("")
        lines.append(
            f"- **`draft_warning` vs `draft_checker`:** "
            f"all `{wc_all['net_count']:+d}` (+{wc_all['rescues']}/-{wc_all['damage']}, "
            f"p={wc_all['mcnemar_p_two_sided']:.4g}, Δesc={wc_all['delta_escapes']:+d}); "
            f"`hidden_escape` `{wc_he['net_count']:+d}` (+{wc_he['rescues']}/-{wc_he['damage']}, "
            f"p={wc_he['mcnemar_p_two_sided']:.4g}, Δesc={wc_he['delta_escapes']:+d})."
        )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-083: Live prospective code delegation & visible-test PASS-stamp vs. warning."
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
        help="Small-model writer generating unselected drafts.",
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
        help="Task dataset source (`auto`, `hf_datasets`, `local_json`, `github_jsonl`, `synthetic`).",
    )
    ap.add_argument(
        "--mbpp-config",
        type=str,
        default="sanitized",
        choices=["sanitized", "full"],
        help="MBPP HF dataset config when loading via `datasets`.",
    )
    ap.add_argument(
        "--mbpp-split",
        type=str,
        default="test",
        help="MBPP dataset split (`test`, `train`, `validation`).",
    )
    ap.add_argument(
        "--tasks-path",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL file containing MBPP tasks.",
    )
    ap.add_argument("--n-tasks", type=int, default=DEFAULT_N_TASKS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--writer-max-new-tokens", type=int, default=384)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for deterministic writer draft and reader completion caches.",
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


def run_exp083(args: argparse.Namespace) -> dict[str, Any]:
    """Execute EXP-083 end-to-end and write structured JSON (+ optional Markdown) outputs."""
    t0 = time.perf_counter()
    backend_kind = BackendKind(args.backend)
    task_source = TaskSource(args.task_source)
    reader_ids = [args.model] if args.model is not None else list(args.readers)
    writer_model_id = args.writer_model

    if args.model == "fake" or backend_kind is BackendKind.FAKE:
        backend_kind = BackendKind.FAKE
        writer_model_id = "fake"
        if task_source is TaskSource.AUTO and args.tasks_path is None:
            task_source = TaskSource.SYNTHETIC

    tasks, task_meta = load_code_tasks(
        task_source=task_source,
        n_tasks=args.n_tasks,
        seed=args.seed,
        mbpp_config=args.mbpp_config,
        mbpp_split=args.mbpp_split,
        tasks_path=args.tasks_path,
        cache_dir=args.cache_dir,
        verify_reference=(task_source is not TaskSource.SYNTHETIC),
        sandbox_timeout_s=args.sandbox_timeout,
    )

    items, writer_meta = generate_or_load_unselected_drafts(
        tasks,
        writer_model_id=writer_model_id,
        backend_kind=backend_kind,
        writer_max_new_tokens=args.writer_max_new_tokens,
        sandbox_timeout_s=args.sandbox_timeout,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=args.enforce_eager,
    )

    pool_comp = summarize_pool_composition(items)
    writer_params_b = float(writer_meta["writer_params_b"])

    readers_out: dict[str, Any] = {}
    for reader_id in reader_ids:
        backend = create_code_backend(
            reader_id,
            backend_kind=backend_kind,
            role="reader",
            batch_size=args.batch_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            enforce_eager=args.enforce_eager,
        )
        try:
            readers_out[reader_id] = evaluate_reader(
                backend,
                items,
                writer_params_b=writer_params_b,
                max_new_tokens=args.max_new_tokens,
                sandbox_timeout_s=args.sandbox_timeout,
                sandbox_workers=args.sandbox_workers,
                cache_dir=args.cache_dir,
            )
        finally:
            backend.close()

    kill_triggers = evaluate_kill_triggers(pool_comp, readers_out)
    total_seconds = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "schema_type": "exp083_live_code_delegation",
        "exp_id": "EXP-083",
        "arms": [arm.value for arm in ORDERED_ARMS],
        "task_source": task_meta,
        "writer_source": writer_meta,
        "pool_composition": pool_comp,
        "task_manifest": [
            {
                "task_id": it.task_id,
                "fn_name": it.fn_name,
                "n_hidden_tests": len(it.hidden_tests),
                "draft_bucket": it.draft_bucket.value,
                "draft_visible_pass": it.draft_sandbox.visible_pass,
                "draft_full_pass": it.draft_sandbox.full_pass,
                "draft_hidden_escape": it.draft_sandbox.hidden_escape,
                "draft_extract_ok": it.draft_extract_ok,
                "draft_gate_seconds": it.draft_sandbox.gate_elapsed_seconds,
            }
            for it in items
        ],
        "config": {
            "readers": reader_ids,
            "writer_model": writer_model_id,
            "backend": backend_kind.value,
            "n_tasks": args.n_tasks,
            "seed": args.seed,
            "writer_max_new_tokens": args.writer_max_new_tokens,
            "max_new_tokens": args.max_new_tokens,
            "sandbox_timeout_s": args.sandbox_timeout,
        },
        "readers": readers_out,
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
    payload = run_exp083(args)
    print(render_markdown_report(payload), flush=True)
    print(f"Saved EXP-083 metrics -> {args.output} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
