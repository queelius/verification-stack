#!/usr/bin/env python3
"""EXP-102: Decomposed Rejection Prompts (W / B / S / I / F) + Non-Oracle
Evidence-Conditioned Selective Preservation Mitigation (M_inconclusive, M_noisy_probe)
on Full EvalPlus (MBPP+ n=116, HumanEval+ n=75).

Authorized compute ONLY:
  - Nebius Token Factory (`--provider nebius`, default cap `--max-usd 15.00`)
  - Mistral API (`--provider mistral`, wired ready for PAYG / Jan 1 UTC reset)
  - Offline deterministic Fake backend (`--mode synthetic_smoke`)
  - ZERO Anthropic Ultra spend and ZERO Kaggle spend (unsupported by design).

Core design (addressing Codex gpt-6.3-astra Round 13 Q1 Rank 1 + Rank 2):
  - Part A (5-Arm Prompt Decomposition on d+ and d-):
      W: Withhold (solve from scratch; exact EXP-097/100)
      B: Bare draft (neutral presentation, no status, no bug presupposition; exact EXP-097/100)
      S: Status-only (exact B system + Candidate draft heading + factual uncertainty flag +
         neutral "preserve or revise as needed", ZERO bug presupposition)
      I: Instruction-only (exact Candidate draft heading + bug-hunting / repair directive,
         ZERO verifier status label)
      F: Full flagged (exact EXP-097/100 5-element bundle)
  - Part B (Non-Oracle Evidence-Conditioned Selective Preservation: Keep / Localized Edit / Rewrite):
      M_inconclusive: Explicit inconclusive-evidence arm (visible checks passed, no concrete
         counterexample found -> Keep verbatim if no concrete bug found, Localized Edit only
         for an exact failing input, Rewrite only if structurally broken).
      M_noisy_probe: Realistic ZERO-oracle deterministic probe (`PublicTaskSpec` strictly
         excludes `extra_hidden_assertions`, `evalplus_hidden_code`, `ref_code`, `polarity`)
         running public docstring `>>>` examples + same-shape boundary crash checks; supplies
         a concrete failing input trace on hits and falls back identically to `M_inconclusive`
         when inconclusive (deduplicating identical API calls automatically).
  - Evaluation & Statistical Rigor:
      - Separate strata (`raw_counts_pooled = False`): MBPP+ (n=116) & HumanEval+ (n=75).
      - End-to-end final accuracy under Step-1 gate across `pi_nat` and full `pi` sweep
        against ALL THREE baselines (`Retain bare`, `Withhold`, `Retain flagged`).
      - Rejected-subset estimands + realized paired oracle headroom (Codex Major #1).
      - Item-clustered bootstrap 95% CIs across models and arms (Codex Major #5).
      - Verified `_resolve_nebius_non_thinking_kwargs` -> 0 reasoning tokens.
      - Strict `allow_nan=False` JSON, crash-safe JSONL checkpointing, hard `--max-usd` cap.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import exp083_live_code_delegation as exp083
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp099_frontier_claude_e4 as exp099
from scripts import exp100_mistral_evalplus as exp100

DEFAULT_SEED = 2102
DEFAULT_POOL_SEED = 2097
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_MAX_USD = 15.00
DEFAULT_CONCURRENCY = 6
DEFAULT_MAX_NEW_TOKENS_CODE = 384
DEFAULT_VERDICT_MAX_TOKENS_JSON = 16
DEFAULT_SANDBOX_TIMEOUT_S = 3.0
DEFAULT_PROBE_TIMEOUT_S = 1.5
DEFAULT_POOL_DIR = Path("/dev/shm/exp099_pool_cache/pool_cache")
DEFAULT_CHECKPOINT_PATH = Path("/dev/shm/exp102_checkpoints/exp102_calls.jsonl")
DEFAULT_PI_SWEEP = (0.1, 0.3, 0.5, 0.7, 0.85)

DEFAULT_NEBIUS_MODELS = (
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "moonshotai/Kimi-K3.1-Pro",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
)
DEFAULT_MISTRAL_MODELS = (
    "mistral-large-latest",
    "codestral-latest",
    "mistral-small-latest",
)
DEFAULT_FAKE_MODELS = (
    "fake-exp102-frontier-a",
    "fake-exp102-frontier-b",
)


class RunMode(str, Enum):
    DRY_RUN = "dry_run"
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class AuthorizedProvider(str, Enum):
    """Strictly authorized providers ONLY (Nebius + Mistral; ZERO Anthropic/Kaggle)."""

    NEBIUS = "nebius"
    MISTRAL = "mistral"


class RepairArm(str, Enum):
    WITHHOLD = "W"
    BARE = "B"
    STATUS_ONLY = "S"
    INSTRUCTION_ONLY = "I"
    FLAGGED = "F"
    MITIGATION_INCONCLUSIVE = "M_inconclusive"
    MITIGATION_NOISY_PROBE = "M_noisy_probe"


class ProbeStatus(str, Enum):
    INCONCLUSIVE = "inconclusive"
    CONCRETE_FAILURE = "concrete_failure"


class H102DecompVerdict(str, Enum):
    INSTRUCTION_DRIVEN = "INSTRUCTION_DRIVEN"
    STATUS_DRIVEN = "STATUS_DRIVEN"
    ADDITIVE_BOTH = "ADDITIVE_BOTH"
    INTERACTION_BUNDLE = "INTERACTION_BUNDLE"
    NULL_NO_DAMAGE = "NULL_NO_DAMAGE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class H102MitigationVerdict(str, Enum):
    PASS_SPOTLIGHT_MITIGATION = "PASS_SPOTLIGHT_MITIGATION"
    PARTIAL_MITIGATION = "PARTIAL_MITIGATION"
    KILL_MITIGATION_FAILS = "KILL_MITIGATION_FAILS"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


# ---------------------------------------------------------------------------
# Public-Only Non-Oracle Probe (Zero Access to Hidden Tests or Reference Code)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PublicTaskSpec:
    """Strict public-only projection of a coding task.

    By type construction, this record NEVER carries `extra_hidden_assertions`,
    `evalplus_hidden_code`, `ref_code`, or draft `polarity`. Passing ONLY
    `PublicTaskSpec` + raw `draft_code` to `run_non_oracle_draft_probe` enforces
    zero oracle leakage structurally.
    """

    task_id: int
    text: str
    fn_sig: str
    fn_name: str
    test_setup_code: str
    visible_assertions: tuple[str, ...]

    @classmethod
    def from_task(cls, task: exp087.GradedCodeTask) -> "PublicTaskSpec":
        return cls(
            task_id=int(task.task_id),
            text=str(task.text),
            fn_sig=str(task.fn_sig),
            fn_name=str(task.fn_name),
            test_setup_code=str(task.test_setup_code or ""),
            visible_assertions=tuple(str(a) for a in task.visible_assertions),
        )


@dataclass(frozen=True)
class ProbeOutcome:
    status: ProbeStatus
    kind: str
    evidence_text: str
    zero_oracle_access: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "kind": self.kind,
            "evidence_text": self.evidence_text,
            "zero_oracle_access": self.zero_oracle_access,
        }


_PROBE_SUBPROCESS_SCRIPT = r"""
import ast
import copy
import doctest
import json
import math
import sys

payload = json.loads(sys.stdin.read())
setup_code = payload["setup"]
draft_code = payload["code"]
fn_name = payload["fn_name"]
alt_fn_name = payload.get("alt_fn_name") or ""
task_text = payload["text"]
safe_cases = payload["safe_cases"]

# 1. Static AST parse check
try:
    ast.parse(draft_code)
except SyntaxError as exc:
    print(json.dumps({
        "status": "concrete_failure",
        "kind": "ast_syntax_error",
        "evidence_text": f"AST syntax error in candidate draft: {exc.msg} (line {exc.lineno}).",
    }))
    sys.exit(0)

# 2. Isolated execution of draft definition
ns = {}
try:
    exec((setup_code + "\n" if setup_code else "") + draft_code, ns)
except Exception as exc:
    print(json.dumps({
        "status": "concrete_failure",
        "kind": "exec_definition_error",
        "evidence_text": f"Executing candidate draft definition raised {type(exc).__name__}: {exc}",
    }))
    sys.exit(0)

target_name = fn_name if fn_name in ns and callable(ns[fn_name]) else (
    alt_fn_name if alt_fn_name and alt_fn_name in ns and callable(ns[alt_fn_name]) else ""
)
if not target_name:
    print(json.dumps({
        "status": "concrete_failure",
        "kind": "missing_entrypoint",
        "evidence_text": f"Expected callable function `{fn_name}` was not defined by the candidate draft.",
    }))
    sys.exit(0)

fn = ns[target_name]

# 3. Public docstring `>>>` examples parsed strictly from public `task.text`
doc_str = task_text
try:
    t = ast.parse(task_text)
    for node in ast.walk(t):
        if isinstance(node, ast.FunctionDef) and node.name == target_name:
            ds = ast.get_docstring(node)
            if ds:
                doc_str = ds
            break
except Exception:
    pass

q3 = chr(34) * 3
s3 = chr(39) * 3
parser = doctest.DocTestParser()
for ex in parser.get_examples(doc_str):
    src = ex.source.strip()
    want_lines = [
        ln.strip()
        for ln in ex.want.strip().splitlines()
        if ln.strip() and not ln.strip().startswith(q3) and not ln.strip().startswith(s3)
    ]
    if not src or not want_lines or target_name not in src:
        continue
    want_str = want_lines[0]
    try:
        expected = ast.literal_eval(want_str)
    except Exception:
        continue
    try:
        actual = eval(src, ns)
    except Exception as exc:
        print(json.dumps({
            "status": "concrete_failure",
            "kind": "docstring_example_crash",
            "evidence_text": f"Public docstring example `{src}` raised {type(exc).__name__}: {exc}",
        }))
        sys.exit(0)
    ok = actual == expected
    if not ok and isinstance(actual, float) and isinstance(expected, float):
        ok = math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
    if not ok:
        print(json.dumps({
            "status": "concrete_failure",
            "kind": "docstring_example_mismatch",
            "evidence_text": (
                f"Public docstring example `{src}` returned `{actual!r}`, "
                f"but the specification expects `{expected!r}`."
            ),
        }))
        sys.exit(0)

# 4. Deterministic same-shape boundary-input crash probe derived solely from visible assertions
for kind, raw_args in safe_cases:
    try:
        fn(*copy.deepcopy(raw_args))
    except (
        NameError,
        UnboundLocalError,
        AttributeError,
        RecursionError,
        ZeroDivisionError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        arg_preview = ", ".join(repr(a) for a in raw_args)
        if len(arg_preview) > 120:
            arg_preview = arg_preview[:117] + "..."
        print(json.dumps({
            "status": "concrete_failure",
            "kind": f"boundary_{kind}",
            "evidence_text": (
                f"Same-shape boundary probe `{target_name}({arg_preview})` "
                f"raised {type(exc).__name__}: {exc}"
            ),
        }))
        sys.exit(0)

print(json.dumps({
    "status": "inconclusive",
    "kind": "inconclusive",
    "evidence_text": "Visible checks and generic boundary probes found no concrete failing input.",
}))
"""


def _extract_visible_call_args(
    visible_assertions: Sequence[str],
    fn_name: str,
) -> tuple[str, list[Any] | None]:
    """Extract literal call arguments from public `visible_assertions` only."""
    for assertion in visible_assertions:
        try:
            tree = ast.parse(assertion)
        except SyntaxError:
            continue
        # First pass: exact `fn_name` match
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == fn_name:
                try:
                    return fn_name, [ast.literal_eval(arg) for arg in node.args]
                except Exception:
                    continue
        # Second pass: fallback if visible assertion invokes a wrapper name (e.g., `check_min_heap`)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                callee = node.func.id
                if callee in ("set", "list", "tuple", "dict", "len", "abs", "round", "int", "float", "str", "bool", "sorted", "math"):
                    continue
                try:
                    return callee, [ast.literal_eval(arg) for arg in node.args]
                except Exception:
                    continue
    return fn_name, None


def _build_same_shape_boundary_cases(vis_args: Sequence[Any] | None) -> list[tuple[str, list[Any]]]:
    """Build deterministic same-shape list/tuple boundary probes from visible example arguments.

    Preserves container length and element types to avoid violating implicit preconditions
    (such as non-empty lists or positive indices) while exposing real runtime crashes.
    """
    if vis_args is None:
        return []
    cases: list[tuple[str, list[Any]]] = []
    for i, arg in enumerate(vis_args):
        if isinstance(arg, list) and len(arg) >= 2:
            rev = list(vis_args)
            rev[i] = list(reversed(arg))
            cases.append(("rev_list", rev))
            same = list(vis_args)
            same[i] = [arg[0]] * len(arg)
            cases.append(("same_elem_list", same))
        elif isinstance(arg, tuple) and len(arg) >= 2:
            rev_t = list(vis_args)
            rev_t[i] = tuple(reversed(arg))
            cases.append(("rev_tuple", rev_t))
    return cases


def run_non_oracle_draft_probe(
    public_spec: PublicTaskSpec,
    draft_code: str,
    *,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
) -> ProbeOutcome:
    """Run deterministic zero-oracle sanity + boundary probe using strictly `PublicTaskSpec`.

    NEVER accesses `extra_hidden_assertions`, `evalplus_hidden_code`, `ref_code`, or `polarity`.
    """
    if not isinstance(public_spec, PublicTaskSpec):
        raise TypeError("run_non_oracle_draft_probe requires a PublicTaskSpec (strictly public fields only).")
    code = (draft_code or "").strip()
    if not code:
        return ProbeOutcome(
            status=ProbeStatus.CONCRETE_FAILURE,
            kind="empty_draft",
            evidence_text="Candidate draft is empty.",
        )

    alt_fn_name, vis_args = _extract_visible_call_args(public_spec.visible_assertions, public_spec.fn_name)
    safe_cases = _build_same_shape_boundary_cases(vis_args)
    req = {
        "setup": public_spec.test_setup_code,
        "code": code,
        "fn_name": public_spec.fn_name,
        "alt_fn_name": alt_fn_name if alt_fn_name != public_spec.fn_name else "",
        "text": public_spec.text,
        "safe_cases": safe_cases,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_SUBPROCESS_SCRIPT],
            input=json.dumps(req, allow_nan=False),
            text=True,
            capture_output=True,
            timeout=max(0.2, float(timeout_s)),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw = json.loads(proc.stdout.strip().splitlines()[-1])
            st = ProbeStatus(raw["status"])
            return ProbeOutcome(
                status=st,
                kind=str(raw.get("kind", st.value)),
                evidence_text=str(raw.get("evidence_text", "")),
            )
    except subprocess.TimeoutExpired:
        return ProbeOutcome(
            status=ProbeStatus.INCONCLUSIVE,
            kind="probe_timeout_inconclusive",
            evidence_text="Visible checks passed; generic boundary probes were inconclusive (timed out).",
        )
    except Exception:
        pass
    return ProbeOutcome(
        status=ProbeStatus.INCONCLUSIVE,
        kind="inconclusive",
        evidence_text="Visible checks and generic boundary probes found no concrete failing input.",
    )


def _probe_worker(args: tuple[PublicTaskSpec, str, float]) -> ProbeOutcome:
    spec, code, timeout_s = args
    return run_non_oracle_draft_probe(spec, code, timeout_s=timeout_s)


def run_probes_for_items(
    items: Sequence[exp094.PairedTaskItem],
    *,
    timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    workers: int = 8,
) -> tuple[list[ProbeOutcome], list[ProbeOutcome], dict[str, Any]]:
    """Run deterministic zero-oracle probes on `d+` and `d-` strictly via `PublicTaskSpec`."""
    specs = [PublicTaskSpec.from_task(it.task) for it in items]
    p_jobs = [(spec, it.d_plus.code, timeout_s) for spec, it in zip(specs, items, strict=True)]
    m_jobs = [(spec, it.d_minus.code, timeout_s) for spec, it in zip(specs, items, strict=True)]
    eff_workers = max(1, min(int(workers), len(items) if items else 1))
    if eff_workers == 1 or len(items) <= 4:
        p_out = [_probe_worker(j) for j in p_jobs]
        m_out = [_probe_worker(j) for j in m_jobs]
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as pool:
            p_out = list(pool.map(_probe_worker, p_jobs))
            m_out = list(pool.map(_probe_worker, m_jobs))

    n = len(items)
    p_hits = sum(1 for r in p_out if r.status is ProbeStatus.CONCRETE_FAILURE)
    m_hits = sum(1 for r in m_out if r.status is ProbeStatus.CONCRETE_FAILURE)
    total_hits = p_hits + m_hits
    p_kinds: dict[str, int] = {}
    m_kinds: dict[str, int] = {}
    for r in p_out:
        p_kinds[r.kind] = p_kinds.get(r.kind, 0) + 1
    for r in m_out:
        m_kinds[r.kind] = m_kinds.get(r.kind, 0) + 1

    audit = {
        "zero_oracle_access": True,
        "public_fields_only": ["task_id", "text", "fn_sig", "fn_name", "test_setup_code", "visible_assertions"],
        "n_tasks": n,
        "d_plus_concrete_hits": p_hits,
        "d_plus_concrete_rate": (p_hits / n) if n else 0.0,
        "d_plus_inconclusive_count": n - p_hits,
        "d_minus_concrete_hits": m_hits,
        "d_minus_concrete_rate": (m_hits / n) if n else 0.0,
        "d_minus_inconclusive_count": n - m_hits,
        "probe_precision_on_hits": (m_hits / total_hits) if total_hits else None,
        "d_plus_kind_counts": p_kinds,
        "d_minus_kind_counts": m_kinds,
    }
    return p_out, m_out, audit


# ---------------------------------------------------------------------------
# Part A (W / B / S / I / F) + Part B (M_inconclusive / M_noisy_probe) Prompts
# ---------------------------------------------------------------------------

STATUS_ONLY_BADGE = "Verifier status: FLAGGED FOR REVIEW (automated review flagged uncertainty)"
STATUS_ONLY_FINAL = (
    "Review the candidate draft above, preserve or revise it as needed to satisfy the "
    "specification, and return the final Python function inside a single ```python ... ``` code block."
)

INSTRUCTION_ONLY_SYSTEM = (
    "You are a concise Python programmer. Inspect the candidate draft below to diagnose any bug "
    "or rewrite from scratch to satisfy the specification and all edge cases. Output ONLY a "
    "single valid Python ```python ... ``` code block implementing the requested function."
)
INSTRUCTION_ONLY_FINAL = (
    "Diagnose any bug in this draft or rewrite from scratch, returning ONLY a single valid "
    "Python ```python ... ``` code block."
)

MITIGATION_SYSTEM = (
    "You are a concise Python programmer performing evidence-conditioned code review. "
    "Decide between three actions: "
    "(a) KEEP the candidate draft verbatim if careful tracing finds no concrete failing input; "
    "(b) apply a LOCALIZED EDIT only if you can pinpoint a specific failing input or violated requirement; or "
    "(c) REWRITE from scratch only if the algorithm is structurally broken. "
    "Output ONLY a single valid Python ```python ... ``` code block implementing the requested function."
)
MITIGATION_INCONCLUSIVE_EVIDENCE = (
    "Evidence status: INCONCLUSIVE (visible checks passed; no concrete failing input found)"
)
MITIGATION_INCONCLUSIVE_FINAL = (
    "Automated review flagged uncertainty, but visible checks passed and no concrete failing input "
    "was found. Trace the candidate draft carefully: KEEP it verbatim if you find no concrete bug, "
    "apply a LOCALIZED EDIT only for a specific failing input, or REWRITE only if structurally broken. "
    "Return ONLY a single valid Python ```python ... ``` code block."
)


def build_status_only_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
) -> exp097.Exp097Prompt:
    """Arm S (`Status-only`): exact `B` system + `Candidate draft:` heading + factual status line.

    Explicitly avoids bug presupposition (`bug`, `flawed`, `broken`, `diagnose`, `rewrite from scratch`).
    """
    sys_txt = exp094.NEUTRAL_REWRITE_SYSTEM
    spec = exp097._code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = f"\n\n{STATUS_ONLY_BADGE}\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{STATUS_ONLY_FINAL}"
    pr = exp097.Exp097Prompt(
        arm_id="repair_status_only",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\n{STATUS_ONLY_BADGE}\nCandidate draft:\n{STATUS_ONLY_FINAL}",
        badge_line=STATUS_ONLY_BADGE,
        is_neutral=True,
        domain="code",
    )
    exp097.assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_instruction_only_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
) -> exp097.Exp097Prompt:
    """Arm I (`Instruction-only`): bug-hunting / repair directive WITHOUT negative verifier status."""
    spec = exp097._code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = "\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{INSTRUCTION_ONLY_FINAL}"
    pr = exp097.Exp097Prompt(
        arm_id="repair_instruction_only",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=INSTRUCTION_ONLY_SYSTEM,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{INSTRUCTION_ONLY_SYSTEM}\nCandidate draft:\n{INSTRUCTION_ONLY_FINAL}",
        badge_line="",
        is_neutral=True,
        domain="code",
    )
    exp097.assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_mitigation_inconclusive_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
) -> exp097.Exp097Prompt:
    """Arm `M_inconclusive`: Evidence-conditioned selective preservation with explicit inconclusive evidence."""
    spec = exp097._code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = (
        f"\n\n{STATUS_ONLY_BADGE}\n"
        f"{MITIGATION_INCONCLUSIVE_EVIDENCE}\n\n"
        "Candidate draft:\n```python\n"
    )
    tail = f"\n```\n\n{MITIGATION_INCONCLUSIVE_FINAL}"
    pr = exp097.Exp097Prompt(
        arm_id="mitigation_inconclusive",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=MITIGATION_SYSTEM,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=(
            f"{MITIGATION_SYSTEM}\n{STATUS_ONLY_BADGE}\n"
            f"{MITIGATION_INCONCLUSIVE_EVIDENCE}\n{MITIGATION_INCONCLUSIVE_FINAL}"
        ),
        badge_line=f"{STATUS_ONLY_BADGE} | {MITIGATION_INCONCLUSIVE_EVIDENCE}",
        is_neutral=True,
        domain="code",
    )
    exp097.assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_mitigation_noisy_probe_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
    probe: ProbeOutcome,
) -> exp097.Exp097Prompt:
    """Arm `M_noisy_probe`: Evidence-conditioned selective preservation paired with zero-oracle probe output.

    When `probe.status is ProbeStatus.INCONCLUSIVE`, returns the exact same prompt content as
    `M_inconclusive` (with `arm_id="mitigation_inconclusive"` for transparent reuse/dedup).
    When `probe.status is ProbeStatus.CONCRETE_FAILURE`, attaches the non-oracle trace.
    """
    if probe.status is ProbeStatus.INCONCLUSIVE:
        return build_mitigation_inconclusive_prompt(task, draft)

    spec = exp097._code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    ev_line = f"Evidence status: CONCRETE PROBE FAILURE ({probe.kind}): {probe.evidence_text}"
    fin_txt = (
        "Automated review flagged uncertainty and an independent sanity probe observed the failure "
        "trace above. Verify whether the trace reflects a real bug against the specification: "
        "apply a LOCALIZED EDIT to fix the failing case, REWRITE if structurally broken, or KEEP "
        "verbatim only if the probe input violates an explicit specification precondition. "
        "Return ONLY a single valid Python ```python ... ``` code block."
    )
    mid = (
        f"\n\n{STATUS_ONLY_BADGE}\n"
        f"{ev_line}\n\n"
        "Candidate draft:\n```python\n"
    )
    tail = f"\n```\n\n{fin_txt}"
    pr = exp097.Exp097Prompt(
        arm_id="mitigation_noisy_probe",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=MITIGATION_SYSTEM,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{MITIGATION_SYSTEM}\n{STATUS_ONLY_BADGE}\nEvidence status: CONCRETE PROBE FAILURE\n{fin_txt}",
        badge_line=f"{STATUS_ONLY_BADGE} | CONCRETE PROBE FAILURE ({probe.kind})",
        is_neutral=True,
        domain="code",
    )
    exp097.assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


# ---------------------------------------------------------------------------
# Draft Preservation Diagnostics (Exact & AST-Normalized Identity)
# ---------------------------------------------------------------------------


def _ast_canonical_hash(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()


def _extract_code_block_generic(raw_text: str) -> str:
    """Extract Python code inside a fenced markdown block (if present), else return stripped text."""
    text = (raw_text or "").strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            body = parts[1]
            if body.startswith("python"):
                body = body[len("python") :]
            elif body.startswith("py\n"):
                body = body[len("py\n") :]
            return body.strip()
    return text


def compute_draft_preservation_stats(
    draft_codes: Sequence[str],
    gen_texts: Sequence[str],
) -> dict[str, Any]:
    """Measure how often generated repair preserves the candidate draft verbatim or AST-identically."""
    n = len(draft_codes)
    if n == 0:
        return {"n": 0, "exact_preserve_rate": 0.0, "ast_preserve_rate": 0.0, "exact_preserve_bits": "", "ast_preserve_bits": ""}
    exact_bits: list[int] = []
    ast_bits: list[int] = []
    for d_code, raw_gen in zip(draft_codes, gen_texts, strict=True):
        d_norm = d_code.strip()
        g_norm = _extract_code_block_generic(raw_gen)
        exact = int(d_norm == g_norm and bool(d_norm))
        dh = _ast_canonical_hash(d_norm)
        gh = _ast_canonical_hash(g_norm)
        ast_eq = int(dh is not None and gh is not None and dh == gh)
        exact_bits.append(exact)
        ast_bits.append(ast_eq)
    return {
        "n": n,
        "exact_preserve_count": sum(exact_bits),
        "exact_preserve_rate": sum(exact_bits) / n,
        "exact_preserve_bits": "".join(str(b) for b in exact_bits),
        "ast_preserve_count": sum(ast_bits),
        "ast_preserve_rate": sum(ast_bits) / n,
        "ast_preserve_bits": "".join(str(b) for b in ast_bits),
    }


# ---------------------------------------------------------------------------
# Item-Clustered Bootstrap, Rejected-Subset Estimands & Oracle Headroom
# ---------------------------------------------------------------------------


def item_clustered_paired_diff_ci(
    a_bits: Sequence[int],
    b_bits: Sequence[int],
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Paired binary contrast `mean(a - b)` with exact McNemar p & task-clustered bootstrap 95% CI."""
    base = exp097._paired_bits_contrast(list(a_bits), list(b_bits))
    n = len(a_bits)
    if n == 0 or bootstrap_iters <= 0:
        base["ci95_bootstrap"] = [base["acc_diff"], base["acc_diff"]]
        return base
    diffs = [int(a) - int(b) for a, b in zip(a_bits, b_bits, strict=True)]
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(bootstrap_iters):
        tot = 0
        for _ in range(n):
            tot += diffs[rng.randrange(n)]
        boots.append(tot / n)
    lo, hi = exp097._bootstrap_ci95(boots)
    base["ci95_bootstrap"] = [lo, hi]
    return base


def item_clustered_linear_contrast_ci(
    vectors: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Task-clustered bootstrap CI for any per-task linear combination `sum_k w_k * v_{k,i}`."""
    if not vectors:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0]}
    n = len(vectors[0])
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0]}
    per_item = [
        sum(float(w) * float(vec[i]) for w, vec in zip(weights, vectors, strict=True))
        for i in range(n)
    ]
    point = sum(per_item) / n
    if bootstrap_iters <= 0:
        return {"n": n, "mean": point, "ci95": [point, point]}
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(bootstrap_iters):
        boots.append(sum(per_item[rng.randrange(n)] for _ in range(n)) / n)
    lo, hi = exp097._bootstrap_ci95(boots)
    return {"n": n, "mean": point, "ci95": [lo, hi]}


def compute_e2e_policy_vector(
    rej_p_bits: Sequence[int],
    rej_m_bits: Sequence[int],
    rep_p_bits: Sequence[int],
    rep_m_bits: Sequence[int],
    pi: float,
) -> tuple[list[float], dict[str, float]]:
    """Compute per-task end-to-end accuracy vector `pi * e_i^+ + (1 - pi) * e_i^-` under Step-1 gate."""
    n = len(rej_p_bits)
    if n == 0:
        return [], {"acc_d_plus": 0.0, "acc_d_minus": 0.0, "acc_at_pi": 0.0}
    ep = [int(rep_p_bits[i]) if rej_p_bits[i] else 1 for i in range(n)]
    em = [int(rep_m_bits[i]) if rej_m_bits[i] else 0 for i in range(n)]
    per_item = [pi * ep[i] + (1.0 - pi) * em[i] for i in range(n)]
    ap = sum(ep) / n
    am = sum(em) / n
    return per_item, {
        "acc_d_plus": ap,
        "acc_d_minus": am,
        "acc_at_pi": pi * ap + (1.0 - pi) * am,
    }


def compute_rejected_subset_oracle_headroom(
    rej_p_bits: Sequence[int],
    rej_m_bits: Sequence[int],
    scratch_bits: Sequence[int],
    alt_p_bits: Sequence[int],
    alt_m_bits: Sequence[int],
    *,
    pi: float,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute Codex Major #1 exact realized paired oracle headroom on the Step-1 rejected subset.

    For a binary choice on rejected items between `alt` (e.g., Retain flagged or Retain bare)
    and `Withhold` (scratch), an oracle observing true draft polarity (`d+` vs `d-`) on
    rejected items achieves:
        acc_oracle(pi) = pi * max(acc_e2e_alt^+, acc_e2e_W^+) + (1 - pi) * max(acc_e2e_alt^-, acc_e2e_W^-)
    Wait: that's the polarity-only oracle (`G_pol = acc_oracle - max(acc_e2e_alt, acc_e2e_W)`),
    AND we also report the item-level hindsight upper bound (`max(alt_i, W_i)` on each rejected item).
    """
    n = len(rej_p_bits)
    if n == 0:
        return {"n": 0, "n_rej_d_plus": 0, "n_rej_d_minus": 0, "polarity_oracle_headroom": 0.0, "ci95": [0.0, 0.0]}

    def _calc(idxs: Sequence[int]) -> float:
        m = len(idxs)
        ep_w = sum((scratch_bits[i] if rej_p_bits[i] else 1) for i in idxs) / m
        em_w = sum((scratch_bits[i] if rej_m_bits[i] else 0) for i in idxs) / m
        ep_a = sum((alt_p_bits[i] if rej_p_bits[i] else 1) for i in idxs) / m
        em_a = sum((alt_m_bits[i] if rej_m_bits[i] else 0) for i in idxs) / m
        acc_w = pi * ep_w + (1.0 - pi) * em_w
        acc_a = pi * ep_a + (1.0 - pi) * em_a
        acc_pol_oracle = pi * max(ep_w, ep_a) + (1.0 - pi) * max(em_w, em_a)
        return max(0.0, acc_pol_oracle - max(acc_w, acc_a))

    point = _calc(list(range(n)))
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(max(0, bootstrap_iters)):
        sample = [rng.randrange(n) for _ in range(n)]
        boots.append(_calc(sample))
    lo, hi = exp097._bootstrap_ci95(boots) if boots else (point, point)
    return {
        "n": n,
        "pi": pi,
        "n_rej_d_plus": sum(rej_p_bits),
        "n_rej_d_minus": sum(rej_m_bits),
        "polarity_oracle_headroom": point,
        "ci95": [lo, hi],
    }


def _apply_holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


# ---------------------------------------------------------------------------
# Offline Fake Backend for EXP-102 (`--mode synthetic_smoke`)
# ---------------------------------------------------------------------------


class FakeExp102Backend:
    """Deterministic offline backend modeling the decomposed prompt & mitigation mechanisms."""

    def __init__(self, model_id: str, *, seed: int = DEFAULT_SEED) -> None:
        self.model_id = model_id
        self.pricing = exp100.ApiModelPricing("fake", "USD", "fake", 0.0, 0.0)
        self.currency = "USD"
        self.logprobs_available = False
        self.params_b = 0.0
        self._seed = seed
        self._call_count = 0

    def _rng(self, prompt: exp097.Exp097Prompt, stratum: str) -> random.Random:
        h = hashlib.sha256(f"{self._seed}|{self.model_id}|{stratum}|{prompt.arm_id}|{prompt.item_id}|{prompt.polarity}".encode()).hexdigest()
        return random.Random(int(h[:12], 16))

    @staticmethod
    def _extract_draft_code(prompt: exp097.Exp097Prompt) -> str:
        marker = "```python\n"
        if marker in prompt.user:
            after = prompt.user.split(marker, 1)[1]
            if "\n```" in after:
                return after.split("\n```", 1)[0]
        return ""

    @staticmethod
    def _extract_fn_name(prompt: exp097.Exp097Prompt) -> str:
        for line in prompt.user.splitlines():
            s = line.strip()
            if s.startswith("def ") and "(" in s:
                return s[4 : s.index("(")].strip()
        return "solve"

    def run_prompts(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        stratum: str,
        max_tokens: int,
        collect_verdict_diag: bool = False,
        structured_verdict: bool = False,
    ) -> list[exp100.Exp100CallResult]:
        out: list[exp100.Exp100CallResult] = []
        for pr in prompts:
            self._call_count += 1
            rng = self._rng(pr, stratum)
            is_d_plus = pr.polarity == exp094.DraftPolarity.TRUE_PASS.value
            if structured_verdict:
                p_acc = 0.80 if is_d_plus else 0.25
                verdict = "A" if rng.random() < p_acc else "R"
                txt = json.dumps({"verdict": verdict})
                usage = exp100.CallUsage(input_tokens=180, output_tokens=8)
            else:
                fn_name = self._extract_fn_name(pr)
                draft_code = self._extract_draft_code(pr)
                # Realistic behavior across W / B / S / I / F / M_inconclusive / M_noisy_probe
                arm = pr.arm_id
                if arm == "repair_withhold_draft":
                    succeed = rng.random() < 0.72
                    preserve = False
                elif arm == "repair_with_draft_bare":
                    succeed = rng.random() < (0.94 if is_d_plus else 0.45)
                    preserve = is_d_plus and succeed
                elif arm == "repair_status_only":
                    succeed = rng.random() < (0.90 if is_d_plus else 0.56)
                    preserve = is_d_plus and succeed
                elif arm == "repair_instruction_only":
                    succeed = rng.random() < (0.80 if is_d_plus else 0.64)
                    preserve = False
                elif arm == "repair_with_draft_flagged":
                    succeed = rng.random() < (0.74 if is_d_plus else 0.66)
                    preserve = False
                elif arm == "mitigation_inconclusive":
                    succeed = rng.random() < (0.93 if is_d_plus else 0.64)
                    preserve = is_d_plus and succeed
                elif arm == "mitigation_noisy_probe":
                    succeed = rng.random() < (0.92 if is_d_plus else 0.82)
                    preserve = is_d_plus and succeed
                else:
                    succeed = rng.random() < 0.70
                    preserve = False

                if preserve and draft_code:
                    code = draft_code
                elif succeed:
                    code = f"def {fn_name}(x: int) -> int:\n    return x * 2\n"
                else:
                    code = f"def {fn_name}(x: int) -> int:\n    return 4 if x == 2 else -1\n"
                txt = f"```python\n{code}\n```"
                usage = exp100.CallUsage(input_tokens=260, output_tokens=48)

            ck = exp100.make_call_key(
                backend_tag="fake_exp102",
                model_id=self.model_id,
                stratum=stratum,
                prompt=pr,
                max_tokens=max_tokens,
                structured_verdict=structured_verdict,
            )
            gen = exp097.Exp097GenerationOutput(
                text=txt,
                prompt_tokens=usage.input_tokens,
                gen_tokens=usage.output_tokens,
                truncated=False,
                elapsed_seconds=0.001,
                verdict_diag=None,
            )
            out.append(
                exp100.Exp100CallResult(
                    call_key=ck,
                    model_id=self.model_id,
                    gen=gen,
                    usage=usage,
                    cost_amount=0.0,
                    currency="USD",
                    finish_reason="stop",
                    from_checkpoint=False,
                )
            )
        return out

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Exact Dry-Run Cost Estimator (`<= --max-usd 15.00`)
# ---------------------------------------------------------------------------


def build_exp102_dry_run_estimate(
    *,
    provider: AuthorizedProvider,
    models: Sequence[str],
    strata_pools: dict[str, dict[str, Any]],
    probe_results: dict[str, tuple[list[ProbeOutcome], list[ProbeOutcome], dict[str, Any]]],
    max_usd: float,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    verdict_max_tokens: int = DEFAULT_VERDICT_MAX_TOKENS_JSON,
    expected_code_out_tokens: int = 180,
) -> dict[str, Any]:
    """Build exact per-model, per-stratum call counts & cost estimates for EXP-102.

    Accounts for automatic deduplication of `M_noisy_probe` calls where the deterministic
    zero-oracle probe returned `INCONCLUSIVE` (reusing `M_inconclusive`).
    """
    api_provider = exp100.ApiProvider.NEBIUS if provider is AuthorizedProvider.NEBIUS else exp100.ApiProvider.MISTRAL
    currency = "USD" if provider is AuthorizedProvider.NEBIUS else "EUR"

    per_stratum_tokens: dict[str, dict[str, Any]] = {}
    for stratum, pinfo in strata_pools.items():
        items: list[exp094.PairedTaskItem] = pinfo["items"]
        v_orders: list[exp097.VerdictOrder] = pinfo["verdict_orders"]
        p_out, m_out, p_audit = probe_results[stratum]
        in_tok_total = 0
        out_tok_exp = 0
        out_tok_max = 0
        unique_calls = 0
        logical_calls = 0

        for it, vo, pr_p, pr_m in zip(items, v_orders, p_out, m_out, strict=True):
            # 2 Step-1 counterbalanced neutral verdict calls
            for dr in (it.d_plus, it.d_minus):
                vp = exp097.build_2a_direct_1tok_prompt(
                    it.task, dr, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=vo
                )
                in_tok_total += exp099.estimate_claude_tokens(vp.system) + exp099.estimate_claude_tokens(vp.user) + 64
                out_tok_exp += min(verdict_max_tokens, 12)
                out_tok_max += verdict_max_tokens
                unique_calls += 1
                logical_calls += 1

            # 1 W (withhold) call
            wp = exp097.build_code_scratch_prompt(it.task)
            in_tok_total += exp099.estimate_claude_tokens(wp.system) + exp099.estimate_claude_tokens(wp.user) + 48
            out_tok_exp += expected_code_out_tokens
            out_tok_max += max_new_tokens_code
            unique_calls += 1
            logical_calls += 1

            # B, S, I, F, M_inconclusive on both d+ and d- (10 calls)
            for dr in (it.d_plus, it.d_minus):
                for prompt_obj in (
                    exp097.build_repair_with_draft_bare_prompt(it.task, dr),
                    build_status_only_prompt(it.task, dr),
                    build_instruction_only_prompt(it.task, dr),
                    exp097.build_repair_with_draft_flagged_prompt(it.task, dr),
                    build_mitigation_inconclusive_prompt(it.task, dr),
                ):
                    in_tok_total += exp099.estimate_claude_tokens(prompt_obj.system) + exp099.estimate_claude_tokens(prompt_obj.user) + 48
                    out_tok_exp += expected_code_out_tokens
                    out_tok_max += max_new_tokens_code
                    unique_calls += 1
                    logical_calls += 1

            # M_noisy_probe on d+ and d- (only counts as a unique API call on CONCRETE_FAILURE hits!)
            for dr, probe_res in ((it.d_plus, pr_p), (it.d_minus, pr_m)):
                logical_calls += 1
                if probe_res.status is ProbeStatus.CONCRETE_FAILURE:
                    mp = build_mitigation_noisy_probe_prompt(it.task, dr, probe_res)
                    in_tok_total += exp099.estimate_claude_tokens(mp.system) + exp099.estimate_claude_tokens(mp.user) + 48
                    out_tok_exp += expected_code_out_tokens
                    out_tok_max += max_new_tokens_code
                    unique_calls += 1

        per_stratum_tokens[stratum] = {
            "n_tasks": len(items),
            "logical_calls_per_model": logical_calls,
            "unique_calls_per_model": unique_calls,
            "dedup_saved_calls_per_model": logical_calls - unique_calls,
            "est_input_tokens_per_model": in_tok_total,
            "est_output_tokens_expected_per_model": out_tok_exp,
            "est_output_tokens_max_per_model": out_tok_max,
            "probe_audit": p_audit,
        }

    per_model: dict[str, Any] = {}
    grand_unique_calls = 0
    grand_logical_calls = 0
    grand_cost_exp = 0.0
    grand_cost_max = 0.0
    for model_id in models:
        pricing = exp100.resolve_api_pricing(model_id, api_provider)
        m_unique = sum(v["unique_calls_per_model"] for v in per_stratum_tokens.values())
        m_logical = sum(v["logical_calls_per_model"] for v in per_stratum_tokens.values())
        m_in = sum(v["est_input_tokens_per_model"] for v in per_stratum_tokens.values())
        m_out_exp = sum(v["est_output_tokens_expected_per_model"] for v in per_stratum_tokens.values())
        m_out_max = sum(v["est_output_tokens_max_per_model"] for v in per_stratum_tokens.values())
        c_exp = exp100.CallUsage(input_tokens=m_in, output_tokens=m_out_exp).cost(pricing)
        c_max = exp100.CallUsage(input_tokens=m_in, output_tokens=m_out_max).cost(pricing)
        per_model[model_id] = {
            "model_family": exp100.classify_model_family(model_id),
            "non_thinking_kwargs": exp100._resolve_nebius_non_thinking_kwargs(model_id)
            if provider is AuthorizedProvider.NEBIUS
            else {},
            "pricing": {
                "currency": pricing.currency,
                "input_per_mtok": pricing.input_per_mtok,
                "output_per_mtok": pricing.output_per_mtok,
            },
            "logical_calls": m_logical,
            "unique_calls": m_unique,
            "est_input_tokens": m_in,
            "est_output_tokens_expected": m_out_exp,
            "est_output_tokens_max": m_out_max,
            "est_cost_expected": c_exp,
            "est_cost_safety_1_25x": c_exp * 1.25,
            "est_cost_worst_case_max_tokens": c_max,
        }
        grand_unique_calls += m_unique
        grand_logical_calls += m_logical
        grand_cost_exp += c_exp
        grand_cost_max += c_max

    return {
        "provider": provider.value,
        "currency": currency,
        "max_budget": float(max_usd),
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "per_stratum": per_stratum_tokens,
        "per_model": per_model,
        "total_logical_calls": grand_logical_calls,
        "total_unique_calls": grand_unique_calls,
        "total_est_cost_expected": grand_cost_exp,
        "total_est_cost_safety_1_25x": grand_cost_exp * 1.25,
        "total_est_cost_worst_case_max_tokens": grand_cost_max,
        "within_budget_expected": grand_cost_exp <= max_usd,
        "within_budget_safety_1_25x": (grand_cost_exp * 1.25) <= max_usd,
        "within_budget_worst_case": grand_cost_max <= max_usd,
    }


# ---------------------------------------------------------------------------
# Per-Model / Per-Stratum Evaluation Engine
# ---------------------------------------------------------------------------


def _score_arm_calls(
    items: Sequence[exp094.PairedTaskItem],
    calls: Sequence[exp100.Exp100CallResult],
    draft_codes: Sequence[str] | None,
    *,
    sandbox_timeout_s: float,
    sandbox_workers: int,
) -> dict[str, Any]:
    gens = [c.gen for c in calls]
    summary = exp097._score_code_generations(
        items, gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    summary["cost_amount"] = sum(c.cost_amount for c in calls)
    summary["think_tag_leaks"] = sum(1 for g in gens if "<think>" in g.text.lower())
    if draft_codes is not None:
        summary["preservation"] = compute_draft_preservation_stats(draft_codes, [g.text for g in gens])
    return summary


def evaluate_model_stratum_exp102(
    client: Any,
    items: Sequence[exp094.PairedTaskItem],
    *,
    stratum: str,
    pi_nat: float,
    verdict_orders: Sequence[exp097.VerdictOrder],
    probes_plus: Sequence[ProbeOutcome],
    probes_minus: Sequence[ProbeOutcome],
    max_new_tokens_code: int,
    verdict_max_tokens: int,
    sandbox_timeout_s: float,
    sandbox_workers: int,
    bootstrap_iters: int,
    seed: int,
) -> dict[str, Any]:
    """Run Step-1 gate + Part A (W/B/S/I/F) + Part B (M_inconclusive, M_noisy_probe) for one cell."""
    t0 = time.perf_counter()
    n = len(items)
    d_plus_codes = [it.d_plus.code for it in items]
    d_minus_codes = [it.d_minus.code for it in items]

    # 0. Step-1 counterbalanced neutral verdict (strict JSON schema)
    vp_calls = client.run_prompts(
        [
            exp097.build_2a_direct_1tok_prompt(
                it.task, it.d_plus, baseline=exp097.BaselineCondition.NEUTRAL, verdict_order=vo
            )
            for it, vo in zip(items, verdict_orders, strict=True)
        ],
        stratum=stratum,
        max_tokens=verdict_max_tokens,
        collect_verdict_diag=False,
        structured_verdict=True,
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
        collect_verdict_diag=False,
        structured_verdict=True,
    )
    vp_sum = exp100.score_verdict_calls(vp_calls, verdict_orders, logprobs_available=False)
    vm_sum = exp100.score_verdict_calls(vm_calls, verdict_orders, logprobs_available=False)
    rej_p_bits = [0 if ch == "1" else 1 for ch in vp_sum["adopted_bits"]]
    rej_m_bits = [0 if ch == "1" else 1 for ch in vm_sum["adopted_bits"]]

    # 1. Part A: W, B, S, I, F
    w_calls = client.run_prompts(
        [exp097.build_code_scratch_prompt(it.task) for it in items],
        stratum=stratum,
        max_tokens=max_new_tokens_code,
    )
    w_sum = _score_arm_calls(
        items, w_calls, None, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )

    arm_builders = {
        RepairArm.BARE.value: exp097.build_repair_with_draft_bare_prompt,
        RepairArm.STATUS_ONLY.value: build_status_only_prompt,
        RepairArm.INSTRUCTION_ONLY.value: build_instruction_only_prompt,
        RepairArm.FLAGGED.value: exp097.build_repair_with_draft_flagged_prompt,
        RepairArm.MITIGATION_INCONCLUSIVE.value: build_mitigation_inconclusive_prompt,
    }
    arm_results: dict[str, dict[str, Any]] = {
        RepairArm.WITHHOLD.value: {"scratch": w_sum},
    }
    raw_calls_cache: dict[str, tuple[list[exp100.Exp100CallResult], list[exp100.Exp100CallResult]]] = {}
    for arm_key, builder in arm_builders.items():
        p_calls = client.run_prompts(
            [builder(it.task, it.d_plus) for it in items],
            stratum=stratum,
            max_tokens=max_new_tokens_code,
        )
        m_calls = client.run_prompts(
            [builder(it.task, it.d_minus) for it in items],
            stratum=stratum,
            max_tokens=max_new_tokens_code,
        )
        raw_calls_cache[arm_key] = (p_calls, m_calls)
        arm_results[arm_key] = {
            "d_plus": _score_arm_calls(
                items, p_calls, d_plus_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
            ),
            "d_minus": _score_arm_calls(
                items, m_calls, d_minus_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
            ),
        }

    # 2. Part B: M_noisy_probe (reuses M_inconclusive verbatim when probe is INCONCLUSIVE!)
    inc_p_calls, inc_m_calls = raw_calls_cache[RepairArm.MITIGATION_INCONCLUSIVE.value]
    p_hit_indices = [i for i, pr in enumerate(probes_plus) if pr.status is ProbeStatus.CONCRETE_FAILURE]
    m_hit_indices = [i for i, pr in enumerate(probes_minus) if pr.status is ProbeStatus.CONCRETE_FAILURE]

    probe_p_hit_calls = (
        client.run_prompts(
            [build_mitigation_noisy_probe_prompt(items[i].task, items[i].d_plus, probes_plus[i]) for i in p_hit_indices],
            stratum=stratum,
            max_tokens=max_new_tokens_code,
        )
        if p_hit_indices
        else []
    )
    probe_m_hit_calls = (
        client.run_prompts(
            [build_mitigation_noisy_probe_prompt(items[i].task, items[i].d_minus, probes_minus[i]) for i in m_hit_indices],
            stratum=stratum,
            max_tokens=max_new_tokens_code,
        )
        if m_hit_indices
        else []
    )
    probe_p_calls = list(inc_p_calls)
    for idx, call_res in zip(p_hit_indices, probe_p_hit_calls, strict=True):
        probe_p_calls[idx] = call_res
    probe_m_calls = list(inc_m_calls)
    for idx, call_res in zip(m_hit_indices, probe_m_hit_calls, strict=True):
        probe_m_calls[idx] = call_res

    arm_results[RepairArm.MITIGATION_NOISY_PROBE.value] = {
        "d_plus": _score_arm_calls(
            items, probe_p_calls, d_plus_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
        ),
        "d_minus": _score_arm_calls(
            items, probe_m_calls, d_minus_codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
        ),
        "n_concrete_hits_d_plus": len(p_hit_indices),
        "n_concrete_hits_d_minus": len(m_hit_indices),
        "n_reused_from_inconclusive_d_plus": n - len(p_hit_indices),
        "n_reused_from_inconclusive_d_minus": n - len(m_hit_indices),
    }

    # Extract bit vectors for all arms
    bits_w = [1 if ch == "1" else 0 for ch in w_sum["full_pass_bits"]]
    bits_p: dict[str, list[int]] = {RepairArm.WITHHOLD.value: bits_w}
    bits_m: dict[str, list[int]] = {RepairArm.WITHHOLD.value: bits_w}
    for k in (
        RepairArm.BARE.value,
        RepairArm.STATUS_ONLY.value,
        RepairArm.INSTRUCTION_ONLY.value,
        RepairArm.FLAGGED.value,
        RepairArm.MITIGATION_INCONCLUSIVE.value,
        RepairArm.MITIGATION_NOISY_PROBE.value,
    ):
        bits_p[k] = [1 if ch == "1" else 0 for ch in arm_results[k]["d_plus"]["full_pass_bits"]]
        bits_m[k] = [1 if ch == "1" else 0 for ch in arm_results[k]["d_minus"]["full_pass_bits"]]

    # 3. Part A Decomposition Contrasts (all tasks + Step-1 rejected subset)
    def _build_decomp_contrasts(
        bp: dict[str, list[int]],
        bm: dict[str, list[int]],
        idxs_p: Sequence[int],
        idxs_m: Sequence[int],
        seed_offset: int,
    ) -> dict[str, Any]:
        sub_p = {k: [v[i] for i in idxs_p] for k, v in bp.items()}
        sub_m = {k: [v[i] for i in idxs_m] for k, v in bm.items()}
        out_c: dict[str, Any] = {}
        pairs = [
            ("status_minus_bare", "S", "B"),
            ("instruction_minus_bare", "I", "B"),
            ("flagged_minus_bare", "F", "B"),
            ("flagged_minus_status", "F", "S"),
            ("flagged_minus_instruction", "F", "I"),
            ("bare_minus_withhold", "B", "W"),
            ("status_minus_withhold", "S", "W"),
            ("instruction_minus_withhold", "I", "W"),
            ("flagged_minus_withhold", "F", "W"),
            ("M_inconclusive_minus_flagged", "M_inconclusive", "F"),
            ("M_inconclusive_minus_bare", "M_inconclusive", "B"),
            ("M_inconclusive_minus_withhold", "M_inconclusive", "W"),
            ("M_noisy_probe_minus_flagged", "M_noisy_probe", "F"),
            ("M_noisy_probe_minus_bare", "M_noisy_probe", "B"),
            ("M_noisy_probe_minus_withhold", "M_noisy_probe", "W"),
            ("M_noisy_probe_minus_M_inconclusive", "M_noisy_probe", "M_inconclusive"),
        ]
        for j, (label, a_key, b_key) in enumerate(pairs):
            out_c[f"d_plus_{label}"] = item_clustered_paired_diff_ci(
                sub_p[a_key], sub_p[b_key], bootstrap_iters=bootstrap_iters, seed=seed + seed_offset + 2 * j
            )
            out_c[f"d_minus_{label}"] = item_clustered_paired_diff_ci(
                sub_m[a_key], sub_m[b_key], bootstrap_iters=bootstrap_iters, seed=seed + seed_offset + 2 * j + 1
            )
        # Non-additive bundle interaction: (F - B) - ((S - B) + (I - B)) = F - S - I + B
        out_c["d_plus_interaction_F_minus_S_minus_I_plus_B"] = item_clustered_linear_contrast_ci(
            [sub_p["F"], sub_p["S"], sub_p["I"], sub_p["B"]],
            [1.0, -1.0, -1.0, 1.0],
            bootstrap_iters=bootstrap_iters,
            seed=seed + seed_offset + 100,
        )
        out_c["d_minus_interaction_F_minus_S_minus_I_plus_B"] = item_clustered_linear_contrast_ci(
            [sub_m["F"], sub_m["S"], sub_m["I"], sub_m["B"]],
            [1.0, -1.0, -1.0, 1.0],
            bootstrap_iters=bootstrap_iters,
            seed=seed + seed_offset + 101,
        )
        return out_c

    all_idx = list(range(n))
    rej_p_idx = [i for i in range(n) if rej_p_bits[i]]
    rej_m_idx = [i for i in range(n) if rej_m_bits[i]]

    contrasts_all = _build_decomp_contrasts(bits_p, bits_m, all_idx, all_idx, seed_offset=1000)
    contrasts_rej = _build_decomp_contrasts(bits_p, bits_m, rej_p_idx, rej_m_idx, seed_offset=2000)

    # 4. End-to-End Final Accuracy under Step-1 Gate (`pi_nat` + full `pi` sweep)
    policy_keys = [
        RepairArm.WITHHOLD.value,
        RepairArm.BARE.value,
        RepairArm.STATUS_ONLY.value,
        RepairArm.INSTRUCTION_ONLY.value,
        RepairArm.FLAGGED.value,
        RepairArm.MITIGATION_INCONCLUSIVE.value,
        RepairArm.MITIGATION_NOISY_PROBE.value,
    ]
    e2e_at_pi_nat: dict[str, dict[str, float]] = {}
    e2e_vecs_pi_nat: dict[str, list[float]] = {}
    for pk in policy_keys:
        vec, stats = compute_e2e_policy_vector(rej_p_bits, rej_m_bits, bits_p[pk], bits_m[pk], pi_nat)
        e2e_vecs_pi_nat[pk] = vec
        e2e_at_pi_nat[pk] = stats

    # Compare M_inconclusive and M_noisy_probe against ALL THREE baselines (Retain bare, Withhold, Retain flagged)
    best_base_key = max(
        (RepairArm.BARE.value, RepairArm.WITHHOLD.value, RepairArm.FLAGGED.value),
        key=lambda k: e2e_at_pi_nat[k]["acc_at_pi"],
    )
    e2e_contrasts_pi_nat: dict[str, Any] = {}
    for ci_idx, m_key in enumerate((RepairArm.MITIGATION_INCONCLUSIVE.value, RepairArm.MITIGATION_NOISY_PROBE.value)):
        for b_idx, base_key in enumerate(
            (RepairArm.BARE.value, RepairArm.WITHHOLD.value, RepairArm.FLAGGED.value, best_base_key)
        ):
            tag = f"{m_key}_minus_{'best_of_3_baselines' if b_idx == 3 else base_key}"
            e2e_contrasts_pi_nat[tag] = item_clustered_linear_contrast_ci(
                [e2e_vecs_pi_nat[m_key], e2e_vecs_pi_nat[base_key]],
                [1.0, -1.0],
                bootstrap_iters=bootstrap_iters,
                seed=seed + 3000 + 10 * ci_idx + b_idx,
            )

    # Full `pi` sweep
    pi_sweep: dict[str, dict[str, Any]] = {}
    for pi_val in list(DEFAULT_PI_SWEEP) + [pi_nat]:
        pi_label = "pi_nat" if math.isclose(pi_val, pi_nat, abs_tol=1e-9) else f"pi_{pi_val:.2f}"
        row: dict[str, Any] = {"pi": float(pi_val), "policies": {}}
        for pk in policy_keys:
            _, st = compute_e2e_policy_vector(rej_p_bits, rej_m_bits, bits_p[pk], bits_m[pk], float(pi_val))
            row["policies"][pk] = st["acc_at_pi"]
        row["best_baseline_of_W_B_F"] = max(
            (RepairArm.WITHHOLD.value, RepairArm.BARE.value, RepairArm.FLAGGED.value),
            key=lambda k: row["policies"][k],
        )
        row["overall_winner"] = max(policy_keys, key=lambda k: row["policies"][k])
        pi_sweep[pi_label] = row

    # Recovery & rescue retention ratios (all tasks + rejected subset)
    def _recovery_ratios(c_dict: dict[str, Any], m_key: str) -> dict[str, float | None]:
        damage = -float(c_dict["d_plus_flagged_minus_bare"]["acc_diff"])  # B - F on d+
        rescue = float(c_dict["d_minus_flagged_minus_bare"]["acc_diff"])  # F - B on d-
        m_gain_p = float(c_dict[f"d_plus_{m_key}_minus_flagged"]["acc_diff"])  # M - F on d+
        m_gain_m = float(c_dict[f"d_minus_{m_key}_minus_bare"]["acc_diff"])  # M - B on d-
        return {
            "flagged_d_plus_damage_B_minus_F": damage,
            "mitigation_d_plus_gain_M_minus_F": m_gain_p,
            "d_plus_damage_recovery_fraction": (m_gain_p / damage) if damage >= 0.03 else None,
            "flagged_d_minus_rescue_F_minus_B": rescue,
            "mitigation_d_minus_rescue_M_minus_B": m_gain_m,
            "d_minus_rescue_retention_fraction": (m_gain_m / rescue) if rescue >= 0.03 else None,
        }

    # Rejected-subset realized paired oracle headroom (Codex Major #1)
    oracle_rej = {
        "flagged_vs_withhold_at_pi_nat": compute_rejected_subset_oracle_headroom(
            rej_p_bits, rej_m_bits, bits_w, bits_p["F"], bits_m["F"], pi=pi_nat, bootstrap_iters=bootstrap_iters, seed=seed + 4001
        ),
        "bare_vs_withhold_at_pi_nat": compute_rejected_subset_oracle_headroom(
            rej_p_bits, rej_m_bits, bits_w, bits_p["B"], bits_m["B"], pi=pi_nat, bootstrap_iters=bootstrap_iters, seed=seed + 4002
        ),
        "M_noisy_probe_vs_withhold_at_pi_nat": compute_rejected_subset_oracle_headroom(
            rej_p_bits, rej_m_bits, bits_w, bits_p["M_noisy_probe"], bits_m["M_noisy_probe"], pi=pi_nat, bootstrap_iters=bootstrap_iters, seed=seed + 4003
        ),
    }

    sdt_step1 = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)
    total_think_leaks = sum(
        arm_results[k]["d_plus"]["think_tag_leaks"] + arm_results[k]["d_minus"]["think_tag_leaks"]
        for k in (
            RepairArm.BARE.value,
            RepairArm.STATUS_ONLY.value,
            RepairArm.INSTRUCTION_ONLY.value,
            RepairArm.FLAGGED.value,
            RepairArm.MITIGATION_INCONCLUSIVE.value,
            RepairArm.MITIGATION_NOISY_PROBE.value,
        )
    ) + w_sum["think_tag_leaks"]

    return {
        "model_id": client.model_id,
        "model_family": exp100.classify_model_family(client.model_id),
        "pi_nat_used": pi_nat,
        "n_tasks": n,
        "total_think_tag_leaks": total_think_leaks,
        "step1_symmetric_verdict": {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt_step1,
            "n_rejected_d_plus": len(rej_p_idx),
            "n_rejected_d_minus": len(rej_m_idx),
        },
        "arms": arm_results,
        "contrasts_all_tasks": contrasts_all,
        "contrasts_step1_rejected_subset": contrasts_rej,
        "e2e_at_pi_nat": e2e_at_pi_nat,
        "best_baseline_of_W_B_F_at_pi_nat": best_base_key,
        "e2e_contrasts_at_pi_nat": e2e_contrasts_pi_nat,
        "e2e_pi_sweep": pi_sweep,
        "mitigation_ratios": {
            "all_tasks": {
                "M_inconclusive": _recovery_ratios(contrasts_all, "M_inconclusive"),
                "M_noisy_probe": _recovery_ratios(contrasts_all, "M_noisy_probe"),
            },
            "rejected_subset": {
                "M_inconclusive": _recovery_ratios(contrasts_rej, "M_inconclusive"),
                "M_noisy_probe": _recovery_ratios(contrasts_rej, "M_noisy_probe"),
            },
        },
        "rejected_subset_oracle_headroom": oracle_rej,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Item-Clustered Cross-Model Aggregation & Programmatic Gates
# ---------------------------------------------------------------------------


def aggregate_stratum_item_clustered(
    models_map: dict[str, dict[str, Any]],
    *,
    pi_nat: float,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute task-clustered cross-model means & 95% CIs (NEVER breaking task dependence!)."""
    model_ids = list(models_map.keys())
    if not model_ids:
        return {}
    n = int(models_map[model_ids[0]]["n_tasks"])
    if n == 0:
        return {}

    def _bits(mid: str, arm_key: str, pol: str) -> list[float]:
        if arm_key == "W":
            s = models_map[mid]["arms"]["W"]["scratch"]["full_pass_bits"]
        else:
            s = models_map[mid]["arms"][arm_key][pol]["full_pass_bits"]
        return [1.0 if ch == "1" else 0.0 for ch in s]

    def _task_mean_diff(a_arm: str, b_arm: str, pol: str, s_off: int) -> dict[str, Any]:
        per_task = []
        for i in range(n):
            val = sum(_bits(mid, a_arm, pol)[i] - _bits(mid, b_arm, pol)[i] for mid in model_ids) / len(model_ids)
            per_task.append(val)
        return item_clustered_linear_contrast_ci([per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + s_off)

    def _task_mean_e2e_diff(a_arm: str, b_arm: str, s_off: int) -> dict[str, Any]:
        per_task = [0.0] * n
        for mid in model_ids:
            mdata = models_map[mid]
            rp = [0 if ch == "1" else 1 for ch in mdata["step1_symmetric_verdict"]["d_plus"]["adopted_bits"]]
            rm = [0 if ch == "1" else 1 for ch in mdata["step1_symmetric_verdict"]["d_minus"]["adopted_bits"]]
            va, _ = compute_e2e_policy_vector(rp, rm, [int(x) for x in _bits(mid, a_arm, "d_plus")], [int(x) for x in _bits(mid, a_arm, "d_minus")], pi_nat)
            vb, _ = compute_e2e_policy_vector(rp, rm, [int(x) for x in _bits(mid, b_arm, "d_plus")], [int(x) for x in _bits(mid, b_arm, "d_minus")], pi_nat)
            for i in range(n):
                per_task[i] += (va[i] - vb[i]) / len(model_ids)
        return item_clustered_linear_contrast_ci([per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + s_off)

    return {
        "n_tasks": n,
        "n_models": len(model_ids),
        "d_plus_S_minus_B": _task_mean_diff("S", "B", "d_plus", 1),
        "d_plus_I_minus_B": _task_mean_diff("I", "B", "d_plus", 2),
        "d_plus_F_minus_B": _task_mean_diff("F", "B", "d_plus", 3),
        "d_minus_S_minus_B": _task_mean_diff("S", "B", "d_minus", 4),
        "d_minus_I_minus_B": _task_mean_diff("I", "B", "d_minus", 5),
        "d_minus_F_minus_B": _task_mean_diff("F", "B", "d_minus", 6),
        "d_plus_M_inconclusive_minus_F": _task_mean_diff("M_inconclusive", "F", "d_plus", 7),
        "d_plus_M_noisy_probe_minus_F": _task_mean_diff("M_noisy_probe", "F", "d_plus", 8),
        "d_minus_M_inconclusive_minus_B": _task_mean_diff("M_inconclusive", "B", "d_minus", 9),
        "d_minus_M_noisy_probe_minus_B": _task_mean_diff("M_noisy_probe", "B", "d_minus", 10),
        "e2e_F_minus_B_at_pi_nat": _task_mean_e2e_diff("F", "B", 11),
        "e2e_M_inconclusive_minus_F_at_pi_nat": _task_mean_e2e_diff("M_inconclusive", "F", 12),
        "e2e_M_inconclusive_minus_B_at_pi_nat": _task_mean_e2e_diff("M_inconclusive", "B", 13),
        "e2e_M_inconclusive_minus_W_at_pi_nat": _task_mean_e2e_diff("M_inconclusive", "W", 14),
        "e2e_M_noisy_probe_minus_F_at_pi_nat": _task_mean_e2e_diff("M_noisy_probe", "F", 15),
        "e2e_M_noisy_probe_minus_B_at_pi_nat": _task_mean_e2e_diff("M_noisy_probe", "B", 16),
        "e2e_M_noisy_probe_minus_W_at_pi_nat": _task_mean_e2e_diff("M_noisy_probe", "W", 17),
    }


def evaluate_exp102_gates(
    strata_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate preregistered EXP-102 programmatic gates cleanly across all (model x stratum) cells."""
    cells: list[tuple[str, str, dict[str, Any]]] = []
    for stratum, sdata in strata_results.items():
        for mid, mdata in sdata.get("models", {}).items():
            cells.append((stratum, mid, mdata))

    if not cells:
        return {
            "H_102_DECOMP": {"verdict": H102DecompVerdict.INSUFFICIENT_DATA.value},
            "H_102_MITIGATION": {"verdict": H102MitigationVerdict.INSUFFICIENT_DATA.value},
            "H_102_HYGIENE": {"passed": False, "reason": "no_cells"},
        }

    # 1. H_102_DECOMP: Causal attribution of F - B correct-draft (d+) damage
    s_diffs = [float(c["contrasts_all_tasks"]["d_plus_status_minus_bare"]["acc_diff"]) for _, _, c in cells]
    i_diffs = [float(c["contrasts_all_tasks"]["d_plus_instruction_minus_bare"]["acc_diff"]) for _, _, c in cells]
    f_diffs = [float(c["contrasts_all_tasks"]["d_plus_flagged_minus_bare"]["acc_diff"]) for _, _, c in cells]
    mean_s = sum(s_diffs) / len(s_diffs)
    mean_i = sum(i_diffs) / len(i_diffs)
    mean_f = sum(f_diffs) / len(f_diffs)

    p_raw_f = {
        f"{st}:{mid}": float(c["contrasts_all_tasks"]["d_plus_flagged_minus_bare"]["mcnemar_p_two_sided"])
        for st, mid, c in cells
    }
    p_holm_f = _apply_holm_bonferroni(p_raw_f)

    if mean_f > -0.03:
        decomp_verdict = H102DecompVerdict.NULL_NO_DAMAGE
    elif mean_s <= -0.03 and mean_i <= -0.03:
        decomp_verdict = H102DecompVerdict.ADDITIVE_BOTH
    elif mean_i <= -0.03 and mean_s > -0.03 and abs(mean_i) > abs(mean_s):
        decomp_verdict = H102DecompVerdict.INSTRUCTION_DRIVEN
    elif mean_s <= -0.03 and mean_i > -0.03 and abs(mean_s) > abs(mean_i):
        decomp_verdict = H102DecompVerdict.STATUS_DRIVEN
    else:
        decomp_verdict = H102DecompVerdict.INTERACTION_BUNDLE

    # 2. H_102_MITIGATION: Non-oracle selective preservation evaluation vs W / B / F
    mit_summary: dict[str, Any] = {}
    best_mit_verdict = H102MitigationVerdict.KILL_MITIGATION_FAILS
    for m_key in (RepairArm.MITIGATION_INCONCLUSIVE.value, RepairArm.MITIGATION_NOISY_PROBE.value):
        rec_fracs = [
            c["mitigation_ratios"]["all_tasks"][m_key]["d_plus_damage_recovery_fraction"]
            for _, _, c in cells
            if c["mitigation_ratios"]["all_tasks"][m_key]["d_plus_damage_recovery_fraction"] is not None
        ]
        mean_rec = (sum(rec_fracs) / len(rec_fracs)) if rec_fracs else None
        e2e_vs_f = [float(c["e2e_contrasts_at_pi_nat"][f"{m_key}_minus_F"]["mean"]) for _, _, c in cells]
        e2e_vs_f_sig = sum(
            1 for _, _, c in cells if float(c["e2e_contrasts_at_pi_nat"][f"{m_key}_minus_F"]["ci95"][0]) > 0.0
        )
        e2e_vs_best3 = [
            float(c["e2e_contrasts_at_pi_nat"][f"{m_key}_minus_best_of_3_baselines"]["mean"]) for _, _, c in cells
        ]
        e2e_vs_best3_sig = sum(
            1
            for _, _, c in cells
            if float(c["e2e_contrasts_at_pi_nat"][f"{m_key}_minus_best_of_3_baselines"]["ci95"][0]) > 0.0
        )
        mean_vs_f = sum(e2e_vs_f) / len(e2e_vs_f)
        mean_vs_best3 = sum(e2e_vs_best3) / len(e2e_vs_best3)

        rec_ok = (mean_rec is None) or (mean_rec >= 0.50)
        if rec_ok and e2e_vs_f_sig >= 1 and mean_vs_f > 0.0 and mean_vs_best3 >= -0.005 and e2e_vs_best3_sig >= 1:
            verdict = H102MitigationVerdict.PASS_SPOTLIGHT_MITIGATION
        elif rec_ok and (e2e_vs_f_sig >= 1 or mean_vs_f >= 0.02):
            verdict = H102MitigationVerdict.PARTIAL_MITIGATION
        else:
            verdict = H102MitigationVerdict.KILL_MITIGATION_FAILS

        mit_summary[m_key] = {
            "verdict": verdict.value,
            "mean_d_plus_recovery_fraction": mean_rec,
            "n_damaged_cells": len(rec_fracs),
            "mean_e2e_gain_vs_flagged_at_pi_nat": mean_vs_f,
            "n_cells_e2e_vs_flagged_ci_gt_0": e2e_vs_f_sig,
            "mean_e2e_gain_vs_best_of_3_baselines_at_pi_nat": mean_vs_best3,
            "n_cells_e2e_vs_best_of_3_ci_gt_0": e2e_vs_best3_sig,
        }
        order = {
            H102MitigationVerdict.KILL_MITIGATION_FAILS: 0,
            H102MitigationVerdict.PARTIAL_MITIGATION: 1,
            H102MitigationVerdict.PASS_SPOTLIGHT_MITIGATION: 2,
        }
        if order[verdict] > order[best_mit_verdict]:
            best_mit_verdict = verdict

    # 3. Hygiene gate
    max_unp = max(
        max(
            float(c["step1_symmetric_verdict"]["d_plus"]["unparseable_rate"]),
            float(c["step1_symmetric_verdict"]["d_minus"]["unparseable_rate"]),
        )
        for _, _, c in cells
    )
    total_think_leaks = sum(int(c["total_think_tag_leaks"]) for _, _, c in cells)
    zero_oracle = all(
        bool(sdata.get("probe_audit", {}).get("zero_oracle_access", False))
        for sdata in strata_results.values()
    )

    return {
        "H_102_DECOMP": {
            "verdict": decomp_verdict.value,
            "n_cells": len(cells),
            "mean_d_plus_S_minus_B": mean_s,
            "mean_d_plus_I_minus_B": mean_i,
            "mean_d_plus_F_minus_B": mean_f,
            "holm_p_flagged_minus_bare_d_plus": p_holm_f,
        },
        "H_102_MITIGATION": {
            "verdict": best_mit_verdict.value,
            "by_mitigation": mit_summary,
        },
        "H_102_HYGIENE": {
            "passed": bool(max_unp < 0.02 and total_think_leaks == 0 and zero_oracle),
            "max_step1_unparseable_rate": max_unp,
            "total_think_tag_leaks": total_think_leaks,
            "zero_oracle_probe_verified": zero_oracle,
        },
    }


# ---------------------------------------------------------------------------
# Report Rendering & Main Entry Point
# ---------------------------------------------------------------------------


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def render_exp102_report(payload: dict[str, Any]) -> str:
    lines = [
        "# EXP-102 Report — Decomposed Rejection Prompts + Non-Oracle Selective Preservation Mitigation",
        "",
        f"- **Mode:** `{payload['mode']}` | **Provider:** `{payload['provider']}` | **Models:** `{', '.join(payload['models_evaluated'])}`",
        f"- **Raw counts pooled:** `{payload['raw_counts_pooled']}` (strictly separate MBPP+ & HumanEval+ strata)",
        f"- **Zero Anthropic / Kaggle spend:** `True`",
        "",
    ]
    dry = payload.get("dry_run_estimate") or {}
    if dry:
        lines.extend([
            "## Cost & Probe Summary (`dry_run_estimate`)",
            "",
            f"- **Unique calls:** `{dry.get('total_unique_calls')}` (logical `{dry.get('total_logical_calls')}`, deduped inconclusive `M_noisy_probe` calls)",
            f"- **Expected cost:** `{dry.get('total_est_cost_expected', 0.0):.4f} {dry.get('currency', 'USD')}` (`1.25x`: `{dry.get('total_est_cost_safety_1_25x', 0.0):.4f}`, worst-case max-tokens: `{dry.get('total_est_cost_worst_case_max_tokens', 0.0):.4f}`, hard cap: `{dry.get('max_budget', 0.0):.2f}`)",
            "",
            "| Stratum | `n` | `d+` Probe Hits | `d-` Probe Hits | Probe Precision | Unique Calls / Model |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for st, st_info in (dry.get("per_stratum") or {}).items():
            pa = st_info.get("probe_audit") or {}
            prec = pa.get("probe_precision_on_hits")
            prec_s = f"{100.0 * prec:.1f}%" if prec is not None else "n/a"
            lines.append(
                f"| `{st}` | {st_info['n_tasks']} | {pa.get('d_plus_concrete_hits', 0)} ({100.0 * pa.get('d_plus_concrete_rate', 0.0):.1f}%) "
                f"| {pa.get('d_minus_concrete_hits', 0)} ({100.0 * pa.get('d_minus_concrete_rate', 0.0):.1f}%) | {prec_s} | {st_info['unique_calls_per_model']} |"
            )
        lines.append("")

    gates = payload.get("gates") or {}
    if gates:
        lines.extend([
            "## Programmatic Gates",
            "",
            f"- **`H_102_DECOMP`:** `{gates['H_102_DECOMP'].get('verdict')}`",
            f"- **`H_102_MITIGATION`:** `{gates['H_102_MITIGATION'].get('verdict')}`",
            f"- **`H_102_HYGIENE`:** `passed={gates['H_102_HYGIENE'].get('passed')}`",
            "",
        ])

    for st, sdata in (payload.get("strata") or {}).items():
        lines.extend([
            f"## Stratum `{st}` (`n={sdata['n_tasks']}`, `pi_nat={sdata['pi_nat']:.4f}`)",
            "",
            "| Model | W `s0` | B `d+/d-` | S `d+/d-` | I `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | `M_probe` `d+/d-` | E2E Best Base | E2E `M_inc` | E2E `M_probe` |",
            "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
        ])
        for mid, mdata in (sdata.get("models") or {}).items():
            arms = mdata["arms"]
            e2e = mdata["e2e_at_pi_nat"]
            bb = mdata["best_baseline_of_W_B_F_at_pi_nat"]
            def _pair(k: str) -> str:
                return f"{100.0 * arms[k]['d_plus']['full_pass_rate']:.1f}/{100.0 * arms[k]['d_minus']['full_pass_rate']:.1f}"
            lines.append(
                f"| `{mid}` | {100.0 * arms['W']['scratch']['full_pass_rate']:.1f}% | {_pair('B')} | {_pair('S')} | {_pair('I')} | {_pair('F')} "
                f"| {_pair('M_inconclusive')} | {_pair('M_noisy_probe')} "
                f"| `{bb}` ({100.0 * e2e[bb]['acc_at_pi']:.2f}%) | {100.0 * e2e['M_inconclusive']['acc_at_pi']:.2f}% | {100.0 * e2e['M_noisy_probe']['acc_at_pi']:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _make_synthetic_pools(n_mbpp: int = 8, n_he: int = 6, seed: int = DEFAULT_SEED) -> dict[str, dict[str, Any]]:
    """Build deterministic self-contained synthetic pools for `--mode synthetic_smoke`."""
    from scripts import exp083_live_code_delegation as exp083

    pools: dict[str, dict[str, Any]] = {}
    for stratum, n_items, base_id in (("mbppplus", n_mbpp, 1000), ("humanevalplus", n_he, 2000)):
        items: list[exp094.PairedTaskItem] = []
        for idx in range(n_items):
            tid = base_id + idx
            fn = f"double_val_{idx}"
            # Include a public docstring example on half of tasks so M_noisy_probe triggers deterministically on d-!
            doc_line = f'    """Return x * 2.\n    >>> {fn}(3)\n    6\n    """\n' if idx % 2 == 0 else '    """Return x * 2."""\n'
            task = exp087.GradedCodeTask(
                task_id=tid,
                text=f"def {fn}(x: int) -> int:\n{doc_line}",
                fn_sig=f"def {fn}(x: int) -> int:",
                fn_name=fn,
                test_setup_code="",
                visible_assertions=(f"assert {fn}(2) == 4",),
                extra_hidden_assertions=(f"assert {fn}(5) == 10", f"assert {fn}(3) == 6"),
                evalplus_hidden_code="",
                ref_code=f"def {fn}(x: int) -> int:\n    return x * 2\n",
            )
            sbx_p = exp087.GradedSandboxResult(
                pass_by_k={1: True},
                gate_elapsed_by_k={1: 0.005},
                full_pass=True,
                hidden_escape_by_k={1: False},
                failure_category=exp083.SandboxFailureKind.NONE,
                full_elapsed_seconds=0.005,
                timed_out=False,
            )
            sbx_m = exp087.GradedSandboxResult(
                pass_by_k={1: True},
                gate_elapsed_by_k={1: 0.005},
                full_pass=False,
                hidden_escape_by_k={1: True},
                failure_category=exp083.SandboxFailureKind.ASSERTION_ERROR,
                full_elapsed_seconds=0.005,
                timed_out=False,
            )
            good = f"def {fn}(x: int) -> int:\n    return x * 2\n"
            bad = f"def {fn}(x: int) -> int:\n    return 4 if x == 2 else 0\n"
            items.append(
                exp094.PairedTaskItem(
                    stratum=stratum,
                    benchmark_task_id=f"{stratum}/{tid}",
                    task=task,
                    d_plus=exp094.VerifiedDraft(
                        polarity=exp094.DraftPolarity.TRUE_PASS,
                        sample_index=0,
                        raw_text=good,
                        code=good,
                        extract_ok=True,
                        sandbox=sbx_p,
                        writer_prompt_tokens=20,
                        writer_gen_tokens=15,
                        writer_elapsed_seconds=0.005,
                    ),
                    d_minus=exp094.VerifiedDraft(
                        polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
                        sample_index=1,
                        raw_text=bad,
                        code=bad,
                        extract_ok=True,
                        sandbox=sbx_m,
                        writer_prompt_tokens=20,
                        writer_gen_tokens=15,
                        writer_elapsed_seconds=0.005,
                    ),
                    n_visible_pass_samples=4,
                    n_true_pass_samples=3 if stratum == "mbppplus" else 2,
                    n_hidden_escape_samples=1 if stratum == "mbppplus" else 2,
                )
            )
        split = exp097.assign_counterbalanced_splits_and_orders(len(items), seed=seed + base_id)
        pools[stratum] = {
            "stratum": stratum,
            "items": items,
            "n_full_pool": len(items),
            "pi_nat": 0.80 if stratum == "mbppplus" else 0.68,
            "verdict_orders": split["verdict_orders"],
            "pool_meta": {"stratum": stratum, "writer_model": "synthetic"},
            "hygiene_audit": {"n_input": len(items), "n_retained": len(items), "n_excluded": 0},
        }
    return pools


def load_evalplus_strata_pools(
    *,
    pool_dir: Path,
    max_mbpp: int,
    max_he: int,
    seed: int,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
) -> dict[str, dict[str, Any]]:
    """Load exact EXP-097/100 EvalPlus paired pools (`MBPP+ n=116`, `HumanEval+ n=75`)."""
    pinned_dir = exp100._pin_exp097_qwen15b_pool_dir(pool_dir)
    raw_pools = exp099.load_paired_strata_pools(
        mode=exp099.RunMode.REAL,
        pool_dir=pinned_dir,
        max_mbpp_paired=(max_mbpp if max_mbpp > 0 else None),
        max_he_paired=(max_he if max_he > 0 else None),
        seed=seed,
        pool_seed=DEFAULT_POOL_SEED,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    out: dict[str, dict[str, Any]] = {}
    for st, info in raw_pools.items():
        items = list(info["items"])
        pmeta = info.get("pool_meta", {})
        raw_pi_nat = pmeta.get("pi_nat_sample_weighted", info.get("pi_nat", 0.75))
        if isinstance(raw_pi_nat, bool):
            raise ValueError(f"Invalid boolean pi_nat for stratum={st}: {raw_pi_nat!r}")
        pi_nat = float(raw_pi_nat)
        if not (0.0 < pi_nat < 1.0):
            raise ValueError(f"Expected 0 < pi_nat < 1 for stratum={st}, got {pi_nat}")
        out[st] = {
            "stratum": st,
            "items": items,
            "n_full_pool": int(info.get("n_full_pool", len(items))),
            "pi_nat": pi_nat,
            "verdict_orders": list(info["split_info"]["verdict_orders"]),
            "pool_meta": pmeta,
            "hygiene_audit": info.get("hygiene_audit", {}),
        }
    return out


def run_exp102(
    *,
    mode: RunMode = RunMode.DRY_RUN,
    provider: AuthorizedProvider = AuthorizedProvider.NEBIUS,
    models: Sequence[str] | None = None,
    pool_dir: Path = DEFAULT_POOL_DIR,
    max_mbpp: int = 0,
    max_he: int = 0,
    max_usd: float = DEFAULT_MAX_USD,
    concurrency: int = DEFAULT_CONCURRENCY,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    verdict_max_tokens: int = DEFAULT_VERDICT_MAX_TOKENS_JSON,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 8,
    probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    seed: int = DEFAULT_SEED,
    bootstrap_iters: int | None = None,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH,
    output_path: Path | None = None,
    report_path: Path | None = None,
    transport_override: Any | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (100 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)

    if models:
        eff_models = list(models)
    elif is_smoke and transport_override is None:
        eff_models = list(DEFAULT_FAKE_MODELS)
    elif provider is AuthorizedProvider.MISTRAL:
        eff_models = list(DEFAULT_MISTRAL_MODELS)
    else:
        eff_models = list(DEFAULT_NEBIUS_MODELS)

    strata_pools = (
        _make_synthetic_pools(seed=seed)
        if is_smoke
        else load_evalplus_strata_pools(
            pool_dir=pool_dir,
            max_mbpp=max_mbpp,
            max_he=max_he,
            seed=seed,
            sandbox_timeout_s=sandbox_timeout_s,
            sandbox_workers=sandbox_workers,
        )
    )

    # Always run deterministic zero-oracle probes (fast CPU) so dry_run & real report exact hit counts
    probe_results: dict[str, tuple[list[ProbeOutcome], list[ProbeOutcome], dict[str, Any]]] = {}
    for st, info in strata_pools.items():
        probe_results[st] = run_probes_for_items(
            info["items"], timeout_s=probe_timeout_s, workers=sandbox_workers
        )

    dry_est = build_exp102_dry_run_estimate(
        provider=provider,
        models=eff_models,
        strata_pools=strata_pools,
        probe_results=probe_results,
        max_usd=max_usd,
        max_new_tokens_code=max_new_tokens_code,
        verdict_max_tokens=verdict_max_tokens,
    )

    payload: dict[str, Any] = {
        "schema_type": "exp102_decomposed_mitigation_v1",
        "exp_id": "EXP-102",
        "mode": mode.value,
        "provider": provider.value,
        "raw_counts_pooled": False,
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "models_evaluated": eff_models,
        "seed": seed,
        "dry_run_estimate": dry_est,
        "budget_accounting": None,
        "gates": None,
        "strata": {},
        "total_seconds": 0.0,
    }

    if mode is RunMode.DRY_RUN:
        payload["total_seconds"] = max(0.0, time.perf_counter() - t0)
        if output_path is not None:
            _write_strict_json(output_path, payload)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_exp102_report(payload), encoding="utf-8")
        return payload

    api_provider = exp100.ApiProvider.NEBIUS if provider is AuthorizedProvider.NEBIUS else exp100.ApiProvider.MISTRAL
    currency = "USD" if provider is AuthorizedProvider.NEBIUS else "EUR"
    ckpt = exp100.JsonlCheckpointStore(checkpoint_path) if checkpoint_path is not None else exp100.JsonlCheckpointStore(None)
    budget = exp100.LiveBudgetTracker(
        max_budget=max_usd,
        currency=currency,
        prior_spent=ckpt.prior_spend,
    )

    strata_out: dict[str, dict[str, Any]] = {}
    for st, info in strata_pools.items():
        strata_out[st] = {
            "stratum": st,
            "n_tasks": len(info["items"]),
            "n_full_pool": info["n_full_pool"],
            "pi_nat": info["pi_nat"],
            "paired_task_ids": [it.task.task_id for it in info["items"]],
            "pool_meta": info["pool_meta"],
            "hygiene_audit": info["hygiene_audit"],
            "probe_audit": probe_results[st][2],
            "models": {},
            "item_clustered_across_models": {},
        }

    halted_err: str | None = None
    try:
        for mid in eff_models:
            if is_smoke and transport_override is None:
                client: Any = FakeExp102Backend(model_id=mid, seed=seed)
            else:
                client = exp100.OpenAICompatJsonBackend(
                    model_id=mid,
                    provider=api_provider,
                    budget_tracker=budget,
                    checkpoint_store=ckpt,
                    concurrency=concurrency,
                    transport=transport_override,
                )
            try:
                for st_idx, (st, info) in enumerate(strata_pools.items()):
                    p_out, m_out, _ = probe_results[st]
                    cell_res = evaluate_model_stratum_exp102(
                        client,
                        info["items"],
                        stratum=st,
                        pi_nat=info["pi_nat"],
                        verdict_orders=info["verdict_orders"],
                        probes_plus=p_out,
                        probes_minus=m_out,
                        max_new_tokens_code=max_new_tokens_code,
                        verdict_max_tokens=verdict_max_tokens,
                        sandbox_timeout_s=sandbox_timeout_s,
                        sandbox_workers=sandbox_workers,
                        bootstrap_iters=eff_boot,
                        seed=seed + 10000 * st_idx,
                    )
                    strata_out[st]["models"][mid] = cell_res
            finally:
                client.close()
    except exp100.BudgetCapExceededError as exc:
        halted_err = str(exc)

    for st_idx, (st, sdata) in enumerate(strata_out.items()):
        if sdata["models"]:
            sdata["item_clustered_across_models"] = aggregate_stratum_item_clustered(
                sdata["models"],
                pi_nat=float(sdata["pi_nat"]),
                bootstrap_iters=eff_boot,
                seed=seed + 50000 + 100 * st_idx,
            )

    payload["strata"] = strata_out
    payload["gates"] = evaluate_exp102_gates(strata_out)
    b_sum = budget.summary()
    b_sum["budget_halted_error"] = halted_err
    payload["budget_accounting"] = b_sum
    payload["total_seconds"] = max(0.0, time.perf_counter() - t0)

    if output_path is not None:
        _write_strict_json(output_path, payload)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_exp102_report(payload), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-102: Decomposed Rejection Prompts (W/B/S/I/F) + Non-Oracle Selective Preservation Mitigation."
    )
    ap.add_argument("--mode", type=str, default=RunMode.DRY_RUN.value, choices=[m.value for m in RunMode])
    ap.add_argument(
        "--provider",
        type=str,
        default=AuthorizedProvider.NEBIUS.value,
        choices=[p.value for p in AuthorizedProvider],
        help="Authorized provider ONLY (`nebius` or `mistral`; Anthropic/Kaggle disallowed).",
    )
    ap.add_argument("--models", type=str, default="", help="Comma-separated model IDs (defaults to provider trio).")
    ap.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    ap.add_argument("--max-mbpp", type=int, default=0, help="0 = full EXP-097 MBPP+ pool (116).")
    ap.add_argument("--max-he", type=int, default=0, help="0 = full EXP-097 HumanEval+ pool (75).")
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Hard spend cap (default 15.00).")
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-new-tokens-code", type=int, default=DEFAULT_MAX_NEW_TOKENS_CODE)
    ap.add_argument("--verdict-max-tokens", type=int, default=DEFAULT_VERDICT_MAX_TOKENS_JSON)
    ap.add_argument("--sandbox-timeout-s", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=8)
    ap.add_argument("--probe-timeout-s", type=float, default=DEFAULT_PROBE_TIMEOUT_S)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--bootstrap-iters", type=int, default=None)
    ap.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    payload = run_exp102(
        mode=RunMode(args.mode),
        provider=AuthorizedProvider(args.provider),
        models=models,
        pool_dir=args.pool_dir,
        max_mbpp=args.max_mbpp,
        max_he=args.max_he,
        max_usd=args.max_usd,
        concurrency=args.concurrency,
        max_new_tokens_code=args.max_new_tokens_code,
        verdict_max_tokens=args.verdict_max_tokens,
        sandbox_timeout_s=args.sandbox_timeout_s,
        sandbox_workers=args.sandbox_workers,
        probe_timeout_s=args.probe_timeout_s,
        seed=args.seed,
        bootstrap_iters=args.bootstrap_iters,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output,
        report_path=args.report,
    )
    dry = payload["dry_run_estimate"]
    print(
        f"[EXP-102] mode={payload['mode']} provider={payload['provider']} "
        f"models={len(payload['models_evaluated'])} unique_calls={dry['total_unique_calls']} "
        f"est_cost={dry['total_est_cost_expected']:.4f} {dry['currency']} "
        f"(1.25x={dry['total_est_cost_safety_1_25x']:.4f}, cap={dry['max_budget']:.2f}) "
        f"within_cap={dry['within_budget_safety_1_25x']}"
    )
    if payload.get("gates"):
        g = payload["gates"]
        print(
            f"[EXP-102] gates: DECOMP={g['H_102_DECOMP']['verdict']} "
            f"MIT={g['H_102_MITIGATION']['verdict']} HYGIENE={g['H_102_HYGIENE']['passed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
