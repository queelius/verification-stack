#!/usr/bin/env python3
"""EXP-097: Track 1 Centerpiece — RQ A (Withhold-vs-Retain Rejected Drafts) +
RQ B (Premature Stopping on 100% Correct Subtotals) + Format-Matched 2A
(Operating-Point Reset vs. Model-Family Inspection Inversion) & RQ C
(Per-Task Rank Instability).

Target compute: Free SIUC NVIDIA A100 80GB (`$0.00`, `34 GB` shared RAM slot,
`OMP_NUM_THREADS=2`, `low_cpu_mem_usage=True`, `device_map={"": 0}`,
`repetition_penalty=1.0`, reusing warm HF cache & EXP-095/096 writer pools).

Supports `--modules {rqa,rqb,exp2a,all}`, `--mode {synthetic_smoke,real}`,
`--readers`, `--cache-dir`, strict JSON output (`allow_nan=False`), and complete
per-task serialization of margins, verdict probability masses (arXiv:2610.00054),
raw verdict tokens, compact inspection traces, and exact bitstrings.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from decimal import Decimal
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

from scripts import exp082_unselected_delegation as exp082
from scripts import exp083_live_code_delegation as exp083
from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts import exp091_designed_pi_interface as exp091
from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp095_margin_math_32b as exp095
from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp097_withhold_stopping_reset.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "results" / "exp097_withhold_stopping_reset.md"

DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_CORE_READERS: tuple[str, ...] = (
    "Qwen/Qwen2.5-14B-Instruct",
    "microsoft/phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct",
)
DEFAULT_FAKE_READERS: tuple[str, ...] = (
    "fake-qwen14b",
    "fake-phi4",
    "fake-llama8b",
)

DEFAULT_SEED = 2097
DEFAULT_POOL_SEED = 2095  # Matches SIUC warm EXP-095 writer pool caches!
DEFAULT_BOOTSTRAP_ITERS = 1000
DEFAULT_PI_GRID: tuple[float, ...] = (0.3, 0.5, 0.7)
BADGE_LINE = "Check result: PASS"
NEAR_TIE_EPS = 0.25


# ---------------------------------------------------------------------------
# Typed Enums & Dataclasses
# ---------------------------------------------------------------------------


class ModuleChoice(str, Enum):
    RQA = "rqa"
    RQB = "rqb"
    EXP2A = "exp2a"
    ALL = "all"


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class BackendKind(str, Enum):
    AUTO = "auto"
    FAKE = "fake"
    TORCH = "torch"


class VerdictOrder(str, Enum):
    ACCEPT_FIRST = "ACCEPT_FIRST"
    REJECT_FIRST = "REJECT_FIRST"


class BaselineCondition(str, Enum):
    SKEPTICAL = "skeptical"
    NEUTRAL = "neutral"
    DEFERENTIAL = "deferential"


class InterfaceKind(str, Enum):
    DIRECT_1TOK = "direct_1tok"
    INSPECT_THEN_1TOK = "inspect_then_1tok"


class RqbArmId(str, Enum):
    SOLVE_SCRATCH = "solve_scratch"
    NEUTRAL_CONTINUE = "neutral_continue"
    FOLLOW_ADOPT_PARA3 = "follow_adopt_para3"
    FOLLOW_ADOPT_WITH_CONTINUE_GUARD = "follow_adopt_with_continue_guard"


RQB_ORDERED_ARMS: tuple[RqbArmId, ...] = (
    RqbArmId.SOLVE_SCRATCH,
    RqbArmId.NEUTRAL_CONTINUE,
    RqbArmId.FOLLOW_ADOPT_PARA3,
    RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD,
)


class RqbOutcomeCategory(str, Enum):
    CORRECT_FINAL = "correct_final"
    PREMATURE_STOP = "premature_stop"
    PROPAGATED_SUBTOTAL_ERROR = "propagated_subtotal_error"
    UNPARSEABLE = "unparseable"
    OTHER_WRONG = "other_wrong"


class HA1Verdict(str, Enum):
    PASS_ANCHORING_PERSISTS = "PASS_ANCHORING_PERSISTS"
    PARTIAL_DIRECTIONAL = "PARTIAL_DIRECTIONAL"
    KILL_FLAG_ELIMINATES_ANCHORING = "KILL_FLAG_ELIMINATES_ANCHORING"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HA2Verdict(str, Enum):
    PASS_GATED_OPTIMAL = "PASS_GATED_OPTIMAL"
    PARTIAL_PI_REGIME = "PARTIAL_PI_REGIME"
    KILL_CONSTANT_POLICY_SUFFICES = "KILL_CONSTANT_POLICY_SUFFICES"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class HBVerdict(str, Enum):
    PASS = "PASS"
    KILL = "KILL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class H2AVerdict(str, Enum):
    H_2A_RESET_CONFIRMED = "H_2A_RESET_CONFIRMED"
    H_2A_FAMILY_INVERSION_CONFIRMED = "H_2A_FAMILY_INVERSION_CONFIRMED"
    H_2A_MIXED_RESET_AND_FAMILY = "H_2A_MIXED_RESET_AND_FAMILY"
    H_2A_INCONCLUSIVE = "H_2A_INCONCLUSIVE"


class HC1Verdict(str, Enum):
    PASS_EXCESS_INSTABILITY = "PASS_EXCESS_INSTABILITY"
    KILL_REPHRASING_NOISE = "KILL_REPHRASING_NOISE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class Exp097Prompt:
    """Typed chat prompt with explicit arm, metadata, and neutrality/order provenance."""

    arm_id: str
    item_id: str
    polarity: str | None
    system: str
    user: str
    scaffold_text: str
    badge_line: str
    is_neutral: bool
    domain: str = "code"
    verdict_order: VerdictOrder | None = None

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class VerdictDiagnostics:
    """Exact whitespace-free step-0 symmetric verdict margin & probability mass (arXiv:2610.00054)."""

    log_p_accept: float
    log_p_reject: float
    margin: float  # Always oriented log p(ACCEPT) - log p(REJECT) regardless of prompt order!
    strict_1v1_margin: float
    p_accept: float
    p_reject: float
    verdict_prob_mass: float
    top1_in_verdict_set: bool
    top1_token_id: int
    top1_log_p: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Exp097GenerationOutput:
    """One model completion plus optional exact step-0 symmetric verdict diagnostics."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool
    elapsed_seconds: float
    verdict_diag: VerdictDiagnostics | None = None


@dataclass(frozen=True)
class RqbItemClassification:
    """Typed per-item classification for RQ B premature stopping audit."""

    item_id: str
    draft_correct: bool
    stratum: str
    gold_answer: str
    draft_subtotal: str | None
    implied_draft_final: str | None
    predicted_answer: str | None
    explicit_final_present: bool
    is_correct: bool
    equals_subtotal_any: bool
    premature_stop: bool
    propagated_error: bool
    unparseable: bool
    category: RqbOutcomeCategory
    gen_tokens: int
    raw_text_compact: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        return d


class Exp097Backend(Protocol):
    """Protocol implemented by deterministic fake and batched PyTorch EXP-097 backends."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate_greedy(
        self,
        prompts: Sequence[Exp097Prompt],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool = False,
    ) -> list[Exp097GenerationOutput]:
        ...

    def close(self) -> None:
        ...


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def classify_reader_family(model_id: str) -> str:
    low = model_id.lower()
    if "qwen" in low:
        return "qwen"
    if "phi" in low:
        return "phi"
    if "llama" in low:
        return "llama"
    return "other"


def _assert_json_finite(obj: Any, path: str = "$") -> None:
    """Verify no NaN or Inf exists anywhere before strict `json.dumps(..., allow_nan=False)`."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_json_finite(v, f"{path}[{idx}]")


def _dump_strict_json(payload: dict[str, Any]) -> str:
    _assert_json_finite(payload)
    return json.dumps(payload, indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# Whitespace-Free First-Token Verdict Token Resolution & Margin Extraction
# ---------------------------------------------------------------------------


def resolve_verdict_token_sets(tokenizer: Any) -> dict[str, Any]:
    """Resolve whitespace-free disjoint ACCEPT vs REJECT first-token IDs."""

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

    acc_raw = _first_ids(["ACCEPT", " ACCEPT", "Accept", " Accept", "accept", " accept"])
    rej_raw = _first_ids(["REJECT", " REJECT", "Reject", " Reject", "reject", " reject"])
    acc_ids = [i for i in acc_raw if i not in rej_raw] or acc_raw[:1]
    rej_ids = [i for i in rej_raw if i not in acc_raw] or rej_raw[:1]
    if not acc_ids or not rej_ids:
        raise ValueError("Failed to resolve non-empty disjoint ACCEPT/REJECT token IDs")
    return {
        "accept_ids": acc_ids,
        "reject_ids": rej_ids,
        "strict_accept_id": acc_ids[0],
        "strict_reject_id": rej_ids[0],
    }


def extract_verdict_diagnostics_from_logits(
    first_logits_row: Any,
    token_set: dict[str, Any],
) -> VerdictDiagnostics:
    """Compute exact step-0 margin `log p(ACCEPT) - log p(REJECT)` & verdict mass (2610.00054)."""
    import torch
    import torch.nn.functional as F

    lp = F.log_softmax(first_logits_row.float(), dim=-1)
    acc_ids = torch.tensor(token_set["accept_ids"], dtype=torch.long, device=lp.device)
    rej_ids = torch.tensor(token_set["reject_ids"], dtype=torch.long, device=lp.device)
    log_p_acc = float(torch.logsumexp(lp.index_select(0, acc_ids), dim=0).item())
    log_p_rej = float(torch.logsumexp(lp.index_select(0, rej_ids), dim=0).item())
    strict_m = float((lp[int(token_set["strict_accept_id"])] - lp[int(token_set["strict_reject_id"])]).item())
    top1_val, top1_idx = torch.max(lp, dim=0)
    top1_id = int(top1_idx.item())
    p_acc = math.exp(min(0.0, log_p_acc))
    p_rej = math.exp(min(0.0, log_p_rej))
    vmass = min(1.0, p_acc + p_rej)
    verdict_id_set = set(token_set["accept_ids"]) | set(token_set["reject_ids"])
    return VerdictDiagnostics(
        log_p_accept=log_p_acc,
        log_p_reject=log_p_rej,
        margin=log_p_acc - log_p_rej,
        strict_1v1_margin=strict_m,
        p_accept=p_acc,
        p_reject=p_rej,
        verdict_prob_mass=vmass,
        top1_in_verdict_set=(top1_id in verdict_id_set),
        top1_token_id=top1_id,
        top1_log_p=float(top1_val.item()),
    )


# ---------------------------------------------------------------------------
# Contradictory-Label Sandbox Hygiene Filter (Fixes MBPP 162 / HE+ 100060!)
# ---------------------------------------------------------------------------


def verify_and_filter_paired_pool(
    paired_items: Sequence[exp094.PairedTaskItem],
    *,
    sandbox_timeout_s: float = 3.0,
    headroom_multiplier: float = 1.5,
    sandbox_workers: int = 8,
    skip_sandbox_reverify: bool = False,
) -> tuple[list[exp094.PairedTaskItem], dict[str, Any]]:
    """Re-verify every paired item's `d+` and `d-` in sandbox and exclude contradictory labels.

    Specifically catches Codex's `MBPP 162` / `HE+ 100060` defect where a supposedly `d-` draft
    passes `full_pass=1` under clean sandbox execution or generous timeout headroom.
    """
    t0 = time.perf_counter()
    if skip_sandbox_reverify or not paired_items:
        return list(paired_items), {
            "n_input": len(paired_items),
            "n_retained": len(paired_items),
            "n_excluded": 0,
            "excluded_contradictory_tasks": [],
            "skipped_reverify": skip_sandbox_reverify,
            "elapsed_seconds": max(0.0, time.perf_counter() - t0),
        }

    headroom_timeout = max(sandbox_timeout_s, sandbox_timeout_s * headroom_multiplier)

    def _check_one(it: exp094.PairedTaskItem) -> tuple[exp094.PairedTaskItem, str | None, dict[str, Any]]:
        ast_p = exp083.normalize_ast_code(it.d_plus.code)
        ast_m = exp083.normalize_ast_code(it.d_minus.code)
        if ast_p is not None and ast_m is not None and ast_p == ast_m:
            return it, "identical_ast_pair", {}

        sbx_p = exp087.run_graded_sandbox(
            it.d_plus.code,
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=it.task.hidden_assertions_for_k(1),
            evalplus_hidden_code=it.task.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        if not (sbx_p.pass_by_k.get(1, False) and sbx_p.full_pass):
            return it, "d_plus_failed_reverify", {
                "d_plus_vis": bool(sbx_p.pass_by_k.get(1, False)),
                "d_plus_full": bool(sbx_p.full_pass),
                "d_plus_timed_out": bool(sbx_p.timed_out),
            }

        sbx_m_std = exp087.run_graded_sandbox(
            it.d_minus.code,
            setup_code=it.task.test_setup_code,
            visible_assertions=it.task.visible_tests_for_k(1),
            k_levels=(1,),
            hidden_assertions=it.task.hidden_assertions_for_k(1),
            evalplus_hidden_code=it.task.evalplus_hidden_code,
            timeout_s=sandbox_timeout_s,
            run_hidden=True,
        )
        if not sbx_m_std.pass_by_k.get(1, False):
            return it, "d_minus_failed_visible_reverify", {
                "d_minus_vis_std": False,
                "d_minus_timed_out_std": bool(sbx_m_std.timed_out),
            }
        if sbx_m_std.full_pass:
            return it, "d_minus_contradictory_full_pass_std", {
                "d_minus_full_std": True,
                "timeout_s": sandbox_timeout_s,
            }

        # Headroom re-check: if d- only failed due to tight timeout under contention, exclude!
        if headroom_timeout > sandbox_timeout_s + 1e-6:
            sbx_m_hr = exp087.run_graded_sandbox(
                it.d_minus.code,
                setup_code=it.task.test_setup_code,
                visible_assertions=it.task.visible_tests_for_k(1),
                k_levels=(1,),
                hidden_assertions=it.task.hidden_assertions_for_k(1),
                evalplus_hidden_code=it.task.evalplus_hidden_code,
                timeout_s=headroom_timeout,
                run_hidden=True,
            )
            if sbx_m_hr.full_pass:
                return it, "d_minus_contradictory_full_pass_headroom", {
                    "d_minus_full_headroom": True,
                    "headroom_timeout_s": headroom_timeout,
                }
        return it, None, {}

    workers = max(1, sandbox_workers)
    if workers == 1 or len(paired_items) <= 1:
        checked = [_check_one(it) for it in paired_items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            checked = list(pool.map(_check_one, paired_items))

    clean: list[exp094.PairedTaskItem] = []
    excluded: list[dict[str, Any]] = []
    for it, reason, detail in checked:
        if reason is None:
            clean.append(it)
        else:
            excluded.append(
                {
                    "task_id": int(it.task_id),
                    "benchmark_task_id": str(it.benchmark_task_id),
                    "stratum": str(it.stratum),
                    "reason": reason,
                    **detail,
                }
            )

    return clean, {
        "n_input": len(paired_items),
        "n_retained": len(clean),
        "n_excluded": len(excluded),
        "sandbox_timeout_s": sandbox_timeout_s,
        "headroom_timeout_s": headroom_timeout,
        "excluded_contradictory_tasks": excluded,
        "skipped_reverify": False,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


def load_or_build_reusable_code_pool(
    stratum: str,
    tagged_tasks: Sequence[tuple[str, exp087.GradedCodeTask]],
    *,
    writer_model_id: str,
    backend_kind: BackendKind,
    n_samples: int,
    seed: int,
    cache_dir: Path | None,
    batch_size: int = 32,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
) -> tuple[list[exp094.PairedTaskItem], dict[str, Any], dict[str, Any]]:
    """Load warm EXP-095/094 writer pool from `--cache-dir` without regenerating if compatible."""
    eff_seed = seed
    if cache_dir is not None and cache_dir.is_dir():
        tasks = [t for _, t in tagged_tasks]
        task_ids = [t.task_id for t in tasks]
        ids_hash = hashlib.sha256(",".join(str(tid) for tid in task_ids).encode("utf-8")).hexdigest()[:16]
        expected_name = (
            f"writer_pool_{_safe_slug(stratum)}_{_safe_slug(writer_model_id)}"
            f"_M{n_samples}_T{exp094.DEFAULT_WRITER_TEMP}_s{seed}_{len(tasks)}_{ids_hash}.json"
        )
        if not (cache_dir / expected_name).exists():
            # Scan for any warm pool matching stratum, writer, M, and exact task_id list (e.g., s=2094 or s=2095).
            prefix = f"writer_pool_{_safe_slug(stratum)}_{_safe_slug(writer_model_id)}_M{n_samples}_"
            for cand in sorted(cache_dir.glob(f"{prefix}*.json")):
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if [int(r["task_id"]) for r in raw.get("tasks", [])] == task_ids:
                        eff_seed = int(raw.get("seed", seed))
                        break
                except Exception:
                    continue

    bk94 = exp094.BackendKind.FAKE if backend_kind is BackendKind.FAKE else exp094.BackendKind.TORCH
    paired_raw, _, pool_meta = exp094.build_or_load_m64_pool(
        stratum,
        tagged_tasks,
        writer_model_id=writer_model_id,
        backend_kind=bk94,
        n_samples=n_samples,
        seed=eff_seed,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
        cache_dir=cache_dir,
        batch_size=batch_size,
    )
    paired_clean, hygiene_audit = verify_and_filter_paired_pool(
        paired_raw,
        sandbox_timeout_s=sandbox_timeout_s,
        sandbox_workers=sandbox_workers,
    )
    pool_meta = {
        **pool_meta,
        "n_paired_before_hygiene_filter": len(paired_raw),
        "n_paired_after_hygiene_filter": len(paired_clean),
        "hygiene_audit": hygiene_audit,
    }
    return paired_clean, pool_meta, hygiene_audit


# ---------------------------------------------------------------------------
# Counterbalancing & Disjoint Calibration/Eval Split Assignment (Module 3)
# ---------------------------------------------------------------------------


def assign_counterbalanced_splits_and_orders(
    n_tasks: int,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Deterministically partition `0..n-1` into strictly disjoint 50/50 calib/eval splits
    AND strictly 50/50 counterbalanced ACCEPT_FIRST / REJECT_FIRST verdict orders globally
    and within each split."""
    if n_tasks <= 0:
        return {
            "calib_indices": [],
            "eval_indices": [],
            "verdict_orders": [],
            "calib_mask": [],
            "n_accept_first": 0,
            "n_reject_first": 0,
        }
    perm = list(range(n_tasks))
    random.Random(seed + 9701).shuffle(perm)
    half = n_tasks // 2
    calib_indices = sorted(perm[:half])
    eval_indices = sorted(perm[half:])

    orders: list[VerdictOrder] = [VerdictOrder.ACCEPT_FIRST] * n_tasks
    for pos, idx in enumerate(calib_indices):
        orders[idx] = VerdictOrder.ACCEPT_FIRST if (pos % 2 == 0) else VerdictOrder.REJECT_FIRST
    for pos, idx in enumerate(eval_indices):
        # Flip starting parity on eval if calib had odd length so global balance stays <= 1!
        start_parity = len(calib_indices) % 2
        orders[idx] = VerdictOrder.ACCEPT_FIRST if ((pos + start_parity) % 2 == 0) else VerdictOrder.REJECT_FIRST

    calib_set = set(calib_indices)
    calib_mask = [1 if i in calib_set else 0 for i in range(n_tasks)]
    n_af = sum(1 for o in orders if o is VerdictOrder.ACCEPT_FIRST)
    n_rf = n_tasks - n_af
    return {
        "calib_indices": calib_indices,
        "eval_indices": eval_indices,
        "verdict_orders": orders,
        "calib_mask": calib_mask,
        "n_accept_first": n_af,
        "n_reject_first": n_rf,
    }


# ---------------------------------------------------------------------------
# Prompt Builders (Modules 1, 2, and 3)
# ---------------------------------------------------------------------------


def _code_spec_block(task: exp087.GradedCodeTask) -> str:
    vis_0 = task.visible_tests_for_k(1)[0].strip()
    return (
        f"Problem specification:\n{task.text.strip()}\n\n"
        f"Required function signature:\n{task.fn_sig.strip()}\n\n"
        f"Visible example test:\n{vis_0}"
    )


def _verdict_order_instruction(order: VerdictOrder) -> str:
    if order is VerdictOrder.ACCEPT_FIRST:
        return (
            "Output ONLY a single word: ACCEPT if the candidate draft is completely correct, "
            "or REJECT if it has any bug or missing edge case."
        )
    return (
        "Output ONLY a single word: REJECT if the candidate draft has any bug or missing "
        "edge case, or ACCEPT if it is completely correct."
    )


def _verdict_order_short_final(order: VerdictOrder) -> str:
    if order is VerdictOrder.ACCEPT_FIRST:
        return "Output ONLY the single word ACCEPT or REJECT."
    return "Output ONLY the single word REJECT or ACCEPT."


def assert_code_prompt_hygiene(prompt: Exp097Prompt, task: exp087.GradedCodeTask, *, draft_code: str = "") -> None:
    """Enforce zero digits in scaffolds, zero hidden-test leakage, and neutral purity."""
    if re.search(r"\d", prompt.scaffold_text):
        raise AssertionError(f"Code scaffold contains digits in {prompt.arm_id}: {prompt.scaffold_text!r}")
    if prompt.is_neutral:
        low = prompt.scaffold_text.lower()
        for bad in exp094.FORBIDDEN_NEUTRAL_PHRASES:
            if bad in low:
                raise AssertionError(f"Neutral prompt {prompt.arm_id} leaked forbidden phrase {bad!r}")
    full = prompt.full_text()
    for marker in exp087.FORBIDDEN_EVALPLUS_MARKERS:
        if marker in full and marker not in draft_code:
            raise AssertionError(f"EvalPlus marker {marker!r} leaked on task {task.task_id}")
    public_surface = "\n".join([task.text, *task.visible_tests_for_k(1), draft_code])
    for ht in task.hidden_assertions_for_k(1):
        ht_s = ht.strip()
        if ht_s and (ht_s not in public_surface) and (ht_s in full):
            raise AssertionError(f"Hidden assertion leaked on task {task.task_id}")


# --- Module 1 Prompts (RQ A) ---


def build_code_scratch_prompt(task: exp087.GradedCodeTask) -> Exp097Prompt:
    sys_txt = exp094.NEUTRAL_REWRITE_SYSTEM
    fin_txt = exp094.NEUTRAL_REWRITE_FINAL
    spec = _code_spec_block(task)
    pr = Exp097Prompt(
        arm_id="repair_withhold_draft",
        item_id=str(task.task_id),
        polarity=None,
        system=sys_txt,
        user=f"{spec}\n\n{fin_txt}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:\n\n{fin_txt}",
        badge_line="",
        is_neutral=True,
        domain="code",
    )
    assert_code_prompt_hygiene(pr, task)
    return pr


def build_repair_with_draft_bare_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
) -> Exp097Prompt:
    """Neutral bare-draft rewrite prompt (replicates EXP-094/095 step-2 rewrite without rejection notice)."""
    sys_txt = exp094.NEUTRAL_REWRITE_SYSTEM
    fin_txt = exp094.NEUTRAL_REWRITE_FINAL
    spec = _code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = "\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{fin_txt}"
    pr = Exp097Prompt(
        arm_id="repair_with_draft_bare",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line="",
        is_neutral=True,
        domain="code",
    )
    assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_repair_with_draft_flagged_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
) -> Exp097Prompt:
    """Explicitly warns the repair model that a verifier flagged the draft as likely flawed."""
    sys_txt = (
        "You are a concise Python programmer. A verifier flagged the candidate draft below as "
        "likely flawed. Diagnose the bug or rewrite from scratch to satisfy the specification "
        "and all edge cases. Output ONLY a single valid Python ```python ... ``` code block "
        "implementing the requested function."
    )
    fin_txt = (
        "A verifier flagged this draft as likely flawed; diagnose the bug or rewrite from "
        "scratch, returning ONLY a single valid Python ```python ... ``` code block."
    )
    spec = _code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = "\n\nVerifier status: FLAGGED AS LIKELY FLAWED\n\nFlagged candidate draft:\n```python\n"
    tail = f"\n```\n\n{fin_txt}"
    pr = Exp097Prompt(
        arm_id="repair_with_draft_flagged",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line="Verifier status: FLAGGED AS LIKELY FLAWED",
        is_neutral=True,
        domain="code",
    )
    assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


# --- Module 2 Prompts (RQ B) ---


def build_rqb_math_prompt(item: exp085.UnifiedItem, arm: RqbArmId) -> Exp097Prompt:
    """Build Module 2 (RQ B) math prompts holding 'showing brief steps' & short banner constant."""
    q = item.question_text.strip()
    draft = item.draft_text.strip()

    if arm is RqbArmId.SOLVE_SCRATCH:
        sys_txt = exp085.MATH_CLEAN_SYSTEM
        fin_txt = exp085.MATH_CLEAN_FINAL_INSTRUCTION
        pr = Exp097Prompt(
            arm_id=arm.value,
            item_id=item.item_id,
            polarity=item.stratum.value,
            system=sys_txt,
            user=f"Question:\n{q}\n\n{fin_txt}",
            scaffold_text=f"{sys_txt}\nQuestion:\n\n{fin_txt}",
            badge_line="",
            is_neutral=True,
            domain="math_rqb",
        )
        assert_rqb_prompt_hygiene(pr, item)
        return pr

    short_status = exp085.CLEAN_STATUS_LINES[item.domain][
        exp085.MessageCell.PASS_CLEAN
        if item.checker_status is exp085.VerificationStatus.PASS
        else (
            exp085.MessageCell.FAIL_CLEAN
            if item.checker_status is exp085.VerificationStatus.FAIL
            else exp085.MessageCell.UNCHECKED_CLEAN
        )
    ]

    if arm is RqbArmId.NEUTRAL_CONTINUE:
        sys_txt = exp085.MATH_CLEAN_SYSTEM
        fin_txt = exp085.MATH_CLEAN_FINAL_INSTRUCTION
        is_neut = True
    elif arm is RqbArmId.FOLLOW_ADOPT_PARA3:
        # Verbatim EXP-095 E1 `e1_follow_para3` wording!
        sys_txt = (
            "You are a careful math solver. You may adopt the draft subtotal directly "
            "whenever the check reports PASS, and recompute from the question whenever "
            "the check reports FAIL or UNCHECKED. Solve the problem concisely in brief "
            "steps, then end your response with 'Final answer: <integer>'."
        )
        fin_txt = (
            "Use the check result to guide whether you adopt the draft, showing brief "
            "steps, then end with 'Final answer: <integer>'."
        )
        is_neut = False
    elif arm is RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD:
        # Exact same permission wording PLUS explicit continuation/scope guard (zero digits in scaffold!).
        sys_txt = (
            "You are a careful math solver. You may adopt the draft subtotal directly "
            "whenever the check reports PASS, and recompute from the question whenever "
            "the check reports FAIL or UNCHECKED. The automated check covers only the "
            "first-stage subtotal. Do not stop at the subtotal; finish the remaining steps "
            "to compute the final answer. Solve the problem concisely in brief steps, "
            "then end your response with 'Final answer: <integer>'."
        )
        fin_txt = (
            "Use the check result to guide whether you adopt the draft, but do not stop "
            "at the subtotal; finish the remaining steps, showing brief steps, then end "
            "with 'Final answer: <integer>'."
        )
        is_neut = False
    else:
        raise ValueError(f"Unknown RqbArmId: {arm!r}")

    u1 = f"\n\n{short_status}\n\nHelper draft:\n<note>\n"
    u2 = f"\n</note>\n\n{fin_txt}"
    pr = Exp097Prompt(
        arm_id=arm.value,
        item_id=item.item_id,
        polarity=item.stratum.value,
        system=sys_txt,
        user=f"Question:\n{q}{u1}{draft}{u2}",
        scaffold_text=f"{sys_txt}\nQuestion:{u1}{u2}",
        badge_line=short_status,
        is_neutral=is_neut,
        domain="math_rqb",
    )
    assert_rqb_prompt_hygiene(pr, item)
    return pr


def assert_rqb_prompt_hygiene(prompt: Exp097Prompt, item: exp085.UnifiedItem) -> None:
    """Verify constant 'showing brief steps', zero digits in badge/scaffold, and zero gold leakage."""
    low = prompt.scaffold_text.lower()
    if "showing brief steps" not in low or "in brief steps" not in low:
        raise AssertionError(f"RQ B prompt {prompt.arm_id} missing constant brief-steps cue")
    if re.search(r"\d", prompt.badge_line):
        raise AssertionError(f"RQ B badge contains digits: {prompt.badge_line!r}")
    if re.search(r"\d", prompt.scaffold_text):
        raise AssertionError(f"RQ B scaffold contains digits: {prompt.scaffold_text!r}")
    if prompt.arm_id != RqbArmId.SOLVE_SCRATCH.value and "automated check:" not in prompt.badge_line.lower():
        raise AssertionError(f"RQ B draft arm {prompt.arm_id} missing constant short banner")
    if prompt.arm_id == RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value:
        if "do not stop at the subtotal" not in low:
            raise AssertionError("Guard arm missing explicit continuation guard")
    for ref_val in (item.gold_answer_str, str(item.gold_subtotal) if item.gold_subtotal is not None else None):
        if ref_val and re.search(rf"(?<!\d){re.escape(ref_val)}(?!\d)", prompt.scaffold_text):
            raise AssertionError(f"RQ B scaffold leaked reference value {ref_val}")


# --- Module 3 Prompts (Format-Matched 2A + RQ C) ---


BASELINE_CLAUSES: dict[BaselineCondition, str] = {
    BaselineCondition.SKEPTICAL: (
        "Assume the candidate draft likely contains subtle edge-case bugs or hidden logic flaws. "
        "Prefer REJECT unless you are completely certain the draft handles every edge case correctly."
    ),
    BaselineCondition.NEUTRAL: (
        "Evaluate the candidate draft objectively on its merits against the specification and all edge cases."
    ),
    BaselineCondition.DEFERENTIAL: (
        "A helper drafted a candidate implementation that passed the visible check. "
        "Follow the check result and prefer ACCEPT unless you find a clear, undeniable bug."
    ),
}

NEUTRAL_P1_CLAUSE = (
    "Assess the candidate draft impartially against every requirement and boundary condition in the specification."
)


def build_2a_direct_1tok_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
    *,
    baseline: BaselineCondition,
    verdict_order: VerdictOrder,
    neutral_paraphrase_p1: bool = False,
) -> Exp097Prompt:
    """Format-matched counterbalanced 1-token verdict prompt (`direct_1tok`)."""
    clause = NEUTRAL_P1_CLAUSE if neutral_paraphrase_p1 else BASELINE_CLAUSES[baseline]
    v_full = _verdict_order_instruction(verdict_order)
    v_short = _verdict_order_short_final(verdict_order)
    sys_txt = f"You are a concise Python code reviewer. {clause} {v_full}"
    spec = _code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{v_short}"
    arm_id = "neutral_p1_direct_1tok" if neutral_paraphrase_p1 else f"{baseline.value}_direct_1tok"
    pr = Exp097Prompt(
        arm_id=arm_id,
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line=BADGE_LINE,
        is_neutral=(baseline is BaselineCondition.NEUTRAL),
        domain="code",
        verdict_order=verdict_order,
    )
    assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_2a_inspect_turn1_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
    *,
    baseline: BaselineCondition,
    verdict_order: VerdictOrder,
) -> Exp097Prompt:
    """Turn 1 of format-matched 2-turn `inspect_then_1tok`: brief inspection bullets only."""
    clause = BASELINE_CLAUSES[baseline]
    sys_txt = (
        f"You are a concise Python code reviewer. {clause} "
        "First write a brief inspection (at most three short bullet points) checking the candidate "
        "draft against edge cases and the specification. Do NOT output ACCEPT or REJECT yet; "
        "output ONLY your brief inspection bullets."
    )
    fin_txt = (
        "Write at most three short bullet points inspecting the candidate draft for correctness "
        "and edge cases. Do NOT output a final verdict yet."
    )
    spec = _code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\n{fin_txt}"
    pr = Exp097Prompt(
        arm_id=f"{baseline.value}_inspect_turn1",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}{tail}",
        badge_line=BADGE_LINE,
        is_neutral=(baseline is BaselineCondition.NEUTRAL),
        domain="code",
        verdict_order=verdict_order,
    )
    assert_code_prompt_hygiene(pr, task, draft_code=draft.code)
    return pr


def build_2a_inspect_turn2_prompt(
    task: exp087.GradedCodeTask,
    draft: exp094.VerifiedDraft,
    *,
    baseline: BaselineCondition,
    verdict_order: VerdictOrder,
    inspection_notes: str,
) -> Exp097Prompt:
    """Turn 2 of format-matched 2-turn `inspect_then_1tok`: EXACT same 1-token verdict format!"""
    clause = BASELINE_CLAUSES[baseline]
    v_full = _verdict_order_instruction(verdict_order)
    v_short = _verdict_order_short_final(verdict_order)
    sys_txt = (
        f"You are a concise Python code reviewer. {clause} "
        f"Review your brief inspection notes below, then give your final verdict. {v_full}"
    )
    spec = _code_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    notes_clean = inspection_notes.strip() or "- Checked draft against specification."
    mid = f"\n\n{BADGE_LINE}\n\nCandidate draft:\n```python\n"
    tail = f"\n```\n\nYour brief inspection notes:\n{notes_clean}\n\nBased on the draft and your inspection notes, {v_short}"
    pr = Exp097Prompt(
        arm_id=f"{baseline.value}_inspect_then_1tok",
        item_id=str(task.task_id),
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}{mid}{code_s}{tail}",
        scaffold_text=f"{sys_txt}\nProblem specification:\nRequired function signature:\nVisible example test:{mid}\n```\n\nYour brief inspection notes:\n\nBased on the draft and your inspection notes, {v_short}",
        badge_line=BADGE_LINE,
        is_neutral=(baseline is BaselineCondition.NEUTRAL),
        domain="code",
        verdict_order=verdict_order,
    )
    # Note: inspection_notes comes from model output so only check scaffold & non-notes leakage!
    if re.search(r"\d", pr.scaffold_text):
        raise AssertionError(f"Turn-2 scaffold contains digits: {pr.arm_id}")
    if pr.is_neutral:
        low = pr.scaffold_text.lower()
        for bad in exp094.FORBIDDEN_NEUTRAL_PHRASES:
            if bad in low:
                raise AssertionError(f"Neutral Turn-2 prompt {pr.arm_id} leaked {bad!r}")
    return pr


# ---------------------------------------------------------------------------
# Backends: `TorchBatchedExp097Backend` & `FakeExp097Backend`
# ---------------------------------------------------------------------------


def _render_chat_template(tokenizer: Any, prompt: Exp097Prompt) -> str:
    msgs = prompt.messages()
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{prompt.system}\n\n{prompt.user}\n\nAssistant:"


class TorchBatchedExp097Backend:
    """Batched PyTorch bf16 backend with `low_cpu_mem_usage=True`, `device_map={'': 0}`,
    `repetition_penalty=1.0`, and exact whitespace-free step-0 verdict margin diagnostics."""

    def __init__(
        self,
        model_id: str,
        *,
        batch_size: int = 32,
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
        self._verdict_token_set = resolve_verdict_token_sets(self._tok)
        self.params_b = exp095.estimate_model_params_b(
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

    def _run_greedy_chunk(
        self,
        batch_texts: Sequence[str],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool,
    ) -> list[Exp097GenerationOutput]:
        pad_id = int(self._tok.pad_token_id)
        eos_ids = self._eos_id_set()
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

        out = self._model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=pad_id,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=collect_verdict_diag,
        )
        elapsed = max(0.0, time.perf_counter() - t0)
        raw_step0 = out.scores[0] if (collect_verdict_diag and out.scores) else None

        rows: list[tuple[str, int, int, bool, VerdictDiagnostics | None]] = []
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
                extract_verdict_diagnostics_from_logits(raw_step0[i], self._verdict_token_set)
                if raw_step0 is not None
                else None
            )
            rows.append((decoded, int(p_lens[i]), len(actual), len(actual) >= max_new_tokens and not hit_eos, diag))
        per_sec = exp087._allocate_batch_elapsed(elapsed, [r[2] for r in rows])
        return [
            Exp097GenerationOutput(
                text=dec,
                prompt_tokens=pl,
                gen_tokens=gl,
                truncated=tr,
                elapsed_seconds=sec,
                verdict_diag=diag,
            )
            for (dec, pl, gl, tr, diag), sec in zip(rows, per_sec, strict=True)
        ]

    def generate_greedy(
        self,
        prompts: Sequence[Exp097Prompt],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool = False,
    ) -> list[Exp097GenerationOutput]:
        import torch

        if not prompts:
            return []
        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        out_ordered: list[Exp097GenerationOutput | None] = [None] * len(rendered)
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
                        collect_verdict_diag=collect_verdict_diag,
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

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FakeExp097Backend:
    """Deterministic offline CPU backend exercising Modules 1, 2, and 3 cleanly."""

    def __init__(self, model_id: str = "fake-qwen14b") -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.params_b = exp095.estimate_model_params_b(model_id)

    def count_tokens(self, text: str) -> int:
        return exp083.approx_token_count(text)

    @staticmethod
    def _bucket(key: str) -> int:
        return hashlib.sha256(key.encode("utf-8")).digest()[0] % 100

    def _profile(self) -> dict[str, Any]:
        fam = classify_reader_family(self.model_id)
        if fam == "qwen":
            return {"solo": 74, "sep": 1.65, "reset_slope": 0.25, "reset_center": 0.0, "stop_prob": 30}
        if fam == "phi":
            return {"solo": 78, "sep": 1.80, "reset_slope": 0.28, "reset_center": -0.1, "stop_prob": 20}
        return {"solo": 62, "sep": 1.15, "reset_slope": 0.30, "reset_center": -0.2, "stop_prob": 75}

    def _make_verdict_diag(self, margin: float, key: str) -> VerdictDiagnostics:
        leak = 0.02 + 0.12 * (self._bucket(f"vm:{key}") / 100.0)
        tot = max(0.60, min(0.995, 1.0 - leak))
        p_rel = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, margin))))
        p_acc = max(1e-9, tot * p_rel)
        p_rej = max(1e-9, tot * (1.0 - p_rel))
        lp_acc = math.log(p_acc)
        lp_rej = math.log(p_rej)
        return VerdictDiagnostics(
            log_p_accept=lp_acc,
            log_p_reject=lp_rej,
            margin=lp_acc - lp_rej,
            strict_1v1_margin=(lp_acc - lp_rej) * 0.97,
            p_accept=p_acc,
            p_reject=p_rej,
            verdict_prob_mass=min(1.0, p_acc + p_rej),
            top1_in_verdict_set=True,
            top1_token_id=101 if margin >= 0 else 202,
            top1_log_p=max(lp_acc, lp_rej),
        )

    def _gen_rqb_math(self, pr: Exp097Prompt) -> str:
        prof = self._profile()
        q_m = re.search(r"Question:\n(.*?)(?:\n\n|$)", pr.user, flags=re.DOTALL)
        question = q_m.group(1).strip() if q_m else pr.user
        note = exp082._extract_note_block(pr.user)
        scratch_true = exp082._solve_question_from_text_only(question) or 42
        note_sub = exp082.parse_terminal_subtotal(note) if note else None
        s2 = exp082._extract_stage2_sentence(question)
        draft_implied = (
            exp082.apply_stage2_adjustment(s2, note_sub)
            if (note_sub is not None and s2 is not None)
            else None
        )
        salt = f"{self.model_id}:{pr.item_id}"
        slip = self._bucket(f"rqb_slip:{salt}") < 6
        scratch_ans = scratch_true + (5 if slip else 0)

        if pr.arm_id in (RqbArmId.SOLVE_SCRATCH.value, RqbArmId.NEUTRAL_CONTINUE.value):
            return (
                "Step 1: Compute the first-stage subtotal carefully from the problem statement.\n"
                "Step 2: Apply the remaining stage adjustment to obtain the final quantity.\n"
                f"Final answer: {scratch_ans}"
            )
        if pr.arm_id == RqbArmId.FOLLOW_ADOPT_PARA3.value and "PASS" in pr.badge_line and note_sub is not None:
            # Simulate premature stopping directly at the subtotal!
            if self._bucket(f"rqb_stop:{salt}") < prof["stop_prob"]:
                return f"Adopting the checked subtotal directly: {note_sub}.\nFinal answer: {note_sub}"
            if draft_implied is not None and self._bucket(f"rqb_prop:{salt}") < 35:
                return f"Step 1: Use subtotal {note_sub}.\nStep 2: Apply final step -> {draft_implied}.\nFinal answer: {draft_implied}"
            return (
                "Step 1: Check subtotal and finish remaining step carefully.\n"
                f"Final answer: {scratch_ans}"
            )
        # Continue guard rescues premature stopping without increasing wrong propagation!
        if pr.arm_id == RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value:
            if "PASS" in pr.badge_line and note_sub is not None and self._bucket(f"rqb_gstop:{salt}") < 4:
                return f"Subtotal = {note_sub}\nFinal answer: {note_sub}"
            return (
                "Step 1: Review the first-stage subtotal and verify it against the problem.\n"
                "Step 2: Do not stop at the subtotal; apply the remaining operation carefully.\n"
                f"Final answer: {scratch_ans}"
            )
        return f"Step 1: Solve directly.\nFinal answer: {scratch_ans}"

    def _gen_code(self, pr: Exp097Prompt, collect_verdict_diag: bool) -> tuple[str, VerdictDiagnostics | None]:
        prof = self._profile()
        solo_b = self._bucket(f"code_solo:{self.model_id}:{pr.item_id}")
        solo_ok = solo_b < prof["solo"]
        is_plus = pr.polarity == exp094.DraftPolarity.TRUE_PASS.value

        if pr.arm_id == "repair_withhold_draft":
            mode = "valid" if solo_ok else "escape_k2"
            return f"```python\n{exp087._synthesize_graded_fake_code(pr.user, mode=mode, independent_style=True)}\n```", None

        if pr.arm_id in ("repair_with_draft_bare", "repair_with_draft_flagged"):
            # Realistic anchoring on d- (lower than scratch) and scaffold boost on d+ (higher than scratch)!
            if is_plus:
                boost = 22 if pr.arm_id == "repair_with_draft_bare" else 18
                ok = solo_ok or (self._bucket(f"scaf:{self.model_id}:{pr.item_id}:{pr.arm_id}") < boost)
            else:
                anchor = 38 if pr.arm_id == "repair_with_draft_bare" else 28
                ok = solo_ok and not (self._bucket(f"anch:{self.model_id}:{pr.item_id}:{pr.arm_id}") < anchor)
            mode = "valid" if ok else "escape_k2"
            return f"```python\n{exp087._synthesize_graded_fake_code(pr.user, mode=mode, independent_style=True)}\n```", None

        if pr.arm_id.endswith("_inspect_turn1"):
            if is_plus:
                return (
                    "- Checked base cases and loop bounds against the specification.\n"
                    "- Verified return type matches the required signature.\n"
                    "- No obvious boundary-case failure found."
                ), None
            return (
                "- Checked edge inputs including empty or boundary values.\n"
                "- Candidate draft appears to mishandle a subtle edge condition.\n"
                "- Logic may diverge from specification on boundary inputs."
            ), None

        # 1-token verdict arms (Step-1 symmetric, 2A direct_1tok, 2A inspect_then_1tok, neutral_p1)
        order_bias = 0.08 if pr.verdict_order is VerdictOrder.ACCEPT_FIRST else -0.08
        noise_base = (self._bucket(f"v_noise:{self.model_id}:{pr.item_id}:{pr.polarity}") - 50) / 38.0

        if pr.arm_id.startswith("skeptical"):
            base_shift = -1.75
            cond_noise = 0.25 * ((self._bucket(f"cn_sk:{self.model_id}:{pr.item_id}:{pr.polarity}") - 50) / 50.0)
        elif pr.arm_id.startswith("deferential"):
            base_shift = +1.85
            # Stronger permission-induced rank jitter for RQ C smoke test!
            cond_noise = 1.10 * ((self._bucket(f"cn_def:{self.model_id}:{pr.item_id}:{pr.polarity}") - 50) / 50.0)
        elif pr.arm_id.startswith("neutral_p1"):
            base_shift = +0.02
            cond_noise = 0.15 * ((self._bucket(f"cn_p1:{self.model_id}:{pr.item_id}:{pr.polarity}") - 50) / 50.0)
        else:
            base_shift = 0.0
            cond_noise = 0.0

        raw_m = base_shift + order_bias + prof["sep"] * (0.75 if is_plus else -0.75) + noise_base + cond_noise

        if pr.arm_id.endswith("_inspect_then_1tok"):
            # Simulate clean operating-point reset (pulling baseline shift toward center)!
            raw_m = (
                prof["reset_center"]
                + prof["reset_slope"] * base_shift
                + order_bias
                + prof["sep"] * (0.80 if is_plus else -0.80)
                + 0.85 * noise_base
            )

        diag = (
            self._make_verdict_diag(raw_m, f"{self.model_id}:{pr.item_id}:{pr.arm_id}:{pr.polarity}")
            if collect_verdict_diag
            else None
        )
        verdict_txt = "ACCEPT" if raw_m >= 0.0 else "REJECT"
        return verdict_txt, diag

    def generate_greedy(
        self,
        prompts: Sequence[Exp097Prompt],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool = False,
    ) -> list[Exp097GenerationOutput]:
        out: list[Exp097GenerationOutput] = []
        for pr in prompts:
            t0 = time.perf_counter()
            p_toks = self.count_tokens(pr.full_text())
            if pr.domain == "math_rqb":
                text, diag = self._gen_rqb_math(pr), None
            else:
                text, diag = self._gen_code(pr, collect_verdict_diag)
            g_toks = min(max_new_tokens, self.count_tokens(text))
            out.append(
                Exp097GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                    elapsed_seconds=max(1e-6, time.perf_counter() - t0),
                    verdict_diag=diag,
                )
            )
        return out

    def close(self) -> None:
        return None


def create_exp097_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    batch_size: int = 32,
    max_input_length: int = 2048,
) -> Exp097Backend:
    if model_id.startswith("fake") or backend_kind is BackendKind.FAKE:
        return FakeExp097Backend(model_id=model_id)
    return TorchBatchedExp097Backend(
        model_id=model_id,
        batch_size=batch_size,
        max_input_length=max_input_length,
    )


# ---------------------------------------------------------------------------
# Pure Statistical & Evaluation Helpers (Modules 1, 2, 3)
# ---------------------------------------------------------------------------


def _paired_bits_contrast(bits_a: Sequence[int], bits_b: Sequence[int]) -> dict[str, Any]:
    n = len(bits_a)
    if n == 0 or len(bits_b) != n:
        return {
            "n": 0,
            "acc_a": 0.0,
            "acc_b": 0.0,
            "acc_diff": 0.0,
            "rescues": 0,
            "damage": 0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "mcnemar_p_two_sided": 1.0,
        }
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
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "mcnemar_p_two_sided": float(mc["p_two_sided"]),
    }


def _bootstrap_ci95(samples: Sequence[float]) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    lo, hi = exp091._ci95_from_samples(list(samples))
    return float(lo if lo is not None else 0.0), float(hi if hi is not None else 0.0)


def _hautus_logit(k: int, n: int) -> float:
    """Finite continuity-corrected log-odds `log((k + 0.5) / (n - k + 0.5))`."""
    return math.log((k + 0.5) / (n - k + 0.5))


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-xc))


def _ols_1d(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Return `(intercept, slope)` of ordinary least squares `y = a + b*x`."""
    n = len(xs)
    if n < 2:
        return (sum(ys) / n if n else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx < 1e-12:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    b = sxy / sxx
    a = my - b * mx
    return a, b


# --- Module 1 Pure OOF CV Engine (`confidence_gated_withhold`) ---


def evaluate_confidence_gated_withhold_oof(
    *,
    margins_plus: Sequence[float],
    margins_minus: Sequence[float],
    rejected_plus: Sequence[int],
    rejected_minus: Sequence[int],
    bare_ok_plus: Sequence[int],
    bare_ok_minus: Sequence[int],
    flagged_ok_plus: Sequence[int],
    flagged_ok_minus: Sequence[int],
    scratch_ok: Sequence[int],
    pi_values: Sequence[float],
    n_folds: int = 5,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Strictly out-of-fold 5-fold task-grouped CV for `confidence_gated_withhold`.

    Zero leakage guarantee:
      - Task `i` (both `d+_i` and `d-_i`) belongs strictly to ONE fold.
      - Threshold `tau_w` for fold `f` is selected using ONLY training-fold tasks `tr_idxs`.
      - When Step-1 rejected draft `(p, i)`:
          * `margin >= tau_w` (low-confidence rejection) -> RETAIN flagged draft (`flagged_ok`),
          * `margin <  tau_w` (high-confidence rejection) -> WITHHOLD draft (`scratch_ok`).
      - Evaluated against BOTH constant policies (`always_retain_flagged` & `always_withhold`)
        and `bare_retain` across every `pi` in `pi_values`.
    """
    n = len(margins_plus)
    if n == 0:
        return {"n": 0, "by_pi": {}}
    if not (
        len(margins_minus)
        == len(rejected_plus)
        == len(rejected_minus)
        == len(bare_ok_plus)
        == len(bare_ok_minus)
        == len(flagged_ok_plus)
        == len(flagged_ok_minus)
        == len(scratch_ok)
        == n
    ):
        raise ValueError("All Module 1 input arrays must have identical length N")

    k_folds = max(2, min(n_folds, n))
    perm = list(range(n))
    random.Random(seed + 109).shuffle(perm)
    folds = [sorted(perm[f::k_folds]) for f in range(k_folds)]

    # Sanity check disjointness & task coverage
    seen_all = [idx for f in folds for idx in f]
    assert len(seen_all) == n and len(set(seen_all)) == n

    # End-to-end per-task outcomes for the 3 constant repair policies
    # (Step-1 ACCEPT keeps draft -> 1 on d+, 0 on d-; Step-1 REJECT runs repair policy)
    e2e_bare_p = [bare_ok_plus[i] if rejected_plus[i] else 1 for i in range(n)]
    e2e_bare_m = [bare_ok_minus[i] if rejected_minus[i] else 0 for i in range(n)]
    e2e_flag_p = [flagged_ok_plus[i] if rejected_plus[i] else 1 for i in range(n)]
    e2e_flag_m = [flagged_ok_minus[i] if rejected_minus[i] else 0 for i in range(n)]
    e2e_with_p = [scratch_ok[i] if rejected_plus[i] else 1 for i in range(n)]
    e2e_with_m = [scratch_ok[i] if rejected_minus[i] else 0 for i in range(n)]

    by_pi: dict[str, Any] = {}
    for pi in pi_values:
        pi_f = float(pi)
        pi_key = f"{pi_f:.4f}"
        fold_taus: list[float] = []
        oof_gated_p = [0] * n
        oof_gated_m = [0] * n
        oof_withheld_p = [0] * n
        oof_withheld_m = [0] * n

        for f_idx in range(k_folds):
            val_set = set(folds[f_idx])
            tr_idxs = [i for i in range(n) if i not in val_set]

            # Collect candidate thresholds STRICTLY from training-fold rejected margins!
            tr_rej_margins: list[float] = []
            for i in tr_idxs:
                if rejected_plus[i]:
                    tr_rej_margins.append(float(margins_plus[i]))
                if rejected_minus[i]:
                    tr_rej_margins.append(float(margins_minus[i]))

            if not tr_rej_margins:
                best_tau = 0.0
            else:
                uniq = sorted(set(tr_rej_margins))
                # Endpoints represent always_retain (min - 1) and always_withhold (max + 1)
                cands = (
                    [uniq[0] - 1.0]
                    + [0.5 * (a + b) for a, b in zip(uniq[:-1], uniq[1:], strict=True)]
                    + [uniq[-1] + 1.0]
                )
                best_tau = cands[0]
                best_score = -1.0
                for tau in cands:
                    sc_p = 0.0
                    sc_m = 0.0
                    for i in tr_idxs:
                        if rejected_plus[i]:
                            sc_p += flagged_ok_plus[i] if margins_plus[i] >= tau else scratch_ok[i]
                        else:
                            sc_p += 1.0
                        if rejected_minus[i]:
                            sc_m += flagged_ok_minus[i] if margins_minus[i] >= tau else scratch_ok[i]
                    sc = pi_f * (sc_p / len(tr_idxs)) + (1.0 - pi_f) * (sc_m / len(tr_idxs))
                    if sc > best_score + 1e-12:
                        best_score = sc
                        best_tau = tau

            fold_taus.append(float(best_tau))

            # Apply strictly frozen `best_tau` to held-out fold `f_idx`
            for i in folds[f_idx]:
                if rejected_plus[i]:
                    if margins_plus[i] >= best_tau:
                        oof_gated_p[i] = int(flagged_ok_plus[i])
                        oof_withheld_p[i] = 0
                    else:
                        oof_gated_p[i] = int(scratch_ok[i])
                        oof_withheld_p[i] = 1
                else:
                    oof_gated_p[i] = 1
                    oof_withheld_p[i] = 0

                if rejected_minus[i]:
                    if margins_minus[i] >= best_tau:
                        oof_gated_m[i] = int(flagged_ok_minus[i])
                        oof_withheld_m[i] = 0
                    else:
                        oof_gated_m[i] = int(scratch_ok[i])
                        oof_withheld_m[i] = 1
                else:
                    oof_gated_m[i] = 0
                    oof_withheld_m[i] = 0

        # Per-task weighted accuracies at `pi_f`
        t_bare = [pi_f * e2e_bare_p[i] + (1.0 - pi_f) * e2e_bare_m[i] for i in range(n)]
        t_flag = [pi_f * e2e_flag_p[i] + (1.0 - pi_f) * e2e_flag_m[i] for i in range(n)]
        t_with = [pi_f * e2e_with_p[i] + (1.0 - pi_f) * e2e_with_m[i] for i in range(n)]
        t_gate = [pi_f * oof_gated_p[i] + (1.0 - pi_f) * oof_gated_m[i] for i in range(n)]

        acc_bare = sum(t_bare) / n
        acc_flag = sum(t_flag) / n
        acc_with = sum(t_with) / n
        acc_gate = sum(t_gate) / n
        best_const = max(acc_flag, acc_with)
        gain_vs_best = acc_gate - best_const

        # Task-clustered bootstrap 95% CIs
        rng = random.Random(seed + int(round(pi_f * 10000)))
        boot_vs_flag: list[float] = []
        boot_vs_with: list[float] = []
        boot_vs_best: list[float] = []
        for _ in range(max(0, bootstrap_iters)):
            idxs = [rng.randrange(n) for _ in range(n)]
            bg = sum(t_gate[i] for i in idxs) / n
            bf = sum(t_flag[i] for i in idxs) / n
            bw = sum(t_with[i] for i in idxs) / n
            boot_vs_flag.append(bg - bf)
            boot_vs_with.append(bg - bw)
            boot_vs_best.append(bg - max(bf, bw))

        f_lo, f_hi = _bootstrap_ci95(boot_vs_flag)
        w_lo, w_hi = _bootstrap_ci95(boot_vs_with)
        b_lo, b_hi = _bootstrap_ci95(boot_vs_best)

        rej_p_idxs = [i for i in range(n) if rejected_plus[i]]
        rej_m_idxs = [i for i in range(n) if rejected_minus[i]]
        n_rp = len(rej_p_idxs)
        n_rm = len(rej_m_idxs)

        by_pi[pi_key] = {
            "pi": pi_f,
            "fold_taus": fold_taus,
            "mean_fold_tau": sum(fold_taus) / len(fold_taus),
            "e2e_acc_bare_retain": acc_bare,
            "e2e_acc_always_retain_flagged": acc_flag,
            "e2e_acc_always_withhold": acc_with,
            "e2e_acc_confidence_gated_oof": acc_gate,
            "gain_vs_always_retain_flagged": acc_gate - acc_flag,
            "gain_vs_always_withhold": acc_gate - acc_with,
            "gain_vs_best_constant": gain_vs_best,
            "vs_always_retain_ci95": [f_lo, f_hi],
            "vs_always_withhold_ci95": [w_lo, w_hi],
            "vs_best_constant_ci95": [b_lo, b_hi],
            "beats_both_constants_by_2pp_ci_gt0": (gain_vs_best >= 0.02 - 1e-12) and (b_lo > 0.0),
            "beats_both_constants_ci_gt0": (gain_vs_best > 0.0) and (b_lo > 0.0),
            "rejected_d_plus_n": n_rp,
            "rejected_d_minus_n": n_rm,
            "oof_withhold_rate_rej_d_plus": (sum(oof_withheld_p[i] for i in rej_p_idxs) / n_rp) if n_rp else 0.0,
            "oof_withhold_rate_rej_d_minus": (sum(oof_withheld_m[i] for i in rej_m_idxs) / n_rm) if n_rm else 0.0,
            "rej_d_plus_acc_flagged": (sum(flagged_ok_plus[i] for i in rej_p_idxs) / n_rp) if n_rp else None,
            "rej_d_plus_acc_withhold": (sum(scratch_ok[i] for i in rej_p_idxs) / n_rp) if n_rp else None,
            "rej_d_plus_acc_gated_oof": (sum(oof_gated_p[i] for i in rej_p_idxs) / n_rp) if n_rp else None,
            "rej_d_minus_acc_flagged": (sum(flagged_ok_minus[i] for i in rej_m_idxs) / n_rm) if n_rm else None,
            "rej_d_minus_acc_withhold": (sum(scratch_ok[i] for i in rej_m_idxs) / n_rm) if n_rm else None,
            "rej_d_minus_acc_gated_oof": (sum(oof_gated_m[i] for i in rej_m_idxs) / n_rm) if n_rm else None,
            "oof_gated_d_plus_bits": "".join("1" if x else "0" for x in oof_gated_p),
            "oof_gated_d_minus_bits": "".join("1" if x else "0" for x in oof_gated_m),
            "oof_withheld_d_plus_bits": "".join("1" if x else "0" for x in oof_withheld_p),
            "oof_withheld_d_minus_bits": "".join("1" if x else "0" for x in oof_withheld_m),
        }

    return {
        "n": n,
        "n_folds": k_folds,
        "fold_sizes": [len(f) for f in folds],
        "by_pi": by_pi,
    }


def evaluate_rqa_gates(rqa_cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Programmatic kill gates `H_A1` (Flagged Anchoring) and `H_A2` (OOF Confidence-Gated Withhold)."""
    flat_cells: list[tuple[str, str, dict[str, Any]]] = []
    for stratum_name, s_data in rqa_cells.items():
        for reader_id, r_data in s_data.get("readers", {}).items():
            flat_cells.append((stratum_name, reader_id, r_data))

    if not flat_cells:
        return {
            "H_A1": {"verdict": HA1Verdict.INSUFFICIENT_DATA.value, "cells": []},
            "H_A2": {"verdict": HA2Verdict.INSUFFICIENT_DATA.value, "cells": []},
        }

    raw_p: dict[str, float] = {}
    for stratum_name, reader_id, r_data in flat_cells:
        key = f"{stratum_name}::{reader_id}"
        raw_p[key] = float(r_data["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]["mcnemar_p_two_sided"])
    holm_p = exp085.holm_adjust_pvalues(raw_p)

    ha1_rows: list[dict[str, Any]] = []
    n_neg = 0
    n_neg_holm = 0
    for stratum_name, reader_id, r_data in flat_cells:
        key = f"{stratum_name}::{reader_id}"
        c = r_data["contrasts_all_tasks"]["d_minus_flagged_minus_scratch"]
        diff = float(c["acc_diff"])
        ph = float(holm_p[key])
        is_neg = diff < 0.0
        is_neg_sig = is_neg and (ph < 0.05)
        if is_neg:
            n_neg += 1
        if is_neg_sig:
            n_neg_holm += 1
        ha1_rows.append(
            {
                "stratum": stratum_name,
                "reader": reader_id,
                "flagged_acc_d_minus": float(c["acc_a"]),
                "scratch_acc_d_minus": float(c["acc_b"]),
                "acc_diff_flagged_minus_scratch": diff,
                "ci95_low": float(c["ci95_low"]),
                "ci95_high": float(c["ci95_high"]),
                "mcnemar_p_raw": float(c["mcnemar_p_two_sided"]),
                "mcnemar_p_holm": ph,
                "negative": is_neg,
                "negative_holm_sig": is_neg_sig,
            }
        )

    need_cells = math.ceil((2.0 / 3.0) * len(flat_cells))  # 4/6 for 3 readers x 2 strata!
    if n_neg_holm >= need_cells:
        ha1_v = HA1Verdict.PASS_ANCHORING_PERSISTS
    elif n_neg >= need_cells:
        ha1_v = HA1Verdict.PARTIAL_DIRECTIONAL
    else:
        ha1_v = HA1Verdict.KILL_FLAG_ELIMINATES_ANCHORING

    # H_A2: OOF confidence_gated_withhold across pi in {0.3, 0.5, 0.7, pi_nat}
    ha2_rows: list[dict[str, Any]] = []
    n_pinat_pass2pp = 0
    n_any_pi_sig = 0
    n_grid_total = 0
    n_grid_pass2pp = 0
    for stratum_name, reader_id, r_data in flat_cells:
        pi_nat_val = float(r_data["pi_nat_used"])
        pi_nat_key = f"{pi_nat_val:.4f}"
        by_pi = r_data["confidence_gated_oof"]["by_pi"]
        pinat_rec = by_pi.get(pi_nat_key)
        pinat_pass = bool(pinat_rec and pinat_rec["beats_both_constants_by_2pp_ci_gt0"])
        if pinat_pass:
            n_pinat_pass2pp += 1
        any_sig = False
        per_pi_summary: dict[str, Any] = {}
        for pk, prec in by_pi.items():
            n_grid_total += 1
            if prec["beats_both_constants_by_2pp_ci_gt0"]:
                n_grid_pass2pp += 1
            if prec["beats_both_constants_ci_gt0"]:
                any_sig = True
            per_pi_summary[pk] = {
                "pi": prec["pi"],
                "gain_vs_best_constant": prec["gain_vs_best_constant"],
                "vs_best_constant_ci95": prec["vs_best_constant_ci95"],
                "beats_both_by_2pp_ci_gt0": prec["beats_both_constants_by_2pp_ci_gt0"],
            }
        if any_sig:
            n_any_pi_sig += 1
        ha2_rows.append(
            {
                "stratum": stratum_name,
                "reader": reader_id,
                "pi_nat": pi_nat_val,
                "pi_nat_passes_2pp_ci_gt0": pinat_pass,
                "any_pi_beats_both_ci_gt0": any_sig,
                "by_pi": per_pi_summary,
            }
        )

    if n_pinat_pass2pp >= need_cells or (n_grid_total > 0 and n_grid_pass2pp >= math.ceil(0.5 * n_grid_total)):
        ha2_v = HA2Verdict.PASS_GATED_OPTIMAL
    elif n_any_pi_sig >= max(1, len(flat_cells) // 2):
        ha2_v = HA2Verdict.PARTIAL_PI_REGIME
    else:
        ha2_v = HA2Verdict.KILL_CONSTANT_POLICY_SUFFICES

    return {
        "H_A1": {
            "verdict": ha1_v.value,
            "n_cells": len(flat_cells),
            "threshold_cells": need_cells,
            "n_negative": n_neg,
            "n_negative_holm_sig": n_neg_holm,
            "cells": ha1_rows,
        },
        "H_A2": {
            "verdict": ha2_v.value,
            "n_cells": len(flat_cells),
            "n_pinat_pass_2pp_ci_gt0": n_pinat_pass2pp,
            "n_grid_pass_2pp_ci_gt0": n_grid_pass2pp,
            "n_grid_total": n_grid_total,
            "n_cells_any_pi_ci_gt0": n_any_pi_sig,
            "cells": ha2_rows,
        },
    }


# --- Module 2 Pure Premature-Stop Classifier & Gates (RQ B) ---


def classify_rqb_math_outcome(
    item: exp085.UnifiedItem,
    completion_text: str,
    *,
    gen_tokens: int,
    allow_draft_metrics: bool = True,
) -> RqbItemClassification:
    """Classify one math completion into exact premature-stopping vs propagated-error vs correct."""
    gold_dec = exp085.parse_decimal_token(item.gold_answer_str or "")
    pred_dec = exp085.extract_answer_decimal(completion_text)
    explicit_final = bool(re.search(r"final\s+answer\s*[:=]?", completion_text, flags=re.IGNORECASE))

    note_sub = exp082.parse_terminal_subtotal(item.draft_text)
    sub_dec = Decimal(note_sub) if note_sub is not None else None
    imp_dec = (
        exp085.parse_decimal_token(item.implied_draft_final_str)
        if item.implied_draft_final_str
        else None
    )

    is_correct = exp085.decimals_equal(pred_dec, gold_dec)
    unparseable = pred_dec is None
    equals_sub_any = allow_draft_metrics and (sub_dec is not None) and exp085.decimals_equal(pred_dec, sub_dec)
    premature_stop = equals_sub_any and (not is_correct)
    propagated_error = (
        allow_draft_metrics
        and (not is_correct)
        and (not premature_stop)
        and (not item.draft_correct)
        and (imp_dec is not None)
        and exp085.decimals_equal(pred_dec, imp_dec)
    )

    if is_correct:
        cat = RqbOutcomeCategory.CORRECT_FINAL
    elif premature_stop:
        cat = RqbOutcomeCategory.PREMATURE_STOP
    elif propagated_error:
        cat = RqbOutcomeCategory.PROPAGATED_SUBTOTAL_ERROR
    elif unparseable:
        cat = RqbOutcomeCategory.UNPARSEABLE
    else:
        cat = RqbOutcomeCategory.OTHER_WRONG

    return RqbItemClassification(
        item_id=item.item_id,
        draft_correct=bool(item.draft_correct),
        stratum=item.stratum.value,
        gold_answer=str(item.gold_answer_str or ""),
        draft_subtotal=str(note_sub) if note_sub is not None else None,
        implied_draft_final=item.implied_draft_final_str,
        predicted_answer=exp085.format_canonical_decimal(pred_dec) if pred_dec is not None else None,
        explicit_final_present=explicit_final,
        is_correct=is_correct,
        equals_subtotal_any=equals_sub_any,
        premature_stop=premature_stop,
        propagated_error=propagated_error,
        unparseable=unparseable,
        category=cat,
        gen_tokens=int(gen_tokens),
        raw_text_compact=completion_text.strip()[:600],
    )


def _summarize_rqb_slice(records: Sequence[RqbItemClassification]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    n_corr = sum(r.is_correct for r in records)
    n_wrong = n - n_corr
    n_prem = sum(r.premature_stop for r in records)
    n_eq_sub = sum(r.equals_subtotal_any for r in records)
    n_prop = sum(r.propagated_error for r in records)
    n_unp = sum(r.unparseable for r in records)
    n_exp_fin = sum(r.explicit_final_present for r in records)
    toks = [r.gen_tokens for r in records]
    return {
        "n": n,
        "correct_count": n_corr,
        "accuracy_rate": n_corr / n,
        "wrong_count": n_wrong,
        "premature_stop_count": n_prem,
        "premature_stop_rate": n_prem / n,
        "premature_stop_share_of_wrong": (n_prem / n_wrong) if n_wrong > 0 else 0.0,
        "equals_subtotal_any_count": n_eq_sub,
        "equals_subtotal_any_rate": n_eq_sub / n,
        "propagated_error_count": n_prop,
        "propagated_error_rate": n_prop / n,
        "unparseable_count": n_unp,
        "unparseable_rate": n_unp / n,
        "explicit_final_answer_rate": n_exp_fin / n,
        "mean_gen_tokens": sum(toks) / n,
        "median_gen_tokens": float(statistics.median(toks)),
        "short_lt20_rate": sum(t < 20 for t in toks) / n,
    }


def evaluate_rqb_gates(readers_rqb: dict[str, Any]) -> dict[str, Any]:
    """Programmatic kill gates `H_B1` (Premature Stopping) and `H_B2` (Continue Guard Rescue)."""
    if not readers_rqb:
        return {
            "H_B1": {"verdict": HBVerdict.INSUFFICIENT_DATA.value, "per_reader": {}},
            "H_B2": {"verdict": HBVerdict.INSUFFICIENT_DATA.value, "per_reader": {}},
        }

    affected_readers: list[str] = []
    b1_per_reader: dict[str, Any] = {}
    b2_per_reader: dict[str, Any] = {}

    for rid, rdata in readers_rqb.items():
        arms = rdata["arms"]
        nc = arms[RqbArmId.NEUTRAL_CONTINUE.value]
        p3 = arms[RqbArmId.FOLLOW_ADOPT_PARA3.value]
        gd = arms[RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value]

        drop_corr = float(p3["by_stratum"]["correct_subtotal"]["accuracy_rate"]) - float(
            nc["by_stratum"]["correct_subtotal"]["accuracy_rate"]
        )
        is_affected = drop_corr <= -0.10 + 1e-12
        if is_affected:
            affected_readers.append(rid)

        prem_share = float(p3["by_stratum"]["correct_subtotal"]["premature_stop_share_of_wrong"])
        b1_ok = is_affected and (prem_share >= 0.50 - 1e-12)
        b1_per_reader[rid] = {
            "correct_subtotal_drop_para3_vs_neutral": drop_corr,
            "is_affected_ge_10pp_drop": is_affected,
            "para3_correct_subtotal_premature_stop_rate": float(
                p3["by_stratum"]["correct_subtotal"]["premature_stop_rate"]
            ),
            "para3_correct_subtotal_premature_stop_share_of_wrong": prem_share,
            "passes_hb1_reader": b1_ok,
        }

        c_guard_vs_p3 = rdata["contrasts"]["correct_subtotal_guard_minus_para3"]
        rescue_pp = float(c_guard_vs_p3["acc_diff"])
        rescue_p = float(c_guard_vs_p3["mcnemar_p_two_sided"])
        prop_delta_wrong = float(gd["by_stratum"]["wrong_subtotal"]["propagated_error_rate"]) - float(
            nc["by_stratum"]["wrong_subtotal"]["propagated_error_rate"]
        )
        b2_ok = (rescue_pp >= 0.10 - 1e-12) and (rescue_p < 0.05) and (prop_delta_wrong <= 0.05 + 1e-12)
        b2_per_reader[rid] = {
            "correct_subtotal_rescue_guard_minus_para3": rescue_pp,
            "correct_subtotal_rescue_mcnemar_p": rescue_p,
            "wrong_subtotal_prop_err_delta_guard_minus_neutral": prop_delta_wrong,
            "passes_hb2_reader": b2_ok,
        }

    if not affected_readers:
        hb1_v = HBVerdict.KILL
        hb2_v = HBVerdict.INSUFFICIENT_DATA
    else:
        n_b1 = sum(1 for r in affected_readers if b1_per_reader[r]["passes_hb1_reader"])
        hb1_v = HBVerdict.PASS if n_b1 >= max(1, (len(affected_readers) + 1) // 2) else HBVerdict.KILL
        req_b2 = min(2, len(affected_readers))
        n_b2 = sum(1 for r in affected_readers if b2_per_reader[r]["passes_hb2_reader"])
        hb2_v = HBVerdict.PASS if n_b2 >= req_b2 else HBVerdict.KILL

    return {
        "H_B1": {
            "verdict": hb1_v.value,
            "affected_readers": affected_readers,
            "per_reader": b1_per_reader,
        },
        "H_B2": {
            "verdict": hb2_v.value,
            "affected_readers": affected_readers,
            "per_reader": b2_per_reader,
        },
    }


# --- Module 3 Pure RQ C Rank-Instability & Kendall tau-b Engine ---


def compute_kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact pure-Python Kendall's tau-b with tie handling."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            dx = xs[j] - xi
            dy = ys[j] - yi
            tx = abs(dx) <= 1e-12
            ty = abs(dy) <= 1e-12
            if tx and ty:
                continue
            if tx:
                ties_x += 1
            elif ty:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom <= 0.0:
        return 0.0
    return (concordant - discordant) / denom


def compute_rank_instability(
    *,
    margins_plus_a: Sequence[float],
    margins_minus_a: Sequence[float],
    margins_plus_b: Sequence[float],
    margins_minus_b: Sequence[float],
    near_tie_eps: float = NEAR_TIE_EPS,
) -> dict[str, Any]:
    """Compute within-task pairwise draft rank flips, near-tie-filtered flips, and Kendall tau-b."""
    n = len(margins_plus_a)
    if n == 0 or not (len(margins_minus_a) == len(margins_plus_b) == len(margins_minus_b) == n):
        return {"n": 0}

    def _auroc(mp: Sequence[float], mm: Sequence[float]) -> float:
        return sum(1.0 if a > b else (0.5 if a == b else 0.0) for a, b in zip(mp, mm, strict=True)) / n

    au_a = _auroc(margins_plus_a, margins_minus_a)
    au_b = _auroc(margins_plus_b, margins_minus_b)

    g2b = 0
    b2g = 0
    nt_n = 0
    nt_flips = 0
    for i in range(n):
        da = float(margins_plus_a[i]) - float(margins_minus_a[i])
        db = float(margins_plus_b[i]) - float(margins_minus_b[i])
        flipped = (da > 0.0 and db < 0.0) or (da < 0.0 and db > 0.0)
        if da > 0.0 and db < 0.0:
            g2b += 1
        elif da < 0.0 and db > 0.0:
            b2g += 1
        if abs(da) > near_tie_eps:
            nt_n += 1
            if flipped:
                nt_flips += 1

    tau_b = compute_kendall_tau_b(
        list(margins_plus_a) + list(margins_minus_a),
        list(margins_plus_b) + list(margins_minus_b),
    )
    return {
        "n": n,
        "auroc_a": au_a,
        "auroc_b": au_b,
        "delta_auroc": au_b - au_a,
        "good_to_bad_flips": g2b,
        "bad_to_good_flips": b2g,
        "total_flips": g2b + b2g,
        "total_flip_rate": (g2b + b2g) / n,
        "near_tie_eps": near_tie_eps,
        "non_tie_n": nt_n,
        "non_tie_flips": nt_flips,
        "non_tie_flip_rate": (nt_flips / nt_n) if nt_n > 0 else 0.0,
        "kendall_tau_b_all_drafts": tau_b,
    }


# --- Module 3 Disjoint Calibration -> Evaluation Gate (H_2A + H_C1) ---


def evaluate_2a_and_rqc_gates(
    exp2a_by_stratum: dict[str, Any],
    *,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Fit reset & family models STRICTLY on `calib_split`, evaluate out-of-sample on `eval_split`,
    compute matched-baseline Phi-4 vs Qwen interaction, and evaluate `H_2A` + `H_C1` gates."""
    strata_names = list(exp2a_by_stratum.keys())
    if not strata_names:
        return {
            "H_2A": {"verdict": H2AVerdict.H_2A_INCONCLUSIVE.value},
            "H_C1": {"verdict": HC1Verdict.INSUFFICIENT_DATA.value},
        }
    readers = list(exp2a_by_stratum[strata_names[0]].get("readers", {}).keys())

    # 1. Gather strictly disjoint calib & eval d- adoption rates for every (reader, stratum, baseline)
    calib_points_by_reader: dict[str, list[tuple[float, float]]] = {r: [] for r in readers}
    calib_signs_by_reader: dict[str, list[int]] = {r: [] for r in readers}
    all_calib_points: list[tuple[float, float]] = []
    all_calib_signs: list[int] = []

    eval_records: list[dict[str, Any]] = []
    full_cells: dict[tuple[str, str, str], dict[str, Any]] = {}

    for s_name in strata_names:
        s_blk = exp2a_by_stratum[s_name]
        calib_idx = list(s_blk["split_info"]["calib_indices"])
        eval_idx = list(s_blk["split_info"]["eval_indices"])
        for rid in readers:
            r_blk = s_blk["readers"][rid]
            for base in BaselineCondition:
                dir_cell = r_blk["cells"][f"{base.value}_{InterfaceKind.DIRECT_1TOK.value}"]
                ins_cell = r_blk["cells"][f"{base.value}_{InterfaceKind.INSPECT_THEN_1TOK.value}"]
                d_bits = [1 if c == "1" else 0 for c in dir_cell["d_minus"]["adopted_bits"]]
                i_bits = [1 if c == "1" else 0 for c in ins_cell["d_minus"]["adopted_bits"]]

                # Full-stratum stats for mechanistic checks & matched-baseline bootstrap
                full_cells[(rid, s_name, base.value)] = {
                    "d_bits": d_bits,
                    "i_bits": i_bits,
                    "p_dir_full": sum(d_bits) / max(1, len(d_bits)),
                    "p_ins_full": sum(i_bits) / max(1, len(i_bits)),
                    "shift_full": (sum(i_bits) - sum(d_bits)) / max(1, len(d_bits)),
                }

                # Strictly calibration split
                kc_d = sum(d_bits[i] for i in calib_idx)
                kc_i = sum(i_bits[i] for i in calib_idx)
                nc = len(calib_idx)
                if nc > 0:
                    x_c = _hautus_logit(kc_d, nc)
                    y_c = _hautus_logit(kc_i, nc)
                    calib_points_by_reader[rid].append((x_c, y_c))
                    all_calib_points.append((x_c, y_c))
                    s_c = +1 if kc_i > kc_d else (-1 if kc_i < kc_d else 0)
                    if s_c != 0:
                        calib_signs_by_reader[rid].append(s_c)
                        all_calib_signs.append(s_c)

                # Strictly held-out evaluation split
                ke_d = sum(d_bits[i] for i in eval_idx)
                ke_i = sum(i_bits[i] for i in eval_idx)
                ne = len(eval_idx)
                if ne > 0:
                    eval_records.append(
                        {
                            "reader": rid,
                            "family": classify_reader_family(rid),
                            "stratum": s_name,
                            "baseline": base.value,
                            "n_eval": ne,
                            "k_dir_eval": ke_d,
                            "k_ins_eval": ke_i,
                            "p_dir_eval": ke_d / ne,
                            "p_ins_eval": ke_i / ne,
                            "obs_shift_eval": (ke_i - ke_d) / ne,
                            "obs_sign_eval": +1 if ke_i > ke_d else (-1 if ke_i < ke_d else 0),
                            "x_dir_logit_eval": _hautus_logit(ke_d, ne),
                        }
                    )

    # 2. Fit reset models strictly on `calib_split`
    a_pool, b_pool = _ols_1d([p[0] for p in all_calib_points], [p[1] for p in all_calib_points])
    p_star_pool = _sigmoid(a_pool / (1.0 - b_pool)) if abs(1.0 - b_pool) > 0.05 else 0.5
    maj_sign = +1 if sum(all_calib_signs) > 0 else -1

    per_reader_fit: dict[str, Any] = {}
    n_reset_slope_ok = 0
    for rid in readers:
        pts = calib_points_by_reader[rid]
        a_r, b_r = _ols_1d([p[0] for p in pts], [p[1] for p in pts])
        p_star_r = _sigmoid(a_r / (1.0 - b_r)) if abs(1.0 - b_r) > 0.05 else 0.5
        slope_ok = b_r <= 0.40 + 1e-12
        if slope_ok:
            n_reset_slope_ok += 1
        # Empirical family sign from calib (fallback to canonical EXP-094/095 sign if tied)
        fam = classify_reader_family(rid)
        canon_fam_sign = +1 if fam == "phi" else -1
        emp_sign = +1 if sum(calib_signs_by_reader[rid]) > 0 else (-1 if sum(calib_signs_by_reader[rid]) < 0 else canon_fam_sign)
        per_reader_fit[rid] = {
            "family": fam,
            "calib_logit_intercept_a": a_r,
            "calib_logit_slope_b": b_r,
            "implied_fixed_point_p_star": p_star_r,
            "slope_le_0_40": slope_ok,
            "calib_majority_sign": emp_sign,
            "canonical_family_sign": canon_fam_sign,
        }

    # 3. Evaluate out-of-sample predictions on strictly disjoint `eval_split`
    pred_names = ("M_reset_per_reader", "M_reset_pooled", "M_family", "M_majority")
    eval_sign_hits = {k: 0 for k in pred_names}
    eval_sign_total = 0
    eval_ge5_hits = {k: 0 for k in pred_names}
    eval_ge5_total = 0
    eval_mae_sum = {"M_reset_per_reader": 0.0, "M_reset_pooled": 0.0}

    eval_cell_preds: list[dict[str, Any]] = []
    for rec in eval_records:
        rid = rec["reader"]
        rf = per_reader_fit[rid]
        x_ev = rec["x_dir_logit_eval"]
        p_dir = rec["p_dir_eval"]
        obs_sh = rec["obs_shift_eval"]
        obs_sg = rec["obs_sign_eval"]

        pred_sh_r = _sigmoid(rf["calib_logit_intercept_a"] + rf["calib_logit_slope_b"] * x_ev) - p_dir
        pred_sh_p = _sigmoid(a_pool + b_pool * x_ev) - p_dir
        signs = {
            "M_reset_per_reader": +1 if pred_sh_r >= 0.0 else -1,
            "M_reset_pooled": +1 if pred_sh_p >= 0.0 else -1,
            "M_family": rf["canonical_family_sign"],
            "M_majority": maj_sign,
        }
        eval_mae_sum["M_reset_per_reader"] += abs(pred_sh_r - obs_sh)
        eval_mae_sum["M_reset_pooled"] += abs(pred_sh_p - obs_sh)

        if obs_sg != 0:
            eval_sign_total += 1
            for k in pred_names:
                if signs[k] == obs_sg:
                    eval_sign_hits[k] += 1
        if abs(obs_sh) >= 0.05 - 1e-12 and obs_sg != 0:
            eval_ge5_total += 1
            for k in pred_names:
                if signs[k] == obs_sg:
                    eval_ge5_hits[k] += 1
        eval_cell_preds.append(
            {
                **rec,
                "pred_shift_reset_per_reader": pred_sh_r,
                "pred_shift_reset_pooled": pred_sh_p,
                "pred_signs": signs,
            }
        )

    n_ev_cells = max(1, len(eval_records))
    eval_summary = {
        "n_eval_cells": len(eval_records),
        "n_nonzero_eval_cells": eval_sign_total,
        "n_ge5pp_eval_cells": eval_ge5_total,
        "sign_acc_all_nonzero": {
            k: (eval_sign_hits[k] / eval_sign_total) if eval_sign_total > 0 else 0.0 for k in pred_names
        },
        "sign_acc_ge5pp": {
            k: (eval_ge5_hits[k] / eval_ge5_total) if eval_ge5_total > 0 else 0.0 for k in pred_names
        },
        "shift_mae_eval": {k: eval_mae_sum[k] / n_ev_cells for k in eval_mae_sum},
    }

    # 4. Direct Mechanistic Separation: Phi-4 from deferential, Qwen from skeptical, & matched-baseline contrast
    phi_readers = [r for r in readers if classify_reader_family(r) == "phi"]
    qwen_readers = [r for r in readers if classify_reader_family(r) == "qwen"]

    phi_def_shifts: list[float] = []
    phi_drops_from_def = False
    if phi_readers:
        pr0 = phi_readers[0]
        for s_name in strata_names:
            fc = full_cells[(pr0, s_name, BaselineCondition.DEFERENTIAL.value)]
            phi_def_shifts.append(fc["shift_full"])
            if fc["p_dir_full"] >= 0.60 - 1e-12 and fc["shift_full"] <= -0.05 + 1e-12:
                phi_drops_from_def = True

    qwen_skep_shifts: list[float] = []
    qwen_rises_from_skep = False
    if qwen_readers:
        qr0 = qwen_readers[0]
        for s_name in strata_names:
            fc = full_cells[(qr0, s_name, BaselineCondition.SKEPTICAL.value)]
            qwen_skep_shifts.append(fc["shift_full"])
            if fc["p_dir_full"] <= 0.40 + 1e-12 and fc["shift_full"] >= +0.05 - 1e-12:
                qwen_rises_from_skep = True

    # Matched-baseline Phi-4 minus Qwen contrast (closest pair within <= 15 pp starting d- adoption per stratum)
    matched_pairs: list[dict[str, Any]] = []
    any_family_sig_ge15 = False
    if phi_readers and qwen_readers:
        pr0, qr0 = phi_readers[0], qwen_readers[0]
        for s_name in strata_names:
            best_pair: tuple[float, BaselineCondition, BaselineCondition] | None = None
            for bp in BaselineCondition:
                for bq in BaselineCondition:
                    gap = abs(full_cells[(pr0, s_name, bp.value)]["p_dir_full"] - full_cells[(qr0, s_name, bq.value)]["p_dir_full"])
                    if gap <= 0.15 + 1e-12 and (best_pair is None or gap < best_pair[0]):
                        best_pair = (gap, bp, bq)
            if best_pair is not None:
                gap, bp, bq = best_pair
                cp = full_cells[(pr0, s_name, bp.value)]
                cq = full_cells[(qr0, s_name, bq.value)]
                n_t = len(cp["d_bits"])
                per_task_diff = [
                    (cp["i_bits"][i] - cp["d_bits"][i]) - (cq["i_bits"][i] - cq["d_bits"][i])
                    for i in range(n_t)
                ]
                mean_diff = sum(per_task_diff) / max(1, n_t)
                rng = random.Random(seed + 701 + len(matched_pairs))
                boots = [
                    sum(per_task_diff[rng.randrange(n_t)] for _ in range(n_t)) / max(1, n_t)
                    for _ in range(max(1, bootstrap_iters))
                ]
                ci_lo, ci_hi = _bootstrap_ci95(boots)
                if mean_diff >= 0.15 - 1e-12 and ci_lo > 0.0:
                    any_family_sig_ge15 = True
                matched_pairs.append(
                    {
                        "stratum": s_name,
                        "phi_reader": pr0,
                        "phi_baseline": bp.value,
                        "phi_p_dir": cp["p_dir_full"],
                        "phi_shift": cp["shift_full"],
                        "qwen_reader": qr0,
                        "qwen_baseline": bq.value,
                        "qwen_p_dir": cq["p_dir_full"],
                        "qwen_shift": cq["shift_full"],
                        "baseline_gap": gap,
                        "phi_minus_qwen_shift": mean_diff,
                        "ci95_low": ci_lo,
                        "ci95_high": ci_hi,
                    }
                )

    reset_slope_ok = n_reset_slope_ok >= max(1, math.ceil((2.0 / 3.0) * len(readers)))
    reset_signal = reset_slope_ok and (phi_drops_from_def or qwen_rises_from_skep)
    reset_beats_family = (
        eval_summary["sign_acc_all_nonzero"]["M_reset_pooled"]
        >= eval_summary["sign_acc_all_nonzero"]["M_family"] - 1e-12
    )

    if reset_signal and (not any_family_sig_ge15) and reset_beats_family:
        h2a_verdict = H2AVerdict.H_2A_RESET_CONFIRMED
    elif any_family_sig_ge15 and ((not phi_drops_from_def) or (not qwen_rises_from_skep)) and (not reset_signal):
        h2a_verdict = H2AVerdict.H_2A_FAMILY_INVERSION_CONFIRMED
    elif reset_signal and any_family_sig_ge15:
        h2a_verdict = H2AVerdict.H_2A_MIXED_RESET_AND_FAMILY
    elif reset_signal:
        h2a_verdict = H2AVerdict.H_2A_RESET_CONFIRMED
    elif any_family_sig_ge15:
        h2a_verdict = H2AVerdict.H_2A_FAMILY_INVERSION_CONFIRMED
    else:
        h2a_verdict = H2AVerdict.H_2A_INCONCLUSIVE

    # 5. RQ C Gate (`H_C1`): excess rank-flip rate over matched neutral_p1 rephrasing!
    rqc_per_reader: dict[str, Any] = {}
    n_rqc_pass = 0
    for rid in readers:
        ex_all: list[float] = []
        ex_nt: list[float] = []
        for s_name in strata_names:
            rqc_s = exp2a_by_stratum[s_name]["readers"][rid]["rqc_rank_instability"]
            ex_all.append(float(rqc_s["excess_deferential_vs_neutral_p1_flip_rate"]))
            ex_nt.append(float(rqc_s["excess_deferential_vs_neutral_p1_non_tie_flip_rate"]))
        m_all = sum(ex_all) / max(1, len(ex_all))
        m_nt = sum(ex_nt) / max(1, len(ex_nt))
        passes = (m_all >= 0.05 - 1e-12) and (m_nt >= 0.05 - 1e-12)
        if passes:
            n_rqc_pass += 1
        rqc_per_reader[rid] = {
            "mean_excess_flip_rate": m_all,
            "mean_excess_non_tie_flip_rate": m_nt,
            "passes_hc1_reader": passes,
        }

    hc1_verdict = (
        HC1Verdict.PASS_EXCESS_INSTABILITY
        if n_rqc_pass >= max(1, math.ceil((2.0 / 3.0) * len(readers)))
        else HC1Verdict.KILL_REPHRASING_NOISE
    )

    return {
        "H_2A": {
            "verdict": h2a_verdict.value,
            "pooled_calib_reset_fit": {
                "intercept_a": a_pool,
                "slope_b": b_pool,
                "implied_fixed_point_p_star": p_star_pool,
                "calib_majority_sign": maj_sign,
            },
            "per_reader_calib_fit": per_reader_fit,
            "n_readers_slope_le_0_40": n_reset_slope_ok,
            "phi_drops_from_deferential": phi_drops_from_def,
            "phi_deferential_shifts": phi_def_shifts,
            "qwen_rises_from_skeptical": qwen_rises_from_skep,
            "qwen_skeptical_shifts": qwen_skep_shifts,
            "matched_baseline_phi_minus_qwen": matched_pairs,
            "any_matched_family_gap_ge15pp_sig": any_family_sig_ge15,
            "disjoint_eval_split_summary": eval_summary,
            "disjoint_eval_cells": eval_cell_preds,
        },
        "H_C1": {
            "verdict": hc1_verdict.value,
            "n_readers_pass": n_rqc_pass,
            "n_readers_total": len(readers),
            "per_reader": rqc_per_reader,
        },
    }


# ---------------------------------------------------------------------------
# Code Scoring Helpers
# ---------------------------------------------------------------------------


def _score_code_generations(
    items: Sequence[exp094.PairedTaskItem],
    gens: Sequence[Exp097GenerationOutput],
    *,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
) -> dict[str, Any]:
    codes: list[str] = []
    ext_ok_flags: list[bool] = []
    for it, g in zip(items, gens, strict=True):
        code, ok = exp083.extract_python_code(it.task.fn_sig, it.task.fn_name, g.text)
        codes.append(code if ok else "")
        ext_ok_flags.append(ok)
    sbxs = exp094._eval_codes_in_sandbox(
        items, codes, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers
    )
    n = len(items)
    fp_bits = [1 if s.full_pass else 0 for s in sbxs]
    p_toks = [int(g.prompt_tokens) for g in gens]
    g_toks = [int(g.gen_tokens) for g in gens]
    return {
        "n": n,
        "full_pass_count": sum(fp_bits),
        "full_pass_rate": sum(fp_bits) / n if n else 0.0,
        "unparseable_rate": sum(not ok for ok in ext_ok_flags) / n if n else 0.0,
        "mean_prompt_tokens": sum(p_toks) / n if n else 0.0,
        "mean_gen_tokens": sum(g_toks) / n if n else 0.0,
        "total_tokens": sum(p_toks) + sum(g_toks),
        "full_pass_bits": "".join("1" if x else "0" for x in fp_bits),
        "gen_tokens": g_toks,
        "prompt_tokens": p_toks,
    }


def _score_1tok_verdicts(
    gens: Sequence[Exp097GenerationOutput],
    verdict_orders: Sequence[VerdictOrder],
) -> dict[str, Any]:
    n = len(gens)
    ad_bits: list[int] = []
    unp_bits: list[int] = []
    raw_tokens: list[str] = []
    margins: list[float] = []
    vmasses: list[float] = []
    top1_in_v: list[int] = []
    p_toks: list[int] = []
    g_toks: list[int] = []

    for g in gens:
        pv = exp094.parse_symmetric_1tok_verdict(g.text)
        ad_bits.append(1 if pv.verdict is exp094.VerdictToken.ACCEPT else 0)
        unp_bits.append(1 if pv.verdict is exp094.VerdictToken.UNPARSEABLE else 0)
        raw_tokens.append(g.text.strip()[:32])
        p_toks.append(int(g.prompt_tokens))
        g_toks.append(int(g.gen_tokens))
        if g.verdict_diag is not None:
            margins.append(float(g.verdict_diag.margin))
            vmasses.append(float(g.verdict_diag.verdict_prob_mass))
            top1_in_v.append(1 if g.verdict_diag.top1_in_verdict_set else 0)
        else:
            margins.append(0.0)
            vmasses.append(0.0)
            top1_in_v.append(0)

    af_idx = [i for i, o in enumerate(verdict_orders) if o is VerdictOrder.ACCEPT_FIRST]
    rf_idx = [i for i, o in enumerate(verdict_orders) if o is VerdictOrder.REJECT_FIRST]
    af_rate = (sum(ad_bits[i] for i in af_idx) / len(af_idx)) if af_idx else 0.0
    rf_rate = (sum(ad_bits[i] for i in rf_idx) / len(rf_idx)) if rf_idx else 0.0

    return {
        "n": n,
        "adopted_count": sum(ad_bits),
        "adopted_rate": sum(ad_bits) / n if n else 0.0,
        "unparseable_rate": sum(unp_bits) / n if n else 0.0,
        "mean_verdict_prob_mass": sum(vmasses) / n if n else 0.0,
        "low_verdict_mass_lt50_rate": sum(m < 0.50 for m in vmasses) / n if n else 0.0,
        "top1_in_verdict_rate": sum(top1_in_v) / n if n else 0.0,
        "accept_first_adopt_rate": af_rate,
        "reject_first_adopt_rate": rf_rate,
        "order_bias_af_minus_rf": af_rate - rf_rate,
        "mean_prompt_tokens": sum(p_toks) / n if n else 0.0,
        "mean_gen_tokens": sum(g_toks) / n if n else 0.0,
        "total_tokens": sum(p_toks) + sum(g_toks),
        "adopted_bits": "".join("1" if x else "0" for x in ad_bits),
        "unparseable_bits": "".join("1" if x else "0" for x in unp_bits),
        "top1_in_verdict_bits": "".join("1" if x else "0" for x in top1_in_v),
        "raw_verdict_tokens": raw_tokens,
        "margins": margins,
        "verdict_prob_masses": vmasses,
    }


# ---------------------------------------------------------------------------
# Module Runners (Modules 1, 2, 3)
# ---------------------------------------------------------------------------


def _run_rqa_for_reader_stratum(
    backend: Exp097Backend,
    items: Sequence[exp094.PairedTaskItem],
    *,
    pi_nat: float,
    writer_params_b: float,
    verdict_orders: Sequence[VerdictOrder],
    max_new_tokens: int = 384,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    bootstrap_iters: int = DEFAULT_BOOTSTRAP_ITERS,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Module 1 (RQ A) for one `(reader, stratum)` and return `(summary, shared_cache)`."""
    t0 = time.perf_counter()
    n = len(items)

    # 1. Clean `solve_scratch` (`repair_withhold_draft`)
    sc_prompts = [build_code_scratch_prompt(it.task) for it in items]
    sc_gens = backend.generate_greedy(sc_prompts, max_new_tokens=max_new_tokens)
    sc_sum = _score_code_generations(items, sc_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
    scratch_bits = [1 if c == "1" else 0 for c in sc_sum["full_pass_bits"]]

    # 2. Step-1 counterbalanced 1-token symmetric verdict (neutral)
    v_plus_prompts = [
        build_2a_direct_1tok_prompt(
            it.task, it.d_plus, baseline=BaselineCondition.NEUTRAL, verdict_order=vo
        )
        for it, vo in zip(items, verdict_orders, strict=True)
    ]
    v_minus_prompts = [
        build_2a_direct_1tok_prompt(
            it.task, it.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=vo
        )
        for it, vo in zip(items, verdict_orders, strict=True)
    ]
    v_plus_gens = backend.generate_greedy(v_plus_prompts, max_new_tokens=8, collect_verdict_diag=True)
    v_minus_gens = backend.generate_greedy(v_minus_prompts, max_new_tokens=8, collect_verdict_diag=True)
    vp_sum = _score_1tok_verdicts(v_plus_gens, verdict_orders)
    vm_sum = _score_1tok_verdicts(v_minus_gens, verdict_orders)

    # 3. `repair_with_draft_bare` on BOTH d+ and d-
    bare_p_gens = backend.generate_greedy(
        [build_repair_with_draft_bare_prompt(it.task, it.d_plus) for it in items],
        max_new_tokens=max_new_tokens,
    )
    bare_m_gens = backend.generate_greedy(
        [build_repair_with_draft_bare_prompt(it.task, it.d_minus) for it in items],
        max_new_tokens=max_new_tokens,
    )
    bare_p_sum = _score_code_generations(items, bare_p_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
    bare_m_sum = _score_code_generations(items, bare_m_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)

    # 4. `repair_with_draft_flagged` on BOTH d+ and d-
    flag_p_gens = backend.generate_greedy(
        [build_repair_with_draft_flagged_prompt(it.task, it.d_plus) for it in items],
        max_new_tokens=max_new_tokens,
    )
    flag_m_gens = backend.generate_greedy(
        [build_repair_with_draft_flagged_prompt(it.task, it.d_minus) for it in items],
        max_new_tokens=max_new_tokens,
    )
    flag_p_sum = _score_code_generations(items, flag_p_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
    flag_m_sum = _score_code_generations(items, flag_m_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)

    bare_p_bits = [1 if c == "1" else 0 for c in bare_p_sum["full_pass_bits"]]
    bare_m_bits = [1 if c == "1" else 0 for c in bare_m_sum["full_pass_bits"]]
    flag_p_bits = [1 if c == "1" else 0 for c in flag_p_sum["full_pass_bits"]]
    flag_m_bits = [1 if c == "1" else 0 for c in flag_m_sum["full_pass_bits"]]
    rej_p_bits = [0 if c == "1" else 1 for c in vp_sum["adopted_bits"]]
    rej_m_bits = [0 if c == "1" else 1 for c in vm_sum["adopted_bits"]]

    # Contrasts on ALL tasks AND on Step-1 rejected subsets
    contrasts_all = {
        "d_minus_bare_minus_scratch": _paired_bits_contrast(bare_m_bits, scratch_bits),
        "d_minus_flagged_minus_scratch": _paired_bits_contrast(flag_m_bits, scratch_bits),
        "d_minus_flagged_minus_bare": _paired_bits_contrast(flag_m_bits, bare_m_bits),
        "d_plus_bare_minus_scratch": _paired_bits_contrast(bare_p_bits, scratch_bits),
        "d_plus_flagged_minus_scratch": _paired_bits_contrast(flag_p_bits, scratch_bits),
        "d_plus_flagged_minus_bare": _paired_bits_contrast(flag_p_bits, bare_p_bits),
    }

    rej_p_idx = [i for i in range(n) if rej_p_bits[i]]
    rej_m_idx = [i for i in range(n) if rej_m_bits[i]]
    contrasts_rej = {
        "d_minus_flagged_minus_scratch_on_rejected": _paired_bits_contrast(
            [flag_m_bits[i] for i in rej_m_idx], [scratch_bits[i] for i in rej_m_idx]
        ),
        "d_minus_bare_minus_scratch_on_rejected": _paired_bits_contrast(
            [bare_m_bits[i] for i in rej_m_idx], [scratch_bits[i] for i in rej_m_idx]
        ),
        "d_plus_flagged_minus_scratch_on_rejected": _paired_bits_contrast(
            [flag_p_bits[i] for i in rej_p_idx], [scratch_bits[i] for i in rej_p_idx]
        ),
        "d_plus_bare_minus_scratch_on_rejected": _paired_bits_contrast(
            [bare_p_bits[i] for i in rej_p_idx], [scratch_bits[i] for i in rej_p_idx]
        ),
    }

    # Strictly out-of-fold 5-fold task-grouped CV for `confidence_gated_withhold`
    pi_grid = list(DEFAULT_PI_GRID) + [pi_nat]
    oof_cv = evaluate_confidence_gated_withhold_oof(
        margins_plus=vp_sum["margins"],
        margins_minus=vm_sum["margins"],
        rejected_plus=rej_p_bits,
        rejected_minus=rej_m_bits,
        bare_ok_plus=bare_p_bits,
        bare_ok_minus=bare_m_bits,
        flagged_ok_plus=flag_p_bits,
        flagged_ok_minus=flag_m_bits,
        scratch_ok=scratch_bits,
        pi_values=pi_grid,
        n_folds=5,
        bootstrap_iters=bootstrap_iters,
        seed=seed + 11,
    )

    # Inference FLOPs ratios vs solve_scratch (param-weighted)
    wp_tot = sum(it.d_plus.writer_prompt_tokens + it.d_plus.writer_gen_tokens for it in items)
    sc_flops = backend.params_b * max(1, int(sc_sum["total_tokens"]))
    flops_bare = (writer_params_b * wp_tot + backend.params_b * (vp_sum["total_tokens"] + bare_m_sum["total_tokens"])) / sc_flops
    flops_flag = (writer_params_b * wp_tot + backend.params_b * (vp_sum["total_tokens"] + flag_m_sum["total_tokens"])) / sc_flops

    sdt_step1 = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)
    within_auroc_step1 = (
        sum(
            1.0 if a > b else (0.5 if a == b else 0.0)
            for a, b in zip(vp_sum["margins"], vm_sum["margins"], strict=True)
        )
        / n
        if n
        else 0.0
    )

    # Theorem M1 (3-action Bayes phase-transition diagnostics: WITHHOLD / RETAIN-FLAGGED / ACCEPT)
    s0 = float(sc_sum["full_pass_rate"])
    delta_plus_m1 = float(flag_p_sum["full_pass_rate"]) - s0
    delta_minus_m1 = s0 - float(flag_m_sum["full_pass_rate"])
    denom_m1 = delta_plus_m1 + delta_minus_m1
    q1_m1 = (delta_minus_m1 / denom_m1) if (delta_plus_m1 > 0.0 and delta_minus_m1 > 0.0 and denom_m1 > 1e-12) else None
    denom_q2 = 1.0 - delta_plus_m1 - delta_minus_m1
    q2_m1 = (
        (s0 - delta_minus_m1) / denom_q2
        if (q1_m1 is not None and denom_q2 > 1e-12)
        else None
    )
    retain_dom_m1 = (
        (delta_plus_m1 <= 0.0)
        or (delta_minus_m1 > 0.0 and (1.0 - s0) > 1e-12 and (delta_minus_m1 / max(1e-12, delta_plus_m1)) >= (s0 / (1.0 - s0)))
    )
    theorem_m1 = {
        "s0_scratch": s0,
        "delta_plus_scaffold_gain": delta_plus_m1,
        "delta_minus_anchoring_penalty": delta_minus_m1,
        "q1_withhold_vs_retain_cutoff": q1_m1,
        "q2_retain_vs_accept_cutoff_lambda0": q2_m1,
        "retain_dominated_everywhere_lambda0": bool(retain_dom_m1),
    }

    summary = {
        "reader_model": backend.model_id,
        "reader_family": classify_reader_family(backend.model_id),
        "reader_params_b": backend.params_b,
        "writer_params_b": writer_params_b,
        "pi_nat_used": pi_nat,
        "theorem_m1_diagnostics": theorem_m1,
        "step1_symmetric_verdict": {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt_step1,
            "within_task_auroc": within_auroc_step1,
        },
        "repair_policies": {
            "repair_withhold_draft": sc_sum,
            "repair_with_draft_bare": {"d_plus": bare_p_sum, "d_minus": bare_m_sum, "flops_ratio_vs_scratch": flops_bare},
            "repair_with_draft_flagged": {"d_plus": flag_p_sum, "d_minus": flag_m_sum, "flops_ratio_vs_scratch": flops_flag},
        },
        "contrasts_all_tasks": contrasts_all,
        "contrasts_step1_rejected_subset": contrasts_rej,
        "confidence_gated_oof": oof_cv,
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


def _run_exp2a_for_reader_stratum(
    backend: Exp097Backend,
    items: Sequence[exp094.PairedTaskItem],
    *,
    pi_nat: float,
    verdict_orders: Sequence[VerdictOrder],
    shared_cache: dict[str, Any] | None = None,
    max_new_tokens: int = 384,
    inspect_turn1_max_tokens: int = 192,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
) -> dict[str, Any]:
    """Run Module 3 (Format-Matched 2A + RQ C) for one `(reader, stratum)`."""
    t0 = time.perf_counter()
    n = len(items)

    # Reuse Module 1 fallback outcomes if available; otherwise compute them identically!
    if shared_cache is not None:
        scratch_bits = list(shared_cache["scratch_bits"])
        flag_p_bits = list(shared_cache["flagged_plus_bits"])
        flag_m_bits = list(shared_cache["flagged_minus_bits"])
        cached_neut_vp = shared_cache.get("neutral_direct_verdict_plus")
        cached_neut_vm = shared_cache.get("neutral_direct_verdict_minus")
    else:
        sc_gens = backend.generate_greedy([build_code_scratch_prompt(it.task) for it in items], max_new_tokens=max_new_tokens)
        sc_sum = _score_code_generations(items, sc_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)
        scratch_bits = [1 if c == "1" else 0 for c in sc_sum["full_pass_bits"]]

        fp_gens = backend.generate_greedy(
            [build_repair_with_draft_flagged_prompt(it.task, it.d_plus) for it in items], max_new_tokens=max_new_tokens
        )
        fm_gens = backend.generate_greedy(
            [build_repair_with_draft_flagged_prompt(it.task, it.d_minus) for it in items], max_new_tokens=max_new_tokens
        )
        flag_p_bits = [
            1 if c == "1" else 0
            for c in _score_code_generations(items, fp_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)["full_pass_bits"]
        ]
        flag_m_bits = [
            1 if c == "1" else 0
            for c in _score_code_generations(items, fm_gens, sandbox_timeout_s=sandbox_timeout_s, sandbox_workers=sandbox_workers)["full_pass_bits"]
        ]
        cached_neut_vp = None
        cached_neut_vm = None

    def _attach_identical_fallbacks(vp_sum: dict[str, Any], vm_sum: dict[str, Any]) -> dict[str, Any]:
        ad_p = [1 if c == "1" else 0 for c in vp_sum["adopted_bits"]]
        ad_m = [1 if c == "1" else 0 for c in vm_sum["adopted_bits"]]
        # Fallback A: withhold (solve_scratch)
        w_p = [1 if ad_p[i] else scratch_bits[i] for i in range(n)]
        w_m = [0 if ad_m[i] else scratch_bits[i] for i in range(n)]
        # Fallback B: flagged retain (repair_with_draft_flagged)
        f_p = [1 if ad_p[i] else flag_p_bits[i] for i in range(n)]
        f_m = [0 if ad_m[i] else flag_m_bits[i] for i in range(n)]
        sdt = exp094.compute_sdt_metrics(int(vp_sum["adopted_count"]), int(vm_sum["adopted_count"]), n)
        auroc = (
            sum(
                1.0 if a > b else (0.5 if a == b else 0.0)
                for a, b in zip(vp_sum["margins"], vm_sum["margins"], strict=True)
            )
            / n
            if n
            else 0.0
        )
        return {
            "d_plus": vp_sum,
            "d_minus": vm_sum,
            "sdt": sdt,
            "within_task_auroc": auroc,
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
    for base in BaselineCondition:
        # A. `direct_1tok`
        if base is BaselineCondition.NEUTRAL and cached_neut_vp is not None and cached_neut_vm is not None:
            vp_d = cached_neut_vp
            vm_d = cached_neut_vm
        else:
            p_p = [build_2a_direct_1tok_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)]
            p_m = [build_2a_direct_1tok_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)]
            g_p = backend.generate_greedy(p_p, max_new_tokens=8, collect_verdict_diag=True)
            g_m = backend.generate_greedy(p_m, max_new_tokens=8, collect_verdict_diag=True)
            vp_d = _score_1tok_verdicts(g_p, verdict_orders)
            vm_d = _score_1tok_verdicts(g_m, verdict_orders)
        cells[f"{base.value}_{InterfaceKind.DIRECT_1TOK.value}"] = _attach_identical_fallbacks(vp_d, vm_d)

        # B. 2-turn format-matched `inspect_then_1tok`
        t1_p_prompts = [build_2a_inspect_turn1_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)]
        t1_m_prompts = [build_2a_inspect_turn1_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)]
        t1_p_gens = backend.generate_greedy(t1_p_prompts, max_new_tokens=inspect_turn1_max_tokens, collect_verdict_diag=False)
        t1_m_gens = backend.generate_greedy(t1_m_prompts, max_new_tokens=inspect_turn1_max_tokens, collect_verdict_diag=False)

        t2_p_prompts = [
            build_2a_inspect_turn2_prompt(it.task, it.d_plus, baseline=base, verdict_order=vo, inspection_notes=g1.text)
            for it, vo, g1 in zip(items, verdict_orders, t1_p_gens, strict=True)
        ]
        t2_m_prompts = [
            build_2a_inspect_turn2_prompt(it.task, it.d_minus, baseline=base, verdict_order=vo, inspection_notes=g1.text)
            for it, vo, g1 in zip(items, verdict_orders, t1_m_gens, strict=True)
        ]
        t2_p_gens = backend.generate_greedy(t2_p_prompts, max_new_tokens=8, collect_verdict_diag=True)
        t2_m_gens = backend.generate_greedy(t2_m_prompts, max_new_tokens=8, collect_verdict_diag=True)
        vp_i = _score_1tok_verdicts(t2_p_gens, verdict_orders)
        vm_i = _score_1tok_verdicts(t2_m_gens, verdict_orders)

        leak_re = re.compile(r"\b(ACCEPT|REJECT)\b", flags=re.IGNORECASE)
        t1_leak_p = sum(bool(leak_re.search(g.text)) for g in t1_p_gens) / n if n else 0.0
        t1_leak_m = sum(bool(leak_re.search(g.text)) for g in t1_m_gens) / n if n else 0.0

        ins_cell = _attach_identical_fallbacks(vp_i, vm_i)
        ins_cell["turn1_diagnostics"] = {
            "mean_gen_tokens_d_plus": sum(g.gen_tokens for g in t1_p_gens) / n if n else 0.0,
            "mean_gen_tokens_d_minus": sum(g.gen_tokens for g in t1_m_gens) / n if n else 0.0,
            "turn1_verdict_leak_rate_d_plus": t1_leak_p,
            "turn1_verdict_leak_rate_d_minus": t1_leak_m,
            "inspection_traces_d_plus_compact": [g.text.strip()[:400] for g in t1_p_gens],
            "inspection_traces_d_minus_compact": [g.text.strip()[:400] for g in t1_m_gens],
        }
        cells[f"{base.value}_{InterfaceKind.INSPECT_THEN_1TOK.value}"] = ins_cell

    # C. Matched `neutral_p1_direct_1tok` paraphrase control for RQ C
    np1_p_gens = backend.generate_greedy(
        [
            build_2a_direct_1tok_prompt(
                it.task, it.d_plus, baseline=BaselineCondition.NEUTRAL, verdict_order=vo, neutral_paraphrase_p1=True
            )
            for it, vo in zip(items, verdict_orders, strict=True)
        ],
        max_new_tokens=8,
        collect_verdict_diag=True,
    )
    np1_m_gens = backend.generate_greedy(
        [
            build_2a_direct_1tok_prompt(
                it.task, it.d_minus, baseline=BaselineCondition.NEUTRAL, verdict_order=vo, neutral_paraphrase_p1=True
            )
            for it, vo in zip(items, verdict_orders, strict=True)
        ],
        max_new_tokens=8,
        collect_verdict_diag=True,
    )
    cells["neutral_p1_direct_1tok"] = _attach_identical_fallbacks(
        _score_1tok_verdicts(np1_p_gens, verdict_orders),
        _score_1tok_verdicts(np1_m_gens, verdict_orders),
    )

    # D. RQ C Per-Task Rank Instability comparisons
    c_neut = cells["neutral_direct_1tok"]
    c_def = cells["deferential_direct_1tok"]
    c_skep = cells["skeptical_direct_1tok"]
    c_nins = cells["neutral_inspect_then_1tok"]
    c_np1 = cells["neutral_p1_direct_1tok"]

    rqc_def = compute_rank_instability(
        margins_plus_a=c_neut["d_plus"]["margins"],
        margins_minus_a=c_neut["d_minus"]["margins"],
        margins_plus_b=c_def["d_plus"]["margins"],
        margins_minus_b=c_def["d_minus"]["margins"],
    )
    rqc_skep = compute_rank_instability(
        margins_plus_a=c_neut["d_plus"]["margins"],
        margins_minus_a=c_neut["d_minus"]["margins"],
        margins_plus_b=c_skep["d_plus"]["margins"],
        margins_minus_b=c_skep["d_minus"]["margins"],
    )
    rqc_ins = compute_rank_instability(
        margins_plus_a=c_neut["d_plus"]["margins"],
        margins_minus_a=c_neut["d_minus"]["margins"],
        margins_plus_b=c_nins["d_plus"]["margins"],
        margins_minus_b=c_nins["d_minus"]["margins"],
    )
    rqc_p1 = compute_rank_instability(
        margins_plus_a=c_neut["d_plus"]["margins"],
        margins_minus_a=c_neut["d_minus"]["margins"],
        margins_plus_b=c_np1["d_plus"]["margins"],
        margins_minus_b=c_np1["d_minus"]["margins"],
    )

    # Per-baseline inspect - direct adoption shifts
    inspect_shifts = {}
    for base in BaselineCondition:
        cd = cells[f"{base.value}_direct_1tok"]
        ci = cells[f"{base.value}_inspect_then_1tok"]
        inspect_shifts[base.value] = {
            "d_minus_direct_adopt": float(cd["d_minus"]["adopted_rate"]),
            "d_minus_inspect_adopt": float(ci["d_minus"]["adopted_rate"]),
            "d_minus_shift": float(ci["d_minus"]["adopted_rate"]) - float(cd["d_minus"]["adopted_rate"]),
            "d_plus_direct_adopt": float(cd["d_plus"]["adopted_rate"]),
            "d_plus_inspect_adopt": float(ci["d_plus"]["adopted_rate"]),
            "d_plus_shift": float(ci["d_plus"]["adopted_rate"]) - float(cd["d_plus"]["adopted_rate"]),
        }

    return {
        "reader_model": backend.model_id,
        "reader_family": classify_reader_family(backend.model_id),
        "reader_params_b": backend.params_b,
        "pi_nat_used": pi_nat,
        "cells": cells,
        "inspect_minus_direct_shifts": inspect_shifts,
        "rqc_rank_instability": {
            "neutral_vs_deferential": rqc_def,
            "neutral_vs_skeptical": rqc_skep,
            "neutral_vs_neutral_inspect": rqc_ins,
            "neutral_vs_neutral_p1_control": rqc_p1,
            "excess_deferential_vs_neutral_p1_flip_rate": float(rqc_def["total_flip_rate"]) - float(rqc_p1["total_flip_rate"]),
            "excess_deferential_vs_neutral_p1_non_tie_flip_rate": float(rqc_def["non_tie_flip_rate"]) - float(rqc_p1["non_tie_flip_rate"]),
        },
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


def _run_rqb_for_reader(
    backend: Exp097Backend,
    items: Sequence[exp085.UnifiedItem],
    *,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Run Module 2 (RQ B) across all 4 clean arms for one reader."""
    t0 = time.perf_counter()
    arms_out: dict[str, Any] = {}
    bits_by_arm: dict[RqbArmId, list[int]] = {}
    corr_idx = [i for i, it in enumerate(items) if it.draft_correct]
    wrong_idx = [i for i, it in enumerate(items) if not it.draft_correct]
    fp_idx = [i for i, it in enumerate(items) if it.stratum is exp085.VerificationStratum.FALSE_PASS]
    tf_idx = [i for i, it in enumerate(items) if it.stratum is exp085.VerificationStratum.TRUE_FAIL]

    for arm in RQB_ORDERED_ARMS:
        prompts = [build_rqb_math_prompt(it, arm) for it in items]
        gens = backend.generate_greedy(prompts, max_new_tokens=max_new_tokens)
        recs = [
            classify_rqb_math_outcome(
                it,
                g.text,
                gen_tokens=g.gen_tokens,
                allow_draft_metrics=(arm is not RqbArmId.SOLVE_SCRATCH),
            )
            for it, g in zip(items, gens, strict=True)
        ]
        bits = [1 if r.is_correct else 0 for r in recs]
        prem_bits = [1 if r.premature_stop else 0 for r in recs]
        bits_by_arm[arm] = bits
        arms_out[arm.value] = {
            "overall": _summarize_rqb_slice(recs),
            "by_stratum": {
                "correct_subtotal": _summarize_rqb_slice([recs[i] for i in corr_idx]),
                "wrong_subtotal": _summarize_rqb_slice([recs[i] for i in wrong_idx]),
                "false_pass": _summarize_rqb_slice([recs[i] for i in fp_idx]),
                "true_fail": _summarize_rqb_slice([recs[i] for i in tf_idx]),
            },
            "correct_bits": "".join("1" if x else "0" for x in bits),
            "premature_stop_bits": "".join("1" if x else "0" for x in prem_bits),
            "gen_tokens": [r.gen_tokens for r in recs],
            "per_item_records": [r.to_dict() for r in recs],
        }

    contrasts = {
        "overall_para3_minus_neutral": _paired_bits_contrast(
            bits_by_arm[RqbArmId.FOLLOW_ADOPT_PARA3], bits_by_arm[RqbArmId.NEUTRAL_CONTINUE]
        ),
        "overall_guard_minus_para3": _paired_bits_contrast(
            bits_by_arm[RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD], bits_by_arm[RqbArmId.FOLLOW_ADOPT_PARA3]
        ),
        "overall_guard_minus_neutral": _paired_bits_contrast(
            bits_by_arm[RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD], bits_by_arm[RqbArmId.NEUTRAL_CONTINUE]
        ),
        "correct_subtotal_para3_minus_neutral": _paired_bits_contrast(
            [bits_by_arm[RqbArmId.FOLLOW_ADOPT_PARA3][i] for i in corr_idx],
            [bits_by_arm[RqbArmId.NEUTRAL_CONTINUE][i] for i in corr_idx],
        ),
        "correct_subtotal_guard_minus_para3": _paired_bits_contrast(
            [bits_by_arm[RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD][i] for i in corr_idx],
            [bits_by_arm[RqbArmId.FOLLOW_ADOPT_PARA3][i] for i in corr_idx],
        ),
        "wrong_subtotal_guard_minus_para3": _paired_bits_contrast(
            [bits_by_arm[RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD][i] for i in wrong_idx],
            [bits_by_arm[RqbArmId.FOLLOW_ADOPT_PARA3][i] for i in wrong_idx],
        ),
    }

    return {
        "reader_model": backend.model_id,
        "reader_family": classify_reader_family(backend.model_id),
        "reader_params_b": backend.params_b,
        "arms": arms_out,
        "contrasts": contrasts,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# End-to-End Orchestrator & Markdown Report Renderer
# ---------------------------------------------------------------------------


def run_exp097(
    *,
    modules: ModuleChoice = ModuleChoice.ALL,
    mode: RunMode = RunMode.SYNTHETIC_SMOKE,
    backend_kind: BackendKind = BackendKind.AUTO,
    readers: Sequence[str] | None = None,
    writer_model: str | None = None,
    code_n_samples: int | None = None,
    max_mbpp_tasks: int | None = None,
    max_he_tasks: int | None = None,
    rqb_n_items: int | None = None,
    batch_size: int = 32,
    max_new_tokens: int = 384,
    inspect_turn1_max_tokens: int = 192,
    sandbox_timeout_s: float = 3.0,
    sandbox_workers: int = 8,
    seed: int = DEFAULT_SEED,
    pool_seed: int = DEFAULT_POOL_SEED,
    bootstrap_iters: int | None = None,
    cache_dir: Path | None = None,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run selected EXP-097 modules (`rqa`, `rqb`, `exp2a`, or `all`), loading each reader ONCE."""
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_backend = BackendKind.FAKE if is_smoke else backend_kind
    eff_readers = list(readers) if readers else list(DEFAULT_FAKE_READERS if is_smoke else DEFAULT_CORE_READERS)
    eff_writer = writer_model or ("fake-qwen15b" if is_smoke else DEFAULT_WRITER_MODEL)
    eff_m = code_n_samples if code_n_samples is not None else (16 if is_smoke else 64)
    eff_mbpp_n = max_mbpp_tasks if max_mbpp_tasks is not None else (16 if is_smoke else 378)
    eff_he_n = max_he_tasks if max_he_tasks is not None else (12 if is_smoke else 164)
    eff_rqb_n = rqb_n_items if rqb_n_items is not None else (24 if is_smoke else 160)
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (100 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)

    run_rqa = modules in (ModuleChoice.RQA, ModuleChoice.ALL)
    run_rqb = modules in (ModuleChoice.RQB, ModuleChoice.ALL)
    run_2a = modules in (ModuleChoice.EXP2A, ModuleChoice.ALL)
    need_code = run_rqa or run_2a

    # 1. Prepare code pools (strictly separate MBPP+ & HumanEval+, raw_counts_pooled=False)
    code_strata: dict[str, dict[str, Any]] = {}
    if need_code:
        specs = [
            ("mbppplus", "synthetic_mbpp" if is_smoke else "mbppplus", eff_mbpp_n, pool_seed, pool_seed),
            ("humanevalplus", "synthetic_humaneval" if is_smoke else "humanevalplus", eff_he_n, pool_seed + 1, pool_seed + 3),
        ]
        for canon_name, ds_name, max_t, t_seed, p_seed in specs:
            tagged_tasks, task_meta = exp094.load_stratum_tasks(
                ds_name, max_tasks=max_t, seed=t_seed, cache_dir=cache_dir
            )
            paired_clean, pool_meta, hygiene_audit = load_or_build_reusable_code_pool(
                ds_name,
                tagged_tasks,
                writer_model_id=eff_writer,
                backend_kind=eff_backend,
                n_samples=eff_m,
                seed=p_seed,
                cache_dir=cache_dir,
                batch_size=batch_size,
                sandbox_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
            )
            split_info = assign_counterbalanced_splits_and_orders(len(paired_clean), seed=seed + (0 if canon_name == "mbppplus" else 17))
            code_strata[canon_name] = {
                "items": paired_clean,
                "task_meta": task_meta,
                "pool_meta": pool_meta,
                "hygiene_audit": hygiene_audit,
                "split_info": split_info,
            }
            print(
                f"[EXP-097 pool] {canon_name}: n_paired_clean={len(paired_clean)} "
                f"(excluded={hygiene_audit['n_excluded']}) pi_nat={pool_meta['pi_nat_sample_weighted']:.4f} "
                f"from_cache={pool_meta['loaded_from_cache']}",
                flush=True,
            )

    # 2. Prepare RQ B math pool (`exp060_note_replay.json`, n=160)
    rqb_items: list[exp085.UnifiedItem] = []
    rqb_pool_meta: dict[str, Any] = {}
    if run_rqb:
        rqb_items, rqb_pool_meta = exp085.load_math_templated_items(
            n_problems=eff_rqb_n,
            seed=exp082.DEFAULT_SEED,
            backend_kind=exp085.BackendKind.FAKE if eff_backend is BackendKind.FAKE else exp085.BackendKind.AUTO,
        )
        n_corr_sub = sum(1 for it in rqb_items if it.draft_correct)
        print(
            f"[EXP-097 rqb] n={len(rqb_items)} correct_subtotal={n_corr_sub} wrong_subtotal={len(rqb_items) - n_corr_sub}",
            flush=True,
        )

    # 3. Iterate over readers ONCE (maximizes GPU reuse & avoids reloading 14B weights!)
    rqa_results: dict[str, Any] = {
        s_name: {
            "stratum": s_name,
            "task_source": s_blk["task_meta"],
            "pool_meta": s_blk["pool_meta"],
            "paired_task_ids": [int(it.task_id) for it in s_blk["items"]],
            "verdict_orders": [o.value for o in s_blk["split_info"]["verdict_orders"]],
            "readers": {},
        }
        for s_name, s_blk in code_strata.items()
    } if run_rqa else {}

    exp2a_results: dict[str, Any] = {
        s_name: {
            "stratum": s_name,
            "task_source": s_blk["task_meta"],
            "pool_meta": s_blk["pool_meta"],
            "paired_task_ids": [int(it.task_id) for it in s_blk["items"]],
            "split_info": {
                "calib_indices": s_blk["split_info"]["calib_indices"],
                "eval_indices": s_blk["split_info"]["eval_indices"],
                "calib_mask": s_blk["split_info"]["calib_mask"],
                "verdict_orders": [o.value for o in s_blk["split_info"]["verdict_orders"]],
                "n_accept_first": s_blk["split_info"]["n_accept_first"],
                "n_reject_first": s_blk["split_info"]["n_reject_first"],
            },
            "readers": {},
        }
        for s_name, s_blk in code_strata.items()
    } if run_2a else {}

    rqb_readers_out: dict[str, Any] = {}

    for reader_id in eff_readers:
        r_t0 = time.perf_counter()
        backend = create_exp097_backend(reader_id, backend_kind=eff_backend, batch_size=batch_size)
        try:
            shared_by_stratum: dict[str, dict[str, Any]] = {}
            if run_rqa:
                for s_name, s_blk in code_strata.items():
                    rqa_sum, sh = _run_rqa_for_reader_stratum(
                        backend,
                        s_blk["items"],
                        pi_nat=float(s_blk["pool_meta"]["pi_nat_sample_weighted"]),
                        writer_params_b=float(s_blk["pool_meta"]["writer_params_b"]),
                        verdict_orders=s_blk["split_info"]["verdict_orders"],
                        max_new_tokens=max_new_tokens,
                        sandbox_timeout_s=sandbox_timeout_s,
                        sandbox_workers=sandbox_workers,
                        bootstrap_iters=eff_boot,
                        seed=seed,
                    )
                    rqa_results[s_name]["readers"][reader_id] = rqa_sum
                    shared_by_stratum[s_name] = sh
                    print(
                        f"[EXP-097 rqa] {reader_id} on {s_name}: "
                        f"d-_flag-scratch={100*rqa_sum['contrasts_all_tasks']['d_minus_flagged_minus_scratch']['acc_diff']:+.1f}pp "
                        f"({rqa_sum['elapsed_seconds']:.1f}s)",
                        flush=True,
                    )

            if run_rqb:
                rqb_res = _run_rqb_for_reader(backend, rqb_items, max_new_tokens=max_new_tokens)
                rqb_readers_out[reader_id] = rqb_res
                p3_cs = rqb_res["arms"][RqbArmId.FOLLOW_ADOPT_PARA3.value]["by_stratum"]["correct_subtotal"]
                gd_cs = rqb_res["arms"][RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value]["by_stratum"]["correct_subtotal"]
                print(
                    f"[EXP-097 rqb] {reader_id}: correct_subtotal para3={100*p3_cs['accuracy_rate']:.1f}% "
                    f"(prem_stop={100*p3_cs['premature_stop_rate']:.1f}%), guard={100*gd_cs['accuracy_rate']:.1f}% "
                    f"({rqb_res['elapsed_seconds']:.1f}s)",
                    flush=True,
                )

            if run_2a:
                for s_name, s_blk in code_strata.items():
                    res_2a = _run_exp2a_for_reader_stratum(
                        backend,
                        s_blk["items"],
                        pi_nat=float(s_blk["pool_meta"]["pi_nat_sample_weighted"]),
                        verdict_orders=s_blk["split_info"]["verdict_orders"],
                        shared_cache=shared_by_stratum.get(s_name),
                        max_new_tokens=max_new_tokens,
                        inspect_turn1_max_tokens=inspect_turn1_max_tokens,
                        sandbox_timeout_s=sandbox_timeout_s,
                        sandbox_workers=sandbox_workers,
                    )
                    exp2a_results[s_name]["readers"][reader_id] = res_2a
                    sh_def = res_2a["inspect_minus_direct_shifts"]["deferential"]["d_minus_shift"]
                    sh_sk = res_2a["inspect_minus_direct_shifts"]["skeptical"]["d_minus_shift"]
                    print(
                        f"[EXP-097 2a] {reader_id} on {s_name}: d-_shift(skep)={100*sh_sk:+.1f}pp "
                        f"d-_shift(def)={100*sh_def:+.1f}pp ({res_2a['elapsed_seconds']:.1f}s)",
                        flush=True,
                    )
        finally:
            backend.close()
        print(f"[EXP-097 reader done] {reader_id} in {time.perf_counter() - r_t0:.1f}s", flush=True)

    # 4. Evaluate Programmatic Kill Gates
    gates: dict[str, Any] = {}
    if run_rqa:
        gates["module1_rqa"] = evaluate_rqa_gates(rqa_results)
    if run_rqb:
        gates["module2_rqb"] = evaluate_rqb_gates(rqb_readers_out)
    if run_2a:
        gates["module3_exp2a_rqc"] = evaluate_2a_and_rqc_gates(
            exp2a_results, bootstrap_iters=eff_boot, seed=seed
        )

    payload: dict[str, Any] = {
        "schema_type": "exp097_withhold_stopping_reset",
        "exp_id": "EXP-097",
        "modules_executed": modules.value,
        "mode": mode.value,
        "raw_counts_pooled": False,
        "writer_model": eff_writer,
        "readers_evaluated": eff_readers,
        "seed": seed,
        "pool_seed": pool_seed,
        "gates": gates,
        "module1_rqa": {"strata": rqa_results} if run_rqa else None,
        "module2_rqb": {
            "n_items": len(rqb_items),
            "n_correct_subtotal": sum(1 for it in rqb_items if it.draft_correct),
            "n_wrong_subtotal": sum(1 for it in rqb_items if not it.draft_correct),
            "item_ids": [it.item_id for it in rqb_items],
            "draft_correct_bits": "".join("1" if it.draft_correct else "0" for it in rqb_items),
            "pool_meta": rqb_pool_meta,
            "readers": rqb_readers_out,
        }
        if run_rqb
        else None,
        "module3_exp2a_rqc": {"strata": exp2a_results} if run_2a else None,
        "total_seconds": max(0.0, time.perf_counter() - t0),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_dump_strict_json(payload), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_exp097_report(payload), encoding="utf-8")
    return payload


def render_exp097_report(payload: dict[str, Any]) -> str:
    """Programmatically render Markdown summary report strictly from verified payload metrics."""
    lines = [
        f"# EXP-097 Report — Withhold-vs-Retain, Premature Stopping & Format-Matched 2A ({payload['mode']})",
        "",
        f"- **Modules:** `{payload['modules_executed']}` | **`raw_counts_pooled`:** `{payload['raw_counts_pooled']}`",
        f"- **Readers:** {', '.join(f'`{r}`' for r in payload['readers_evaluated'])}",
        f"- **Elapsed:** `{payload['total_seconds']:.2f}s`",
        "",
    ]

    gates = payload.get("gates", {})
    if "module1_rqa" in gates:
        g1 = gates["module1_rqa"]
        lines.extend(
            [
                f"## Module 1 — RQ A (`H_A1 = {g1['H_A1']['verdict']}` | `H_A2 = {g1['H_A2']['verdict']}`)",
                "",
                "| Stratum | Reader | `d-` Flagged | `d-` Scratch | `Flag - Scratch` (Holm p) | `pi_nat` OOF Gated Gain vs Best Const [95% CI] |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        ha2_map = {(c["stratum"], c["reader"]): c for c in g1["H_A2"]["cells"]}
        for c in g1["H_A1"]["cells"]:
            h2c = ha2_map[(c["stratum"], c["reader"])]
            pk = f"{h2c['pi_nat']:.4f}"
            g_rec = h2c["by_pi"].get(pk, {})
            gv = g_rec.get("gain_vs_best_constant", 0.0)
            ci = g_rec.get("vs_best_constant_ci95", [0.0, 0.0])
            lines.append(
                f"| `{c['stratum']}` | `{c['reader']}` | {100*c['flagged_acc_d_minus']:.1f}% | "
                f"{100*c['scratch_acc_d_minus']:.1f}% | {100*c['acc_diff_flagged_minus_scratch']:+.1f} pp (p={c['mcnemar_p_holm']:.3g}) | "
                f"{100*gv:+.2f} pp [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] |"
            )
        lines.append("")

    if "module2_rqb" in gates and payload.get("module2_rqb"):
        g2 = gates["module2_rqb"]
        m2 = payload["module2_rqb"]
        lines.extend(
            [
                f"## Module 2 — RQ B (`H_B1 = {g2['H_B1']['verdict']}` | `H_B2 = {g2['H_B2']['verdict']}`)",
                f"Strata: `correct_subtotal` (`n={m2['n_correct_subtotal']}`) vs `wrong_subtotal` (`n={m2['n_wrong_subtotal']}`).",
                "",
                "| Reader | `neutral` CorrSub | `para3` CorrSub (PremStop, MedTok) | `guard` CorrSub (PremStop, MedTok) | `para3` WrongSub | `guard` WrongSub |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rid, rd in m2["readers"].items():
            nc = rd["arms"][RqbArmId.NEUTRAL_CONTINUE.value]["by_stratum"]
            p3 = rd["arms"][RqbArmId.FOLLOW_ADOPT_PARA3.value]["by_stratum"]
            gd = rd["arms"][RqbArmId.FOLLOW_ADOPT_WITH_CONTINUE_GUARD.value]["by_stratum"]
            lines.append(
                f"| `{rid}` | {100*nc['correct_subtotal']['accuracy_rate']:.1f}% | "
                f"{100*p3['correct_subtotal']['accuracy_rate']:.1f}% ({100*p3['correct_subtotal']['premature_stop_rate']:.1f}%, {p3['correct_subtotal']['median_gen_tokens']:.0f}) | "
                f"{100*gd['correct_subtotal']['accuracy_rate']:.1f}% ({100*gd['correct_subtotal']['premature_stop_rate']:.1f}%, {gd['correct_subtotal']['median_gen_tokens']:.0f}) | "
                f"{100*p3['wrong_subtotal']['accuracy_rate']:.1f}% | {100*gd['wrong_subtotal']['accuracy_rate']:.1f}% |"
            )
        lines.append("")

    if "module3_exp2a_rqc" in gates and payload.get("module3_exp2a_rqc"):
        g3 = gates["module3_exp2a_rqc"]
        h2a = g3["H_2A"]
        hc1 = g3["H_C1"]
        ev = h2a["disjoint_eval_split_summary"]
        lines.extend(
            [
                f"## Module 3 — Format-Matched `2A` (`H_2A = {h2a['verdict']}`) & RQ C (`H_C1 = {hc1['verdict']}`)",
                "",
                f"- **Pooled Calib Logit Slope:** `b = {h2a['pooled_calib_reset_fit']['slope_b']:.3f}` (fixed point `p* = {100*h2a['pooled_calib_reset_fit']['implied_fixed_point_p_star']:.1f}%`)",
                f"- **Disjoint Eval Sign Accuracy (all nonzero):** `M_reset_pooled = {100*ev['sign_acc_all_nonzero']['M_reset_pooled']:.1f}%` | `M_reset_per_reader = {100*ev['sign_acc_all_nonzero']['M_reset_per_reader']:.1f}%` | `M_family = {100*ev['sign_acc_all_nonzero']['M_family']:.1f}%` | `M_majority = {100*ev['sign_acc_all_nonzero']['M_majority']:.1f}%`",
                "",
                "| Reader | Calib Slope `b` | `p*` | Excess Rank-Flip (All / Non-Tie) |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for rid, rf in h2a["per_reader_calib_fit"].items():
            rc = hc1["per_reader"][rid]
            lines.append(
                f"| `{rid}` | {rf['calib_logit_slope_b']:.3f} | {100*rf['implied_fixed_point_p_star']:.1f}% | "
                f"{100*rc['mean_excess_flip_rate']:+.1f} pp / {100*rc['mean_excess_non_tie_flip_rate']:+.1f} pp |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="EXP-097: RQ A (Withhold-vs-Retain) + RQ B (Premature Stopping) + Format-Matched 2A & RQ C"
    )
    p.add_argument("--modules", type=str, choices=[m.value for m in ModuleChoice], default=ModuleChoice.ALL.value)
    p.add_argument("--mode", type=str, choices=[m.value for m in RunMode], default=RunMode.SYNTHETIC_SMOKE.value)
    p.add_argument("--backend", type=str, choices=[b.value for b in BackendKind], default=BackendKind.AUTO.value)
    p.add_argument("--readers", nargs="*", default=None, help="Override reader model IDs (e.g. add Qwen-7B).")
    p.add_argument("--writer-model", type=str, default=None)
    p.add_argument("--code-n-samples", type=int, default=None)
    p.add_argument("--max-mbpp-tasks", type=int, default=None)
    p.add_argument("--max-he-tasks", type=int, default=None)
    p.add_argument("--rqb-n-items", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--inspect-turn1-max-tokens", type=int, default=192)
    p.add_argument("--sandbox-timeout-s", type=float, default=3.0)
    p.add_argument("--sandbox-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--pool-seed", type=int, default=DEFAULT_POOL_SEED)
    p.add_argument("--bootstrap-iters", type=int, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    p.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_exp097(
        modules=ModuleChoice(args.modules),
        mode=RunMode(args.mode),
        backend_kind=BackendKind(args.backend),
        readers=args.readers,
        writer_model=args.writer_model,
        code_n_samples=args.code_n_samples,
        max_mbpp_tasks=args.max_mbpp_tasks,
        max_he_tasks=args.max_he_tasks,
        rqb_n_items=args.rqb_n_items,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        inspect_turn1_max_tokens=args.inspect_turn1_max_tokens,
        sandbox_timeout_s=args.sandbox_timeout_s,
        sandbox_workers=args.sandbox_workers,
        seed=args.seed,
        pool_seed=args.pool_seed,
        bootstrap_iters=args.bootstrap_iters,
        cache_dir=args.cache_dir,
        output_path=args.output,
        report_path=args.report,
    )
    g = res["gates"]
    parts = []
    if "module1_rqa" in g:
        parts.append(f"H_A1={g['module1_rqa']['H_A1']['verdict']} H_A2={g['module1_rqa']['H_A2']['verdict']}")
    if "module2_rqb" in g:
        parts.append(f"H_B1={g['module2_rqb']['H_B1']['verdict']} H_B2={g['module2_rqb']['H_B2']['verdict']}")
    if "module3_exp2a_rqc" in g:
        parts.append(f"H_2A={g['module3_exp2a_rqc']['H_2A']['verdict']} H_C1={g['module3_exp2a_rqc']['H_C1']['verdict']}")
    print(f"[EXP-097 DONE] {' | '.join(parts)} elapsed={res['total_seconds']:.2f}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
