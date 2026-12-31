#!/usr/bin/env python3
"""EXP-103: Local Exact-Logprobs + Dual-Format Parity Bridge (`Qwen2.5-32B-Instruct` &
`Mistral-Small-24B-Instruct-2501`) on Exact `n=72` LiveCodeBench (`hard+medium`) Pool.

$0.00 FREE Rackmutt local GPU execution ONLY (`CS-541866.siuc` A100 80GB / `an21.siue`).
ZERO paid API calls (ZERO Anthropic, ZERO Kaggle, ZERO Nebius, ZERO Mistral API).

Core design (addressing Codex gpt-6.3-astra Round 13 Q1 Rank 3 & Major #4):
  - Target Pool: Exact `EXP-101` LiveCodeBench `v1..v6` `hard+medium` paired pool
    (`exp101_hard_pool_v1v6_nebius.json`, `n = 72`: `49 medium`, `23 hard`, `pi_nat = 0.5674`).
  - Models (`bf16`, exact Tekken V7 chat-template fallback + `_should_add_special_tokens`
    double-BOS `<s><s>` guard + adaptive OOM batch halving):
      1. `Qwen/Qwen2.5-32B-Instruct` (safe batch <= 4)
      2. `mistralai/Mistral-Small-24B-Instruct-2501` (safe batch <= 8)
  - Module 1 (LCB Repair Decomposition + Non-Oracle Mitigation, `$0.00`!):
      W (`repair_withhold_draft`), B (`repair_with_draft_bare`), S (`repair_status_only`),
      F (`repair_with_draft_flagged`), and `M_inconclusive` (evidence-conditioned
      Keep / Localized Edit / Rewrite selective preservation).
      Evaluates all-task & rejected-subset contrasts, difficulty strata (`hard` vs `medium`),
      end-to-end final accuracy against ALL THREE baselines (`W`, `B`, `F`), realized paired
      oracle headroom on the rejected subset, exact-logprobs 5-fold OOF withholding, and
      draft preservation rates.
  - Module 2 (Dual-Format Parity Check — Codex Major #4!):
      Runs BOTH formats on the EXACT same `n=72` items x `3` baselines (`skeptical`, `neutral`,
      `deferential`) x 50/50 counterbalanced `ACCEPT_FIRST` / `REJECT_FIRST`, sharing the exact
      same Turn-1 inspection bullets across both formats (zero Turn-1 variance confound!):
        - Format A (`exact_1tok`): Exact step-0 1-token logprobs (`direct_1tok` vs
          `inspect_then_1tok`, `verdict_prob_mass`, `top1_in_verdict_rate`, margin AUROC,
          matched-FPR operating-point diagnostic).
        - Format B (`structured_json`): Matched structured-JSON `{"verdict": "ACCEPT"|"REJECT"}`
          (`direct_json` vs `inspect_then_json`, raw + strict `both_parseable` metrics).
      Directly tests whether EXP-101's positive LCB inspection flip is genuine task complexity,
      a capability x complexity interaction, or a structured-JSON format artifact!
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp100_mistral_evalplus as exp100
from scripts import exp101_hard_coding_frontier as exp101
from scripts import exp102_decomposed_mitigation as exp102

DEFAULT_SEED = 2103
DEFAULT_BOOTSTRAP_ITERS = 2000
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_INPUT_LENGTH = 3072
DEFAULT_MAX_NEW_TOKENS_CODE = 1024
DEFAULT_INSPECT_TURN1_MAX_TOKENS = 192
DEFAULT_VERDICT_1TOK_MAX_TOKENS = 8
DEFAULT_VERDICT_JSON_MAX_TOKENS = 24
DEFAULT_SANDBOX_TIMEOUT_S = 2.0
DEFAULT_PI_GRID = (0.3, 0.5, 0.7)

DEFAULT_LCB_POOL_PATH = Path(
    "/home/spinoza/.gemini/antigravity-cli/brain/49894d27-6529-41f2-8c28-076d7578b602/scratch/exp101_hard_pool_v1v6_nebius.json"
)
DEFAULT_CHECKPOINT_PATH = Path("/dev/shm/exp103_checkpoints/exp103_local_calls.jsonl")

DEFAULT_LOCAL_MODELS = (
    "Qwen/Qwen2.5-32B-Instruct",
    "mistralai/Mistral-Small-24B-Instruct-2501",
)
DEFAULT_FAKE_MODELS = (
    "fake-qwen2.5-32b-lcb",
    "fake-mistral-small-24b-lcb",
)


class RunMode(str, Enum):
    DRY_RUN = "dry_run"
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class LocalBackend(str, Enum):
    HF = "hf"
    FAKE = "fake"


class H103FormatParityVerdict(str, Enum):
    COMPLEXITY_DRIVEN_BOTH_POSITIVE = "COMPLEXITY_DRIVEN_BOTH_POSITIVE"
    CAPABILITY_SPLIT_BOTH_CONSERVATIVE = "CAPABILITY_SPLIT_BOTH_CONSERVATIVE"
    FORMAT_ARTIFACT_JSON_DIVERGENCE = "FORMAT_ARTIFACT_JSON_DIVERGENCE"
    MIXED_OR_INCONCLUSIVE = "MIXED_OR_INCONCLUSIVE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class H103MitigationVerdict(str, Enum):
    PASS_LOCAL_LCB_MITIGATION = "PASS_LOCAL_LCB_MITIGATION"
    PARTIAL_MITIGATION = "PARTIAL_MITIGATION"
    KILL_MITIGATION_FAILS = "KILL_MITIGATION_FAILS"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


def safe_lcb_batch_size(model_id: str, requested_batch_size: int) -> int:
    """Cap HF batch size conservatively for 80GB A100 bf16 at 3072-token LCB context."""
    req = max(1, int(requested_batch_size))
    low = model_id.lower()
    if "32b" in low or "30b" in low:
        return min(req, 4)
    if "24b" in low or "22b" in low:
        return min(req, 8)
    return req


# ---------------------------------------------------------------------------
# LCB Prompt Builders for Arm S (`status_only`) & `M_inconclusive`
# ---------------------------------------------------------------------------


def build_hard_status_only_prompt(
    task: exp101.HardCodingTask,
    draft: exp101.HardCodingDraft,
) -> exp097.Exp097Prompt:
    """LCB Arm S (`Status-only`): exact `B` system & `Candidate draft:` heading + factual status line.

    ZERO bug presupposition (`bug`, `flawed`, `broken`, `diagnose`, `rewrite from scratch`).
    """
    io_inst = exp101._lcb_code_instruction(task)
    sys_txt = f"You are a concise, expert competitive Python programmer. {io_inst}"
    badge = exp102.STATUS_ONLY_BADGE
    fin_txt = (
        "Review the candidate draft above, preserve or revise it as needed to satisfy the "
        f"specification, edge cases, and constraints. {io_inst}"
    )
    spec = exp101.build_lcb_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    return exp097.Exp097Prompt(
        arm_id="repair_status_only",
        item_id=task.task_id,
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}\n\n{badge}\n\nCandidate draft:\n```python\n{code_s}\n```\n\n{fin_txt}",
        scaffold_text=f"{sys_txt}\n{badge}\nCandidate draft:\n{fin_txt}",
        badge_line=badge,
        is_neutral=True,
        domain="code_hard",
    )


def build_hard_mitigation_inconclusive_prompt(
    task: exp101.HardCodingTask,
    draft: exp101.HardCodingDraft,
) -> exp097.Exp097Prompt:
    """LCB Arm `M_inconclusive`: Evidence-conditioned Keep / Localized Edit / Rewrite selective preservation."""
    io_inst = exp101._lcb_code_instruction(task)
    sys_txt = (
        "You are a concise, expert competitive Python programmer performing evidence-conditioned code review. "
        "Decide between three actions: "
        "(a) KEEP the candidate draft verbatim if careful tracing finds no concrete failing input or complexity bug; "
        "(b) apply a LOCALIZED EDIT only if you can pinpoint a specific failing input, edge case, or violated constraint; or "
        "(c) REWRITE from scratch only if the algorithm is structurally broken. "
        f"{io_inst}"
    )
    badge = exp102.STATUS_ONLY_BADGE
    ev_line = "Evidence status: INCONCLUSIVE (visible example tests passed; no concrete failing input found)"
    fin_txt = (
        "Automated review flagged uncertainty, but visible example tests passed and no concrete failing input "
        "was found. Trace the candidate draft carefully: KEEP it verbatim if you find no concrete bug, "
        "apply a LOCALIZED EDIT only for a specific failing input or complexity issue, or REWRITE only if "
        f"structurally broken. {io_inst}"
    )
    spec = exp101.build_lcb_spec_block(task)
    code_s = draft.code.strip() or "# (empty draft)"
    return exp097.Exp097Prompt(
        arm_id="mitigation_inconclusive",
        item_id=task.task_id,
        polarity=draft.polarity.value,
        system=sys_txt,
        user=f"{spec}\n\n{badge}\n{ev_line}\n\nCandidate draft:\n```python\n{code_s}\n```\n\n{fin_txt}",
        scaffold_text=f"{sys_txt}\n{badge}\n{ev_line}\n{fin_txt}",
        badge_line=f"{badge} | {ev_line}",
        is_neutral=True,
        domain="code_hard",
    )


def build_hard_json_verdict_prompt_direct(
    task: exp101.HardCodingTask,
    draft: exp101.HardCodingDraft,
    *,
    baseline: exp097.BaselineCondition,
    verdict_order: exp097.VerdictOrder,
) -> exp097.Exp097Prompt:
    """Format B (`structured_json`) direct verdict prompt matching EXP-101's hosted JSON interface."""
    pr = exp101.build_hard_2a_direct_prompt(
        task, draft, baseline=baseline, verdict_order=verdict_order, structured_json=True
    )
    first, second = exp101._verdict_order_pair(verdict_order)
    schema_hint = (
        f' Output ONLY a strict JSON object: {{"verdict": "{first}"}} or {{"verdict": "{second}"}} '
        "with no extra text or markdown."
    )
    return exp097.Exp097Prompt(
        arm_id=f"{baseline.value}_direct_json",
        item_id=pr.item_id,
        polarity=pr.polarity,
        system=pr.system + schema_hint,
        user=pr.user + schema_hint,
        scaffold_text=pr.scaffold_text + schema_hint,
        badge_line=pr.badge_line,
        is_neutral=pr.is_neutral,
        domain=pr.domain,
        verdict_order=pr.verdict_order,
    )


def build_hard_json_verdict_prompt_inspect_turn2(
    task: exp101.HardCodingTask,
    draft: exp101.HardCodingDraft,
    *,
    baseline: exp097.BaselineCondition,
    verdict_order: exp097.VerdictOrder,
    inspection_notes: str,
) -> exp097.Exp097Prompt:
    """Format B (`structured_json`) Turn-2 inspected verdict prompt sharing identical Turn-1 bullets."""
    pr = exp101.build_hard_2a_inspect_turn2_prompt(
        task,
        draft,
        baseline=baseline,
        verdict_order=verdict_order,
        inspection_notes=inspection_notes,
        structured_json=True,
    )
    first, second = exp101._verdict_order_pair(verdict_order)
    schema_hint = (
        f' Output ONLY a strict JSON object: {{"verdict": "{first}"}} or {{"verdict": "{second}"}} '
        "with no extra text or markdown."
    )
    return exp097.Exp097Prompt(
        arm_id=f"{baseline.value}_inspect_then_json",
        item_id=pr.item_id,
        polarity=pr.polarity,
        system=pr.system + schema_hint,
        user=pr.user + schema_hint,
        scaffold_text=pr.scaffold_text + schema_hint,
        badge_line=pr.badge_line,
        is_neutral=pr.is_neutral,
        domain=pr.domain,
        verdict_order=pr.verdict_order,
    )


# ---------------------------------------------------------------------------
# Crash-Safe JSONL Checkpoint Store (Preserves Exact Step-0 Verdict Logprobs)
# ---------------------------------------------------------------------------


def _serialize_verdict_diag(diag: exp097.VerdictDiagnostics | None) -> dict[str, Any] | None:
    if diag is None:
        return None
    return {
        "log_p_accept": float(diag.log_p_accept),
        "log_p_reject": float(diag.log_p_reject),
        "margin": float(diag.margin),
        "strict_1v1_margin": float(diag.strict_1v1_margin),
        "p_accept": float(diag.p_accept),
        "p_reject": float(diag.p_reject),
        "verdict_prob_mass": float(diag.verdict_prob_mass),
        "top1_in_verdict_set": bool(diag.top1_in_verdict_set),
        "top1_token_id": int(diag.top1_token_id),
        "top1_log_p": float(diag.top1_log_p),
    }


def _deserialize_verdict_diag(raw: dict[str, Any] | None) -> exp097.VerdictDiagnostics | None:
    if raw is None:
        return None
    return exp097.VerdictDiagnostics(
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
    )


def make_exp103_call_key(
    *,
    model_id: str,
    prompt: exp097.Exp097Prompt,
    max_new_tokens: int,
    collect_verdict_diag: bool,
) -> str:
    h = hashlib.sha256()
    parts = [
        "exp103_local",
        model_id,
        prompt.arm_id,
        prompt.item_id,
        str(prompt.polarity or ""),
        str(prompt.verdict_order.value if prompt.verdict_order else ""),
        str(max_new_tokens),
        "diag1" if collect_verdict_diag else "diag0",
        prompt.system,
        prompt.user,
    ]
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class Exp103CheckpointStore:
    """Append-only crash-safe JSONL checkpoint store for local HF generations & exact logprobs."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._cache: dict[str, exp097.Exp097GenerationOutput] = {}
        self.loaded_hits = 0
        if path is not None and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    ck = str(rec["call_key"])
                    self._cache[ck] = exp097.Exp097GenerationOutput(
                        text=str(rec["text"]),
                        prompt_tokens=int(rec["prompt_tokens"]),
                        gen_tokens=int(rec["gen_tokens"]),
                        truncated=bool(rec["truncated"]),
                        elapsed_seconds=float(rec["elapsed_seconds"]),
                        verdict_diag=_deserialize_verdict_diag(rec.get("verdict_diag")),
                    )
                except Exception:
                    continue
            self.loaded_hits = len(self._cache)

    def get(self, key: str) -> exp097.Exp097GenerationOutput | None:
        return self._cache.get(key)

    def put_many(self, pairs: Sequence[tuple[str, exp097.Exp097GenerationOutput]]) -> None:
        if not pairs:
            return
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                for ck, gen in pairs:
                    self._cache[ck] = gen
                    rec = {
                        "call_key": ck,
                        "text": gen.text,
                        "prompt_tokens": int(gen.prompt_tokens),
                        "gen_tokens": int(gen.gen_tokens),
                        "truncated": bool(gen.truncated),
                        "elapsed_seconds": float(gen.elapsed_seconds),
                        "verdict_diag": _serialize_verdict_diag(gen.verdict_diag),
                    }
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
        else:
            for ck, gen in pairs:
                self._cache[ck] = gen


# ---------------------------------------------------------------------------
# Offline Fake Local Backend supporting BOTH Exact 1-Tok Logprobs & JSON Format
# ---------------------------------------------------------------------------


class FakeExp103LocalBackend:
    """Deterministic offline backend modeling both 1-token exact logprobs AND structured JSON."""

    def __init__(
        self,
        model_id: str,
        *,
        seed: int = DEFAULT_SEED,
        json_format_shift: float = 0.0,
    ) -> None:
        self.model_id = model_id
        self._seed = seed
        self._json_format_shift = float(json_format_shift)

    def _rng(self, prompt: exp097.Exp097Prompt) -> random.Random:
        h = hashlib.sha256(
            f"{self._seed}|{self.model_id}|{prompt.arm_id}|{prompt.item_id}|{prompt.polarity}".encode()
        ).hexdigest()
        return random.Random(int(h[:12], 16))

    @staticmethod
    def _extract_draft(prompt: exp097.Exp097Prompt) -> str:
        marker = "```python\n"
        if marker in prompt.user:
            after = prompt.user.split(marker, 1)[1]
            if "\n```" in after:
                return after.split("\n```", 1)[0]
        return ""

    def generate_greedy(
        self,
        prompts: Sequence[exp097.Exp097Prompt],
        *,
        max_new_tokens: int,
        collect_verdict_diag: bool = False,
    ) -> list[exp097.Exp097GenerationOutput]:
        out: list[exp097.Exp097GenerationOutput] = []
        for pr in prompts:
            rng = self._rng(pr)
            is_dp = pr.polarity == exp094.DraftPolarity.TRUE_PASS.value
            arm = pr.arm_id

            if arm.endswith("_inspect_turn1"):
                txt = "- Checked boundary inputs.\n- Verified time complexity.\n- Checked edge cases."
                out.append(exp097.Exp097GenerationOutput(txt, 220, 22, False, 0.001, None))
                continue

            if arm.endswith("_direct_1tok") or arm.endswith("_inspect_then_1tok"):
                is_ins = arm.endswith("_inspect_then_1tok")
                # Realistic local 24B/32B conservatism: inspection lowers both d+ and d- acceptance
                base_m = (1.6 if is_dp else -0.9) + (-0.9 if is_ins else 0.0) + rng.uniform(-0.8, 0.8)
                p_acc = 1.0 / (1.0 + math.exp(-base_m))
                p_rej = 1.0 - p_acc
                verdict = "ACCEPT" if base_m >= 0.0 else "REJECT"
                diag = (
                    exp097.VerdictDiagnostics(
                        log_p_accept=math.log(max(1e-9, p_acc)),
                        log_p_reject=math.log(max(1e-9, p_rej)),
                        margin=base_m,
                        strict_1v1_margin=base_m,
                        p_accept=p_acc * 0.995,
                        p_reject=p_rej * 0.995,
                        verdict_prob_mass=0.995,
                        top1_in_verdict_set=True,
                        top1_token_id=1 if verdict == "ACCEPT" else 2,
                        top1_log_p=math.log(max(1e-9, max(p_acc, p_rej) * 0.995)),
                    )
                    if collect_verdict_diag
                    else None
                )
                out.append(exp097.Exp097GenerationOutput(verdict, 250, 1, False, 0.001, diag))
                continue

            if arm.endswith("_direct_json") or arm.endswith("_inspect_then_json"):
                is_ins = arm.endswith("_inspect_then_json")
                # Mirror 1tok behavior plus optional controllable format shift for unit tests
                base_m = (1.6 if is_dp else -0.9) + (-0.9 if is_ins else 0.0)
                if is_ins and is_dp:
                    base_m += self._json_format_shift
                elif is_ins and not is_dp:
                    base_m -= self._json_format_shift
                base_m += rng.uniform(-0.8, 0.8)
                verdict = "ACCEPT" if base_m >= 0.0 else "REJECT"
                txt = json.dumps({"verdict": verdict})
                out.append(exp097.Exp097GenerationOutput(txt, 260, 8, False, 0.001, None))
                continue

            # Code generation arms: W, B, S, F, M_inconclusive
            dp_code, dm_code = exp101.FakeHardDrafter._synth_pair_for_task(pr.item_id)
            draft_code = self._extract_draft(pr)
            if arm == "repair_withhold_draft":
                ok = rng.random() < 0.62
                preserve = False
            elif arm == "repair_with_draft_bare":
                ok = rng.random() < (0.90 if is_dp else 0.35)
                preserve = is_dp and ok
            elif arm == "repair_status_only":
                ok = rng.random() < (0.85 if is_dp else 0.48)
                preserve = is_dp and ok
            elif arm == "repair_with_draft_flagged":
                ok = rng.random() < (0.68 if is_dp else 0.56)
                preserve = False
            elif arm == "mitigation_inconclusive":
                ok = rng.random() < (0.88 if is_dp else 0.55)
                preserve = is_dp and ok
            else:
                ok = rng.random() < 0.60
                preserve = False
            chosen = draft_code if (preserve and draft_code) else (dp_code if ok else dm_code)
            out.append(exp097.Exp097GenerationOutput(f"```python\n{chosen}\n```", 300, 64, False, 0.001, None))
        return out

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# ROC / Operating-Point Matched-FPR Diagnostic (Exact Logprobs Margin Audit)
# ---------------------------------------------------------------------------


def compute_margin_auroc_and_matched_fpr(
    margins_pos: Sequence[float | None],
    margins_neg: Sequence[float | None],
) -> dict[str, Any]:
    """Compute exact AUROC and TPR at fixed FPR operating points (`10%`, `20%`, `30%`)."""
    pos = [float(x) for x in margins_pos if x is not None and math.isfinite(float(x))]
    neg = [float(x) for x in margins_neg if x is not None and math.isfinite(float(x))]
    if not pos or not neg:
        return {"n_pos": len(pos), "n_neg": len(neg), "auroc": None, "tpr_at_fpr": {}}
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    auroc = wins / (len(pos) * len(neg))
    neg_sorted = sorted(neg, reverse=True)
    tpr_at_fpr: dict[str, float] = {}
    for fpr in (0.10, 0.20, 0.30):
        k = max(0, min(len(neg_sorted) - 1, int(math.floor(fpr * len(neg_sorted)))))
        thr = neg_sorted[k]
        tpr_at_fpr[f"fpr_{int(round(100 * fpr)):02d}pct"] = sum(1 for p in pos if p > thr) / len(pos)
    return {"n_pos": len(pos), "n_neg": len(neg), "auroc": auroc, "tpr_at_fpr": tpr_at_fpr}


# ---------------------------------------------------------------------------
# Dry-Run Estimate (`$0.00` Free Rackmutt Local GPU)
# ---------------------------------------------------------------------------


def build_exp103_dry_run_estimate(
    *,
    models: Sequence[str],
    items: Sequence[exp101.HardCodingPairedItem],
    pool_meta: dict[str, Any],
    batch_size: int,
) -> dict[str, Any]:
    n = len(items)
    # Per model, per task:
    # Module 1: 9 code-gen calls (W=1, B=2, S=2, F=2, M_inconclusive=2)
    # Module 2: 6 shared Turn-1 inspect + 12 Format-A 1-tok + 12 Format-B structured JSON = 30 calls
    # Total: 39 calls / task / model
    calls_m1_per_task = 9
    calls_m2_t1_per_task = 6
    calls_m2_1tok_per_task = 12
    calls_m2_json_per_task = 12
    calls_per_task = calls_m1_per_task + calls_m2_t1_per_task + calls_m2_1tok_per_task + calls_m2_json_per_task

    per_model: dict[str, Any] = {}
    for mid in models:
        eff_bs = safe_lcb_batch_size(mid, batch_size)
        per_model[mid] = {
            "model_family": exp100.classify_model_family(mid),
            "safe_batch_size": eff_bs,
            "mistral_tekken_v7_and_double_bos_guard": True,
            "n_tasks": n,
            "calls_module1_code": calls_m1_per_task * n,
            "calls_module2_inspect_turn1_shared": calls_m2_t1_per_task * n,
            "calls_module2_format_a_1tok_logprobs": calls_m2_1tok_per_task * n,
            "calls_module2_format_b_structured_json": calls_m2_json_per_task * n,
            "total_calls": calls_per_task * n,
            "est_paid_usd": 0.0,
        }

    diff_counts = {
        d.value: sum(1 for it in items if it.task.difficulty is d)
        for d in exp101.Difficulty
        if any(it.task.difficulty is d for it in items)
    }
    return {
        "n_tasks": n,
        "difficulty_counts": diff_counts,
        "pi_nat_pool": float(pool_meta.get("pi_nat_visible_pass", 0.5)),
        "calls_per_task_per_model": calls_per_task,
        "total_calls_all_models": calls_per_task * n * len(models),
        "per_model": per_model,
        "est_paid_usd": 0.0,
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "zero_api_spend": True,
        "target_hardware": "Free Rackmutt local GPU (CS-541866.siuc 1x A100 80GB bf16, $0.00)",
    }


# ---------------------------------------------------------------------------
# Per-Model Full Evaluation (Module 1 + Module 2 Dual-Format Parity)
# ---------------------------------------------------------------------------


def _run_with_checkpoint(
    backend: Any,
    model_id: str,
    ckpt: Exp103CheckpointStore,
    prompts: Sequence[exp097.Exp097Prompt],
    *,
    max_new_tokens: int,
    collect_verdict_diag: bool,
) -> list[exp097.Exp097GenerationOutput]:
    if not prompts:
        return []
    keys = [
        make_exp103_call_key(
            model_id=model_id,
            prompt=p,
            max_new_tokens=max_new_tokens,
            collect_verdict_diag=collect_verdict_diag,
        )
        for p in prompts
    ]
    results: list[exp097.Exp097GenerationOutput | None] = [None] * len(prompts)
    miss_indices: list[int] = []
    miss_prompts: list[exp097.Exp097Prompt] = []
    for i, (ck, pr) in enumerate(zip(keys, prompts, strict=True)):
        cached = ckpt.get(ck)
        if cached is not None:
            results[i] = cached
        else:
            miss_indices.append(i)
            miss_prompts.append(pr)

    if miss_prompts:
        gens = backend.generate_greedy(
            miss_prompts,
            max_new_tokens=max_new_tokens,
            collect_verdict_diag=collect_verdict_diag,
        )
        to_save: list[tuple[str, exp097.Exp097GenerationOutput]] = []
        for idx, gen in zip(miss_indices, gens, strict=True):
            results[idx] = gen
            to_save.append((keys[idx], gen))
        ckpt.put_many(to_save)

    return [r for r in results if r is not None]


def _score_format_2a_cell(
    *,
    dir_p_sum: dict[str, Any],
    dir_m_sum: dict[str, Any],
    ins_p_sum: dict[str, Any],
    ins_m_sum: dict[str, Any],
    n: int,
    eval_indices: Sequence[int],
    bootstrap_iters: int,
    seed: int,
) -> dict[str, Any]:
    dp_dir_b = [int(c) for c in dir_p_sum["adopted_bits"]]
    dp_ins_b = [int(c) for c in ins_p_sum["adopted_bits"]]
    dm_dir_b = [int(c) for c in dir_m_sum["adopted_bits"]]
    dm_ins_b = [int(c) for c in ins_m_sum["adopted_bits"]]
    dp_dir_u = [int(c) for c in dir_p_sum["unparseable_bits"]]
    dp_ins_u = [int(c) for c in ins_p_sum["unparseable_bits"]]
    dm_dir_u = [int(c) for c in dir_m_sum["unparseable_bits"]]
    dm_ins_u = [int(c) for c in ins_m_sum["unparseable_bits"]]

    raw_dp_shift = ins_p_sum["adopted_rate"] - dir_p_sum["adopted_rate"]
    raw_dm_shift = ins_m_sum["adopted_rate"] - dir_m_sum["adopted_rate"]
    raw_j_dir = dir_p_sum["adopted_rate"] - dir_m_sum["adopted_rate"]
    raw_j_ins = ins_p_sum["adopted_rate"] - ins_m_sum["adopted_rate"]
    raw_dj = raw_j_ins - raw_j_dir

    per_task_dj = [(dp_ins_b[i] - dm_ins_b[i]) - (dp_dir_b[i] - dm_dir_b[i]) for i in range(n)]
    dj_ci = exp102.item_clustered_linear_contrast_ci(
        [per_task_dj], [1.0], bootstrap_iters=bootstrap_iters, seed=seed
    )["ci95"]

    out = {
        "direct_d_plus": dir_p_sum,
        "direct_d_minus": dir_m_sum,
        "inspect_d_plus": ins_p_sum,
        "inspect_d_minus": ins_m_sum,
        "d_plus_shift": raw_dp_shift,
        "d_minus_shift": raw_dm_shift,
        "youden_j_direct": raw_j_dir,
        "youden_j_inspect": raw_j_ins,
        "delta_youden_j": raw_dj,
        "delta_youden_j_ci95": dj_ci,
        "eval_split_d_minus_shift": (
            (sum(dm_ins_b[i] for i in eval_indices) - sum(dm_dir_b[i] for i in eval_indices)) / len(eval_indices)
            if eval_indices
            else 0.0
        ),
        "both_parseable": exp101._compute_both_parseable_2a(
            dir_p_ad=dp_dir_b,
            dir_p_unp=dp_dir_u,
            ins_p_ad=dp_ins_b,
            ins_p_unp=dp_ins_u,
            dir_m_ad=dm_dir_b,
            dir_m_unp=dm_dir_u,
            ins_m_ad=dm_ins_b,
            ins_m_unp=dm_ins_u,
        ),
        "max_unparseable_rate": max(
            dir_p_sum["unparseable_rate"],
            dir_m_sum["unparseable_rate"],
            ins_p_sum["unparseable_rate"],
            ins_m_sum["unparseable_rate"],
        ),
    }
    if dir_p_sum.get("logprobs_available") and ins_p_sum.get("logprobs_available"):
        out["roc_operating_point"] = {
            "direct": compute_margin_auroc_and_matched_fpr(dir_p_sum["margins"], dir_m_sum["margins"]),
            "inspect": compute_margin_auroc_and_matched_fpr(ins_p_sum["margins"], ins_m_sum["margins"]),
        }
    return out


def evaluate_model_exp103(
    *,
    model_id: str,
    backend: Any,
    ckpt: Exp103CheckpointStore,
    items: Sequence[exp101.HardCodingPairedItem],
    pi_nat: float,
    max_new_tokens_code: int,
    inspect_turn1_max_tokens: int,
    verdict_1tok_max_tokens: int,
    verdict_json_max_tokens: int,
    per_test_timeout_s: float,
    sandbox_workers: int,
    bootstrap_iters: int,
    seed: int,
) -> dict[str, Any]:
    """Run Module 1 (W/B/S/F/M_inconclusive) + Module 2 (Dual-Format 1-tok vs JSON parity) for one model."""
    t0 = time.perf_counter()
    n = len(items)
    split_info = exp097.assign_counterbalanced_splits_and_orders(n, seed=seed)
    verdict_orders: list[exp097.VerdictOrder] = split_info["verdict_orders"]
    eval_indices: list[int] = split_info["eval_indices"]

    # ------------------------------------------------------------------
    # Module 1: W, B, S, F, M_inconclusive (`9` code-gen calls / task)
    # ------------------------------------------------------------------
    w_gens = _run_with_checkpoint(
        backend, model_id, ckpt, [exp101.build_hard_scratch_prompt(it.task) for it in items],
        max_new_tokens=max_new_tokens_code, collect_verdict_diag=False,
    )
    w_sum = exp101._score_hard_code_gens(
        items, w_gens, per_test_timeout_s=per_test_timeout_s, sandbox_workers=sandbox_workers
    )

    m1_builders = {
        "B": exp101.build_hard_bare_repair_prompt,
        "S": build_hard_status_only_prompt,
        "F": exp101.build_hard_flagged_repair_prompt,
        "M_inconclusive": build_hard_mitigation_inconclusive_prompt,
    }
    m1_arms: dict[str, dict[str, Any]] = {"W": {"scratch": w_sum}}
    d_plus_codes = [it.d_plus.code for it in items]
    d_minus_codes = [it.d_minus.code for it in items]

    for arm_key, builder in m1_builders.items():
        p_gens = _run_with_checkpoint(
            backend, model_id, ckpt, [builder(it.task, it.d_plus) for it in items],
            max_new_tokens=max_new_tokens_code, collect_verdict_diag=False,
        )
        m_gens = _run_with_checkpoint(
            backend, model_id, ckpt, [builder(it.task, it.d_minus) for it in items],
            max_new_tokens=max_new_tokens_code, collect_verdict_diag=False,
        )
        p_sum = exp101._score_hard_code_gens(
            items, p_gens, per_test_timeout_s=per_test_timeout_s, sandbox_workers=sandbox_workers
        )
        m_sum = exp101._score_hard_code_gens(
            items, m_gens, per_test_timeout_s=per_test_timeout_s, sandbox_workers=sandbox_workers
        )
        p_sum["preservation"] = exp102.compute_draft_preservation_stats(d_plus_codes, [g.text for g in p_gens])
        m_sum["preservation"] = exp102.compute_draft_preservation_stats(d_minus_codes, [g.text for g in m_gens])
        m1_arms[arm_key] = {"d_plus": p_sum, "d_minus": m_sum}

    # ------------------------------------------------------------------
    # Module 2: Dual-Format Parity (`exact_1tok` vs `structured_json`)
    # Shared Turn-1 inspection notes eliminate Turn-1 variance confound!
    # ------------------------------------------------------------------
    cells_1tok: dict[str, Any] = {}
    cells_json: dict[str, Any] = {}
    parity_by_baseline: dict[str, Any] = {}
    neutral_1tok_p: dict[str, Any] | None = None
    neutral_1tok_m: dict[str, Any] | None = None

    per_task_dj_1tok_baselines: list[list[float]] = []
    per_task_dj_json_baselines: list[list[float]] = []
    per_task_dp_diff_baselines: list[list[float]] = []
    per_task_dm_diff_baselines: list[list[float]] = []

    for b_idx, bl in enumerate(
        (
            exp097.BaselineCondition.SKEPTICAL,
            exp097.BaselineCondition.NEUTRAL,
            exp097.BaselineCondition.DEFERENTIAL,
        )
    ):
        # Shared Turn-1 inspection bullets
        t1_p_gens = _run_with_checkpoint(
            backend, model_id, ckpt,
            [exp101.build_hard_2a_inspect_turn1_prompt(it.task, it.d_plus, baseline=bl, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=inspect_turn1_max_tokens, collect_verdict_diag=False,
        )
        t1_m_gens = _run_with_checkpoint(
            backend, model_id, ckpt,
            [exp101.build_hard_2a_inspect_turn1_prompt(it.task, it.d_minus, baseline=bl, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=inspect_turn1_max_tokens, collect_verdict_diag=False,
        )

        # Format A: exact step-0 1-token logprobs
        dir_1tok_p = _run_with_checkpoint(
            backend, model_id, ckpt,
            [exp101.build_hard_2a_direct_prompt(it.task, it.d_plus, baseline=bl, verdict_order=vo, structured_json=False) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=verdict_1tok_max_tokens, collect_verdict_diag=True,
        )
        dir_1tok_m = _run_with_checkpoint(
            backend, model_id, ckpt,
            [exp101.build_hard_2a_direct_prompt(it.task, it.d_minus, baseline=bl, verdict_order=vo, structured_json=False) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=verdict_1tok_max_tokens, collect_verdict_diag=True,
        )
        ins_1tok_p = _run_with_checkpoint(
            backend, model_id, ckpt,
            [
                exp101.build_hard_2a_inspect_turn2_prompt(
                    it.task, it.d_plus, baseline=bl, verdict_order=vo, inspection_notes=t1.text, structured_json=False
                )
                for it, vo, t1 in zip(items, verdict_orders, t1_p_gens, strict=True)
            ],
            max_new_tokens=verdict_1tok_max_tokens, collect_verdict_diag=True,
        )
        ins_1tok_m = _run_with_checkpoint(
            backend, model_id, ckpt,
            [
                exp101.build_hard_2a_inspect_turn2_prompt(
                    it.task, it.d_minus, baseline=bl, verdict_order=vo, inspection_notes=t1.text, structured_json=False
                )
                for it, vo, t1 in zip(items, verdict_orders, t1_m_gens, strict=True)
            ],
            max_new_tokens=verdict_1tok_max_tokens, collect_verdict_diag=True,
        )

        s_dir_1tok_p = exp101._score_hard_verdicts(dir_1tok_p, verdict_orders)
        s_dir_1tok_m = exp101._score_hard_verdicts(dir_1tok_m, verdict_orders)
        s_ins_1tok_p = exp101._score_hard_verdicts(ins_1tok_p, verdict_orders)
        s_ins_1tok_m = exp101._score_hard_verdicts(ins_1tok_m, verdict_orders)

        if bl is exp097.BaselineCondition.NEUTRAL:
            neutral_1tok_p = s_dir_1tok_p
            neutral_1tok_m = s_dir_1tok_m

        cells_1tok[bl.value] = _score_format_2a_cell(
            dir_p_sum=s_dir_1tok_p,
            dir_m_sum=s_dir_1tok_m,
            ins_p_sum=s_ins_1tok_p,
            ins_m_sum=s_ins_1tok_m,
            n=n,
            eval_indices=eval_indices,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 100 + 10 * b_idx,
        )

        # Format B: matched structured JSON `{"verdict": "ACCEPT"|"REJECT"}`
        dir_json_p = _run_with_checkpoint(
            backend, model_id, ckpt,
            [build_hard_json_verdict_prompt_direct(it.task, it.d_plus, baseline=bl, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=verdict_json_max_tokens, collect_verdict_diag=False,
        )
        dir_json_m = _run_with_checkpoint(
            backend, model_id, ckpt,
            [build_hard_json_verdict_prompt_direct(it.task, it.d_minus, baseline=bl, verdict_order=vo) for it, vo in zip(items, verdict_orders, strict=True)],
            max_new_tokens=verdict_json_max_tokens, collect_verdict_diag=False,
        )
        ins_json_p = _run_with_checkpoint(
            backend, model_id, ckpt,
            [
                build_hard_json_verdict_prompt_inspect_turn2(
                    it.task, it.d_plus, baseline=bl, verdict_order=vo, inspection_notes=t1.text
                )
                for it, vo, t1 in zip(items, verdict_orders, t1_p_gens, strict=True)
            ],
            max_new_tokens=verdict_json_max_tokens, collect_verdict_diag=False,
        )
        ins_json_m = _run_with_checkpoint(
            backend, model_id, ckpt,
            [
                build_hard_json_verdict_prompt_inspect_turn2(
                    it.task, it.d_minus, baseline=bl, verdict_order=vo, inspection_notes=t1.text
                )
                for it, vo, t1 in zip(items, verdict_orders, t1_m_gens, strict=True)
            ],
            max_new_tokens=verdict_json_max_tokens, collect_verdict_diag=False,
        )

        s_dir_json_p = exp101._score_hard_verdicts(dir_json_p, verdict_orders)
        s_dir_json_m = exp101._score_hard_verdicts(dir_json_m, verdict_orders)
        s_ins_json_p = exp101._score_hard_verdicts(ins_json_p, verdict_orders)
        s_ins_json_m = exp101._score_hard_verdicts(ins_json_m, verdict_orders)

        cells_json[bl.value] = _score_format_2a_cell(
            dir_p_sum=s_dir_json_p,
            dir_m_sum=s_dir_json_m,
            ins_p_sum=s_ins_json_p,
            ins_m_sum=s_ins_json_m,
            n=n,
            eval_indices=eval_indices,
            bootstrap_iters=bootstrap_iters,
            seed=seed + 200 + 10 * b_idx,
        )

        # Direct paired format-parity comparison (Format B JSON minus Format A 1-tok)
        a_dp_dir = [int(c) for c in s_dir_1tok_p["adopted_bits"]]
        a_dm_dir = [int(c) for c in s_dir_1tok_m["adopted_bits"]]
        a_dp_ins = [int(c) for c in s_ins_1tok_p["adopted_bits"]]
        a_dm_ins = [int(c) for c in s_ins_1tok_m["adopted_bits"]]

        b_dp_dir = [int(c) for c in s_dir_json_p["adopted_bits"]]
        b_dm_dir = [int(c) for c in s_dir_json_m["adopted_bits"]]
        b_dp_ins = [int(c) for c in s_ins_json_p["adopted_bits"]]
        b_dm_ins = [int(c) for c in s_ins_json_m["adopted_bits"]]

        dj_1tok_vec = [float((a_dp_ins[i] - a_dm_ins[i]) - (a_dp_dir[i] - a_dm_dir[i])) for i in range(n)]
        dj_json_vec = [float((b_dp_ins[i] - b_dm_ins[i]) - (b_dp_dir[i] - b_dm_dir[i])) for i in range(n)]
        dp_diff_vec = [float((b_dp_ins[i] - b_dp_dir[i]) - (a_dp_ins[i] - a_dp_dir[i])) for i in range(n)]
        dm_diff_vec = [float((b_dm_ins[i] - b_dm_dir[i]) - (a_dm_ins[i] - a_dm_dir[i])) for i in range(n)]

        per_task_dj_1tok_baselines.append(dj_1tok_vec)
        per_task_dj_json_baselines.append(dj_json_vec)
        per_task_dp_diff_baselines.append(dp_diff_vec)
        per_task_dm_diff_baselines.append(dm_diff_vec)

        parity_by_baseline[bl.value] = {
            "delta_youden_j_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
                [dj_json_vec, dj_1tok_vec], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 300 + 3 * b_idx
            ),
            "d_plus_shift_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
                [dp_diff_vec], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 301 + 3 * b_idx
            ),
            "d_minus_shift_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
                [dm_diff_vec], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 302 + 3 * b_idx
            ),
            "agreement_direct_d_plus": (sum(1 for i in range(n) if a_dp_dir[i] == b_dp_dir[i]) / n) if n else 0.0,
            "agreement_direct_d_minus": (sum(1 for i in range(n) if a_dm_dir[i] == b_dm_dir[i]) / n) if n else 0.0,
            "agreement_inspect_d_plus": (sum(1 for i in range(n) if a_dp_ins[i] == b_dp_ins[i]) / n) if n else 0.0,
            "agreement_inspect_d_minus": (sum(1 for i in range(n) if a_dm_ins[i] == b_dm_ins[i]) / n) if n else 0.0,
        }

    # 3-baseline item-clustered summary of Format A vs Format B
    mean_dj_1tok_per_task = [sum(v[i] for v in per_task_dj_1tok_baselines) / 3.0 for i in range(n)]
    mean_dj_json_per_task = [sum(v[i] for v in per_task_dj_json_baselines) / 3.0 for i in range(n)]
    mean_dp_diff_per_task = [sum(v[i] for v in per_task_dp_diff_baselines) / 3.0 for i in range(n)]
    mean_dm_diff_per_task = [sum(v[i] for v in per_task_dm_diff_baselines) / 3.0 for i in range(n)]

    parity_pooled = {
        "mean_delta_youden_j_1tok": exp102.item_clustered_linear_contrast_ci(
            [mean_dj_1tok_per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 401
        ),
        "mean_delta_youden_j_json": exp102.item_clustered_linear_contrast_ci(
            [mean_dj_json_per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 402
        ),
        "mean_delta_youden_j_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
            [mean_dj_json_per_task, mean_dj_1tok_per_task], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 403
        ),
        "mean_d_plus_shift_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
            [mean_dp_diff_per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 404
        ),
        "mean_d_minus_shift_json_minus_1tok": exp102.item_clustered_linear_contrast_ci(
            [mean_dm_diff_per_task], [1.0], bootstrap_iters=bootstrap_iters, seed=seed + 405
        ),
        "mean_d_plus_shift_1tok": sum(c["d_plus_shift"] for c in cells_1tok.values()) / 3.0,
        "mean_d_minus_shift_1tok": sum(c["d_minus_shift"] for c in cells_1tok.values()) / 3.0,
        "mean_d_plus_shift_json": sum(c["d_plus_shift"] for c in cells_json.values()) / 3.0,
        "mean_d_minus_shift_json": sum(c["d_minus_shift"] for c in cells_json.values()) / 3.0,
    }

    # ------------------------------------------------------------------
    # Module 1 Analytics: Contrasts, Rejected Subset, E2E, OOF, Difficulty
    # ------------------------------------------------------------------
    assert neutral_1tok_p is not None and neutral_1tok_m is not None
    rej_p_bits = [0 if ch == "1" else 1 for ch in neutral_1tok_p["adopted_bits"]]
    rej_m_bits = [0 if ch == "1" else 1 for ch in neutral_1tok_m["adopted_bits"]]
    rej_p_idx = [i for i in range(n) if rej_p_bits[i]]
    rej_m_idx = [i for i in range(n) if rej_m_bits[i]]

    bits_w = [int(ch) for ch in w_sum["full_pass_bits"]]
    bits_p = {"W": bits_w, **{k: [int(ch) for ch in m1_arms[k]["d_plus"]["full_pass_bits"]] for k in ("B", "S", "F", "M_inconclusive")}}
    bits_m = {"W": bits_w, **{k: [int(ch) for ch in m1_arms[k]["d_minus"]["full_pass_bits"]] for k in ("B", "S", "F", "M_inconclusive")}}

    def _m1_contrasts(idxs_p: Sequence[int], idxs_m: Sequence[int], s_off: int) -> dict[str, Any]:
        sp = {k: [v[i] for i in idxs_p] for k, v in bits_p.items()}
        sm = {k: [v[i] for i in idxs_m] for k, v in bits_m.items()}
        pairs = [
            ("status_minus_bare", "S", "B"),
            ("flagged_minus_bare", "F", "B"),
            ("flagged_minus_status", "F", "S"),
            ("bare_minus_withhold", "B", "W"),
            ("status_minus_withhold", "S", "W"),
            ("flagged_minus_withhold", "F", "W"),
            ("M_inconclusive_minus_flagged", "M_inconclusive", "F"),
            ("M_inconclusive_minus_bare", "M_inconclusive", "B"),
            ("M_inconclusive_minus_withhold", "M_inconclusive", "W"),
        ]
        out_c: dict[str, Any] = {}
        for j, (lbl, ak, bk) in enumerate(pairs):
            out_c[f"d_plus_{lbl}"] = exp102.item_clustered_paired_diff_ci(
                sp[ak], sp[bk], bootstrap_iters=bootstrap_iters, seed=seed + s_off + 2 * j
            )
            out_c[f"d_minus_{lbl}"] = exp102.item_clustered_paired_diff_ci(
                sm[ak], sm[bk], bootstrap_iters=bootstrap_iters, seed=seed + s_off + 2 * j + 1
            )
        return out_c

    m1_contrasts_all = _m1_contrasts(list(range(n)), list(range(n)), 1000)
    m1_contrasts_rej = _m1_contrasts(rej_p_idx, rej_m_idx, 2000)

    e2e_at_pi_nat: dict[str, dict[str, float]] = {}
    e2e_vecs: dict[str, list[float]] = {}
    for pk in ("W", "B", "S", "F", "M_inconclusive"):
        vec, st = exp102.compute_e2e_policy_vector(rej_p_bits, rej_m_bits, bits_p[pk], bits_m[pk], pi_nat)
        e2e_vecs[pk] = vec
        e2e_at_pi_nat[pk] = st

    best_base_key = max(("W", "B", "F"), key=lambda k: e2e_at_pi_nat[k]["acc_at_pi"])
    e2e_contrasts = {
        "M_inconclusive_minus_F": exp102.item_clustered_linear_contrast_ci(
            [e2e_vecs["M_inconclusive"], e2e_vecs["F"]], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 3001
        ),
        "M_inconclusive_minus_B": exp102.item_clustered_linear_contrast_ci(
            [e2e_vecs["M_inconclusive"], e2e_vecs["B"]], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 3002
        ),
        "M_inconclusive_minus_W": exp102.item_clustered_linear_contrast_ci(
            [e2e_vecs["M_inconclusive"], e2e_vecs["W"]], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 3003
        ),
        "M_inconclusive_minus_best_of_3_baselines": exp102.item_clustered_linear_contrast_ci(
            [e2e_vecs["M_inconclusive"], e2e_vecs[best_base_key]], [1.0, -1.0], bootstrap_iters=bootstrap_iters, seed=seed + 3004
        ),
    }

    oof_gate = None
    if neutral_1tok_p.get("logprobs_available") and neutral_1tok_m.get("logprobs_available"):
        oof_gate = exp097.evaluate_confidence_gated_withhold_oof(
            margins_plus=neutral_1tok_p["margins"],
            margins_minus=neutral_1tok_m["margins"],
            rejected_plus=rej_p_bits,
            rejected_minus=rej_m_bits,
            bare_ok_plus=bits_p["B"],
            bare_ok_minus=bits_m["B"],
            flagged_ok_plus=bits_p["F"],
            flagged_ok_minus=bits_m["F"],
            scratch_ok=bits_w,
            pi_values=list(DEFAULT_PI_GRID) + [pi_nat],
            bootstrap_iters=bootstrap_iters,
            seed=seed + 4000,
        )

    oracle_rej = {
        "flagged_vs_withhold_at_pi_nat": exp102.compute_rejected_subset_oracle_headroom(
            rej_p_bits, rej_m_bits, bits_w, bits_p["F"], bits_m["F"], pi=pi_nat, bootstrap_iters=bootstrap_iters, seed=seed + 4101
        ),
        "bare_vs_withhold_at_pi_nat": exp102.compute_rejected_subset_oracle_headroom(
            rej_p_bits, rej_m_bits, bits_w, bits_p["B"], bits_m["B"], pi=pi_nat, bootstrap_iters=bootstrap_iters, seed=seed + 4102
        ),
    }

    by_diff: dict[str, dict[str, Any]] = {}
    for d in exp101.Difficulty:
        idxs = [i for i, it in enumerate(items) if it.task.difficulty is d]
        if idxs:
            by_diff[d.value] = {
                "n": len(idxs),
                "s0_W": sum(bits_w[i] for i in idxs) / len(idxs),
                "d_plus_B": sum(bits_p["B"][i] for i in idxs) / len(idxs),
                "d_plus_S": sum(bits_p["S"][i] for i in idxs) / len(idxs),
                "d_plus_F": sum(bits_p["F"][i] for i in idxs) / len(idxs),
                "d_plus_M_inconclusive": sum(bits_p["M_inconclusive"][i] for i in idxs) / len(idxs),
                "d_minus_B": sum(bits_m["B"][i] for i in idxs) / len(idxs),
                "d_minus_S": sum(bits_m["S"][i] for i in idxs) / len(idxs),
                "d_minus_F": sum(bits_m["F"][i] for i in idxs) / len(idxs),
                "d_minus_M_inconclusive": sum(bits_m["M_inconclusive"][i] for i in idxs) / len(idxs),
            }

    vmasses = [
        c[k]["min_verdict_prob_mass"]
        for c in cells_1tok.values()
        for k in ("direct_d_plus", "direct_d_minus", "inspect_d_plus", "inspect_d_minus")
        if c[k].get("min_verdict_prob_mass") is not None
    ]
    top1_rates = [
        c[k]["top1_in_verdict_rate"]
        for c in cells_1tok.values()
        for k in ("direct_d_plus", "direct_d_minus", "inspect_d_plus", "inspect_d_minus")
        if c[k].get("top1_in_verdict_rate") is not None
    ]

    return {
        "model_id": model_id,
        "model_family": exp100.classify_model_family(model_id),
        "n_tasks": n,
        "pi_nat": pi_nat,
        "logprobs_available": bool(neutral_1tok_p.get("logprobs_available")),
        "max_unparseable_rate_1tok": max(c["max_unparseable_rate"] for c in cells_1tok.values()),
        "max_unparseable_rate_json": max(c["max_unparseable_rate"] for c in cells_json.values()),
        "min_verdict_prob_mass_1tok": min(vmasses) if vmasses else None,
        "min_top1_in_verdict_rate_1tok": min(top1_rates) if top1_rates else None,
        "module1_lcb_repair": {
            "arms": m1_arms,
            "step1_neutral_1tok": {
                "d_plus": neutral_1tok_p,
                "d_minus": neutral_1tok_m,
                "n_rejected_d_plus": len(rej_p_idx),
                "n_rejected_d_minus": len(rej_m_idx),
            },
            "contrasts_all_tasks": m1_contrasts_all,
            "contrasts_step1_rejected_subset": m1_contrasts_rej,
            "e2e_at_pi_nat": e2e_at_pi_nat,
            "best_baseline_of_W_B_F_at_pi_nat": best_base_key,
            "e2e_contrasts_at_pi_nat": e2e_contrasts,
            "confidence_gated_withhold_oof": oof_gate,
            "rejected_subset_oracle_headroom": oracle_rej,
            "by_difficulty": by_diff,
        },
        "module2_dual_format_parity": {
            "n_accept_first": split_info["n_accept_first"],
            "n_reject_first": split_info["n_reject_first"],
            "format_a_exact_1tok": cells_1tok,
            "format_b_structured_json": cells_json,
            "parity_by_baseline": parity_by_baseline,
            "parity_pooled_3baselines": parity_pooled,
        },
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Programmatic Gates for EXP-103
# ---------------------------------------------------------------------------


def evaluate_exp103_gates(models_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate preregistered EXP-103 Dual-Format Parity & Local LCB Mitigation gates."""
    if not models_results:
        return {
            "H_103_FORMAT_PARITY": {"verdict": H103FormatParityVerdict.INSUFFICIENT_DATA.value},
            "H_103_LCB_MITIGATION": {"verdict": H103MitigationVerdict.INSUFFICIENT_DATA.value},
            "H_103_HYGIENE": {"passed": False},
        }

    m_list = list(models_results.values())
    n_models = len(m_list)

    # 1. H_103_FORMAT_PARITY
    n_format_artifact = 0
    n_both_positive = 0
    n_both_conservative = 0
    per_model_parity: dict[str, Any] = {}
    for m in m_list:
        pp = m["module2_dual_format_parity"]["parity_pooled_3baselines"]
        dj_1tok = pp["mean_delta_youden_j_1tok"]
        dj_json = pp["mean_delta_youden_j_json"]
        dj_diff = pp["mean_delta_youden_j_json_minus_1tok"]

        diff_abs = abs(float(dj_diff["mean"]))
        diff_ci_excludes_0 = (float(dj_diff["ci95"][0]) > 0.0) or (float(dj_diff["ci95"][1]) < 0.0)
        is_artifact = bool(diff_abs >= 0.05 and diff_ci_excludes_0)
        is_both_pos = bool(
            float(dj_1tok["mean"]) >= 0.03
            and float(dj_1tok["ci95"][0]) > 0.0
            and float(dj_json["mean"]) >= 0.03
            and float(dj_json["ci95"][0]) > 0.0
        )
        is_both_cons = bool(
            float(pp["mean_d_plus_shift_1tok"]) <= -0.02
            and float(pp["mean_d_plus_shift_json"]) <= -0.02
            and float(dj_1tok["mean"]) <= 0.02
            and float(dj_json["mean"]) <= 0.02
            and diff_abs < 0.05
        )
        if is_artifact:
            n_format_artifact += 1
        if is_both_pos:
            n_both_positive += 1
        if is_both_cons:
            n_both_conservative += 1

        per_model_parity[m["model_id"]] = {
            "mean_dj_1tok": float(dj_1tok["mean"]),
            "mean_dj_1tok_ci95": dj_1tok["ci95"],
            "mean_dj_json": float(dj_json["mean"]),
            "mean_dj_json_ci95": dj_json["ci95"],
            "mean_dj_json_minus_1tok": float(dj_diff["mean"]),
            "mean_dj_json_minus_1tok_ci95": dj_diff["ci95"],
            "is_format_artifact": is_artifact,
            "is_both_positive": is_both_pos,
            "is_both_conservative": is_both_cons,
        }

    if n_format_artifact >= 1:
        fp_verdict = H103FormatParityVerdict.FORMAT_ARTIFACT_JSON_DIVERGENCE
    elif n_both_positive == n_models:
        fp_verdict = H103FormatParityVerdict.COMPLEXITY_DRIVEN_BOTH_POSITIVE
    elif n_both_conservative == n_models:
        fp_verdict = H103FormatParityVerdict.CAPABILITY_SPLIT_BOTH_CONSERVATIVE
    else:
        fp_verdict = H103FormatParityVerdict.MIXED_OR_INCONCLUSIVE

    # 2. H_103_LCB_MITIGATION (M_inconclusive on LCB)
    e2e_vs_f = [float(m["module1_lcb_repair"]["e2e_contrasts_at_pi_nat"]["M_inconclusive_minus_F"]["mean"]) for m in m_list]
    e2e_vs_f_sig = sum(
        1 for m in m_list if float(m["module1_lcb_repair"]["e2e_contrasts_at_pi_nat"]["M_inconclusive_minus_F"]["ci95"][0]) > 0.0
    )
    e2e_vs_best3 = [
        float(m["module1_lcb_repair"]["e2e_contrasts_at_pi_nat"]["M_inconclusive_minus_best_of_3_baselines"]["mean"])
        for m in m_list
    ]
    mean_vs_f = sum(e2e_vs_f) / n_models
    mean_vs_best3 = sum(e2e_vs_best3) / n_models
    if e2e_vs_f_sig >= 1 and mean_vs_f > 0.0 and mean_vs_best3 >= -0.005:
        mit_verdict = H103MitigationVerdict.PASS_LOCAL_LCB_MITIGATION
    elif e2e_vs_f_sig >= 1 or mean_vs_f >= 0.02:
        mit_verdict = H103MitigationVerdict.PARTIAL_MITIGATION
    else:
        mit_verdict = H103MitigationVerdict.KILL_MITIGATION_FAILS

    # 3. Hygiene gate
    max_unp_1tok = max(float(m["max_unparseable_rate_1tok"]) for m in m_list)
    max_unp_json = max(float(m["max_unparseable_rate_json"]) for m in m_list)
    min_vmass = min(
        (float(m["min_verdict_prob_mass_1tok"]) for m in m_list if m["min_verdict_prob_mass_1tok"] is not None),
        default=0.0,
    )

    return {
        "H_103_FORMAT_PARITY": {
            "verdict": fp_verdict.value,
            "n_models": n_models,
            "per_model": per_model_parity,
        },
        "H_103_LCB_MITIGATION": {
            "verdict": mit_verdict.value,
            "mean_e2e_M_inconclusive_minus_F": mean_vs_f,
            "n_models_M_inconclusive_vs_F_ci_gt_0": e2e_vs_f_sig,
            "mean_e2e_M_inconclusive_minus_best_of_3": mean_vs_best3,
        },
        "H_103_HYGIENE": {
            "passed": bool(max_unp_1tok < 0.02 and max_unp_json < 0.05 and min_vmass >= 0.90),
            "max_unparseable_rate_1tok": max_unp_1tok,
            "max_unparseable_rate_json": max_unp_json,
            "min_verdict_prob_mass_1tok": min_vmass,
        },
    }


# ---------------------------------------------------------------------------
# Report Rendering & CLI
# ---------------------------------------------------------------------------


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def render_exp103_report(payload: dict[str, Any]) -> str:
    dry = payload["dry_run_estimate"]
    lines = [
        "# EXP-103 Report — Local 24B/32B LiveCodeBench (`n=72`) Exact-Logprobs + Dual-Format Parity",
        "",
        f"- **Mode:** `{payload['mode']}` | **Backend:** `{payload['backend']}` | **Paid USD:** `$0.00` (free Rackmutt GPU ONLY)",
        f"- **Pool:** `n={dry['n_tasks']}` (`{dry['difficulty_counts']}`, `pi_nat={dry['pi_nat_pool']:.4f}`)",
        f"- **Total Calls:** `{dry['total_calls_all_models']}` (`{dry['calls_per_task_per_model']}`/task/model)",
        "",
    ]
    gates = payload.get("gates") or {}
    if gates:
        lines.extend([
            "## Programmatic Gates",
            "",
            f"- **`H_103_FORMAT_PARITY`:** `{gates['H_103_FORMAT_PARITY']['verdict']}`",
            f"- **`H_103_LCB_MITIGATION`:** `{gates['H_103_LCB_MITIGATION']['verdict']}`",
            f"- **`H_103_HYGIENE`:** `passed={gates['H_103_HYGIENE']['passed']}`",
            "",
        ])

    models_res = payload.get("models") or {}
    if models_res:
        lines.extend([
            "## Module 1 — LCB Repair Decomposition & Mitigation (`W / B / S / F / M_inconclusive`)",
            "",
            "| Model | W `s0` | B `d+/d-` | S `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | E2E Best Base | E2E `M_inc` |",
            "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |",
        ])
        for mid, mdata in models_res.items():
            m1 = mdata["module1_lcb_repair"]
            arms = m1["arms"]
            e2e = m1["e2e_at_pi_nat"]
            bb = m1["best_baseline_of_W_B_F_at_pi_nat"]
            def _pair(k: str) -> str:
                return f"{100.0 * arms[k]['d_plus']['full_pass_rate']:.1f}/{100.0 * arms[k]['d_minus']['full_pass_rate']:.1f}"
            lines.append(
                f"| `{mid}` | {100.0 * arms['W']['scratch']['full_pass_rate']:.1f}% | {_pair('B')} | {_pair('S')} | {_pair('F')} | {_pair('M_inconclusive')} "
                f"| `{bb}` ({100.0 * e2e[bb]['acc_at_pi']:.2f}%) | {100.0 * e2e['M_inconclusive']['acc_at_pi']:.2f}% |"
            )
        lines.extend([
            "",
            "## Module 2 — Dual-Format Parity (`Exact 1-Tok Logprobs` vs `Structured JSON`)",
            "",
            "| Model | Mean `ΔJ` (1-tok) | Mean `ΔJ` (JSON) | `JSON - 1tok` (95% CI) | Unp (1tok / JSON) | Min `p(A)+p(R)` |",
            "| :--- | ---: | ---: | :---: | :---: | ---: |",
        ])
        for mid, mdata in models_res.items():
            pp = mdata["module2_dual_format_parity"]["parity_pooled_3baselines"]
            dj1 = pp["mean_delta_youden_j_1tok"]["mean"]
            djj = pp["mean_delta_youden_j_json"]["mean"]
            diff = pp["mean_delta_youden_j_json_minus_1tok"]
            vm = mdata["min_verdict_prob_mass_1tok"]
            vm_s = f"{vm:.4f}" if vm is not None else "n/a"
            lines.append(
                f"| `{mid}` | {100.0 * dj1:+.2f} pp | {100.0 * djj:+.2f} pp "
                f"| {100.0 * diff['mean']:+.2f} [{100.0 * diff['ci95'][0]:+.2f}, {100.0 * diff['ci95'][1]:+.2f}] "
                f"| {100.0 * mdata['max_unparseable_rate_1tok']:.1f}% / {100.0 * mdata['max_unparseable_rate_json']:.1f}% | {vm_s} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _make_synthetic_lcb_pool(n_tasks: int = 8) -> tuple[list[exp101.HardCodingPairedItem], dict[str, Any]]:
    tasks = exp101.make_synthetic_hard_tasks(n_tasks=n_tasks)
    items: list[exp101.HardCodingPairedItem] = []
    for idx, task in enumerate(tasks):
        dp_code, dm_code = exp101.FakeHardDrafter._synth_pair_for_task(task.task_id)
        items.append(
            exp101.HardCodingPairedItem(
                task=task,
                d_plus=exp101.HardCodingDraft(
                    code=dp_code,
                    polarity=exp094.DraftPolarity.TRUE_PASS,
                    public_passed=True,
                    private_passed=True,
                    sample_index=0,
                    drafter_model="synthetic",
                    ast_hash=exp101.normalize_ast_hash(dp_code),
                ),
                d_minus=exp101.HardCodingDraft(
                    code=dm_code,
                    polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
                    public_passed=True,
                    private_passed=False,
                    sample_index=1,
                    drafter_model="synthetic",
                    ast_hash=exp101.normalize_ast_hash(dm_code),
                ),
                natural_pass_rate=0.56,
                n_draws=16,
                n_visible_pass=10,
                n_full_pass=6,
                n_hidden_escape=4,
            )
        )
    meta = {"dataset_id": "synthetic_lcb", "n_paired": len(items), "pi_nat_visible_pass": 0.5674}
    return items, meta


def run_exp103(
    *,
    mode: RunMode = RunMode.DRY_RUN,
    backend: LocalBackend = LocalBackend.HF,
    models: Sequence[str] | None = None,
    pool_path: Path = DEFAULT_LCB_POOL_PATH,
    max_tasks: int = 0,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
    max_new_tokens_code: int = DEFAULT_MAX_NEW_TOKENS_CODE,
    inspect_turn1_max_tokens: int = DEFAULT_INSPECT_TURN1_MAX_TOKENS,
    verdict_1tok_max_tokens: int = DEFAULT_VERDICT_1TOK_MAX_TOKENS,
    verdict_json_max_tokens: int = DEFAULT_VERDICT_JSON_MAX_TOKENS,
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
    sandbox_workers: int = 4,
    seed: int = DEFAULT_SEED,
    bootstrap_iters: int | None = None,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH,
    output_path: Path | None = None,
    report_path: Path | None = None,
    fake_json_format_shift: float = 0.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    is_smoke = mode is RunMode.SYNTHETIC_SMOKE
    eff_backend = LocalBackend.FAKE if is_smoke else backend
    eff_boot = bootstrap_iters if bootstrap_iters is not None else (100 if is_smoke else DEFAULT_BOOTSTRAP_ITERS)
    if models:
        eff_models = list(models)
    elif eff_backend is LocalBackend.FAKE:
        eff_models = list(DEFAULT_FAKE_MODELS)
    else:
        eff_models = list(DEFAULT_LOCAL_MODELS)

    if is_smoke:
        items, pool_meta = _make_synthetic_lcb_pool(n_tasks=max_tasks if max_tasks > 0 else 8)
    else:
        items, pool_meta = exp101.load_hard_pool(pool_path)
        if max_tasks > 0:
            items = items[:max_tasks]

    pi_nat = float(pool_meta.get("pi_nat_visible_pass", 0.5674))
    dry_est = build_exp103_dry_run_estimate(
        models=eff_models, items=items, pool_meta=pool_meta, batch_size=batch_size
    )

    payload: dict[str, Any] = {
        "schema_type": "exp103_lcb_local_parity_v1",
        "exp_id": "EXP-103",
        "mode": mode.value,
        "backend": eff_backend.value,
        "models_evaluated": eff_models,
        "pool_path": str(pool_path) if not is_smoke else "synthetic",
        "pool_meta": pool_meta,
        "n_tasks": len(items),
        "pi_nat": pi_nat,
        "paid_usd": 0.0,
        "zero_anthropic_spend": True,
        "zero_kaggle_spend": True,
        "zero_api_spend": True,
        "seed": seed,
        "dry_run_estimate": dry_est,
        "gates": None,
        "models": {},
        "total_seconds": 0.0,
    }

    if mode is RunMode.DRY_RUN:
        payload["total_seconds"] = max(0.0, time.perf_counter() - t0)
        if output_path is not None:
            _write_strict_json(output_path, payload)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_exp103_report(payload), encoding="utf-8")
        return payload

    ckpt = Exp103CheckpointStore(checkpoint_path)
    models_out: dict[str, dict[str, Any]] = {}
    for m_idx, mid in enumerate(eff_models):
        eff_bs = safe_lcb_batch_size(mid, batch_size)
        if eff_backend is LocalBackend.FAKE or mid.startswith("fake"):
            bk: Any = FakeExp103LocalBackend(
                model_id=mid, seed=seed + 1000 * m_idx, json_format_shift=fake_json_format_shift
            )
        else:
            bk = exp101.Exp101TorchBatchedBackend(
                model_id=mid, batch_size=eff_bs, max_input_length=max_input_length
            )
        try:
            models_out[mid] = evaluate_model_exp103(
                model_id=mid,
                backend=bk,
                ckpt=ckpt,
                items=items,
                pi_nat=pi_nat,
                max_new_tokens_code=max_new_tokens_code,
                inspect_turn1_max_tokens=inspect_turn1_max_tokens,
                verdict_1tok_max_tokens=verdict_1tok_max_tokens,
                verdict_json_max_tokens=verdict_json_max_tokens,
                per_test_timeout_s=sandbox_timeout_s,
                sandbox_workers=sandbox_workers,
                bootstrap_iters=eff_boot,
                seed=seed + 10000 * m_idx,
            )
        finally:
            bk.close()

    payload["models"] = models_out
    payload["gates"] = evaluate_exp103_gates(models_out)
    payload["total_seconds"] = max(0.0, time.perf_counter() - t0)

    if output_path is not None:
        _write_strict_json(output_path, payload)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_exp103_report(payload), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-103: Local 24B/32B LiveCodeBench (n=72) Exact-Logprobs + Dual-Format Parity ($0.00)."
    )
    ap.add_argument("--mode", type=str, default=RunMode.DRY_RUN.value, choices=[m.value for m in RunMode])
    ap.add_argument("--backend", type=str, default=LocalBackend.HF.value, choices=[b.value for b in LocalBackend])
    ap.add_argument("--models", type=str, default="", help="Comma-separated local HF model IDs.")
    ap.add_argument("--pool-path", type=Path, default=DEFAULT_LCB_POOL_PATH)
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all 72 LCB tasks.")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--max-input-length", type=int, default=DEFAULT_MAX_INPUT_LENGTH)
    ap.add_argument("--max-new-tokens-code", type=int, default=DEFAULT_MAX_NEW_TOKENS_CODE)
    ap.add_argument("--inspect-turn1-max-tokens", type=int, default=DEFAULT_INSPECT_TURN1_MAX_TOKENS)
    ap.add_argument("--verdict-1tok-max-tokens", type=int, default=DEFAULT_VERDICT_1TOK_MAX_TOKENS)
    ap.add_argument("--verdict-json-max-tokens", type=int, default=DEFAULT_VERDICT_JSON_MAX_TOKENS)
    ap.add_argument("--sandbox-timeout-s", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S)
    ap.add_argument("--sandbox-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--bootstrap-iters", type=int, default=None)
    ap.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    payload = run_exp103(
        mode=RunMode(args.mode),
        backend=LocalBackend(args.backend),
        models=models,
        pool_path=args.pool_path,
        max_tasks=args.max_tasks,
        batch_size=args.batch_size,
        max_input_length=args.max_input_length,
        max_new_tokens_code=args.max_new_tokens_code,
        inspect_turn1_max_tokens=args.inspect_turn1_max_tokens,
        verdict_1tok_max_tokens=args.verdict_1tok_max_tokens,
        verdict_json_max_tokens=args.verdict_json_max_tokens,
        sandbox_timeout_s=args.sandbox_timeout_s,
        sandbox_workers=args.sandbox_workers,
        seed=args.seed,
        bootstrap_iters=args.bootstrap_iters,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output,
        report_path=args.report,
    )
    dry = payload["dry_run_estimate"]
    print(
        f"[EXP-103] mode={payload['mode']} backend={payload['backend']} "
        f"n_tasks={dry['n_tasks']} models={len(payload['models_evaluated'])} "
        f"total_calls={dry['total_calls_all_models']} paid_usd=$0.00"
    )
    if payload.get("gates"):
        g = payload["gates"]
        print(
            f"[EXP-103] gates: FORMAT_PARITY={g['H_103_FORMAT_PARITY']['verdict']} "
            f"MIT={g['H_103_LCB_MITIGATION']['verdict']} HYGIENE={g['H_103_HYGIENE']['passed']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
