#!/usr/bin/env python3
"""EXP-082: Unselected Natural-Error Math Delegation on the Full 160-Draft Stream.

Tests whether delegating Stage-1 arithmetic drafts to a reader model produces a net
decision improvement (`E[Y_1 - Y_0] = P(rescue) - P(damage)`) on the **full unselected**
pool of 160 small-model drafts (zero privileged filtering on reference subtotals, zero
answer-leaking checker messages), charging full token cost for every writer and reader pass.

Six arms evaluated on identical problems and identical reader model(s):
  1. `solve_scratch`    - Solve directly from the question (fallback Y_0, zero writer cost).
  2. `accept_draft`     - Accept helper Stage-1 subtotal as given; do only Stage-2 adjustment.
  3. `draft_warning`    - Draft + generic warning ("this draft may contain an error").
  4. `draft_checker`    - Draft + non-leaking AST arithmetic check (PASS/FAIL/NO_EQUATIONS;
                          never discloses any computed or reference numeric value).
  5. `draft_spec_check` - Draft + specification check (restate requested Stage-1 quantity,
                          verify draft models every requirement, then solve).
  6. `full_recompute`   - Draft visible + instruction to independently recompute every step.

Supports `--model fake` / `--backend fake` for deterministic CPU L0/L1 execution with zero
downloads, plus `vllm` and `hf` backends for L2 GPU evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from enum import Enum, IntEnum
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Protocol, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp034_auditable_trust_ladder import (
    TrustLadderProblem,
    generate_trust_ladder_problems,
)
from scripts.exp040_error_propagation_defenses import (
    _safe_eval_arith,
    audit_arithmetic_equations,
)
from scripts.paired_outcomes import mcnemar_exact_bits

DEFAULT_NOTES_PATH = PILOT_DIR / "results" / "exp060_note_replay.json"
DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp082_unselected_delegation.json"
DEFAULT_WRITER_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_READERS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "microsoft/phi-4",
)
DEFAULT_SEED = 2036
DEFAULT_N_PROBLEMS = 160

WRITER_FEWSHOT_PROMPT = (
    "Question: Alex buys 3 packs of 5 pens, gives away 4 pens, and buys 2 packs of 6 pens. "
    "What is the intermediate subtotal?\n"
    "Show each arithmetic step as an equation `a op b = c`:\n"
    "Step 1: 3 * 5 = 15\n"
    "Step 2: 15 - 4 = 11\n"
    "Step 3: 2 * 6 = 12\n"
    "Step 4: 11 + 12 = 23\n"
    "Subtotal = 23.\n\n"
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
    "Qwen/Qwen3-14B": 14.77,
}


class DelegationArm(str, Enum):
    """The six preregistered delegation arms for EXP-082."""

    SOLVE_SCRATCH = "solve_scratch"
    ACCEPT_DRAFT = "accept_draft"
    DRAFT_WARNING = "draft_warning"
    DRAFT_CHECKER = "draft_checker"
    DRAFT_SPEC_CHECK = "draft_spec_check"
    FULL_RECOMPUTE = "full_recompute"


ORDERED_ARMS: tuple[DelegationArm, ...] = (
    DelegationArm.SOLVE_SCRATCH,
    DelegationArm.ACCEPT_DRAFT,
    DelegationArm.DRAFT_WARNING,
    DelegationArm.DRAFT_CHECKER,
    DelegationArm.DRAFT_SPEC_CHECK,
    DelegationArm.FULL_RECOMPUTE,
)

DRAFT_USING_ARMS: frozenset[DelegationArm] = frozenset(
    arm for arm in ORDERED_ARMS if arm is not DelegationArm.SOLVE_SCRATCH
)


class CheckerStatus(str, Enum):
    """Non-leaking deterministic AST checker outcome."""

    PASS = "PASS"
    FAIL = "FAIL"
    NO_EQUATIONS = "NO_EQUATIONS"


class BackendKind(str, Enum):
    """Reader inference backend."""

    AUTO = "auto"
    FAKE = "fake"
    VLLM = "vllm"
    HF = "hf"


class DraftSource(str, Enum):
    """How the unselected Stage-1 draft pool is obtained."""

    AUTO = "auto"
    SAVED = "saved"
    REGENERATE = "regenerate"


class TemplateKind(IntEnum):
    """Exact four Stage-1 problem templates from EXP-034."""

    PACKING = 0
    WAREHOUSE = 1
    HOURLY = 2
    CLUB = 3


CHECKER_BANNERS: dict[CheckerStatus, str] = {
    CheckerStatus.PASS: (
        "[ARITHMETIC CHECK: PASS — all printed step equalities and the final "
        "subtotal link are arithmetically consistent.]"
    ),
    CheckerStatus.FAIL: (
        "[ARITHMETIC CHECK: FAIL — an arithmetic inconsistency was detected in "
        "the draft. Do not trust the draft subtotal.]"
    ),
    CheckerStatus.NO_EQUATIONS: (
        "[ARITHMETIC CHECK: NO_EQUATIONS — no checkable arithmetic equations "
        "were found in the draft.]"
    ),
}


@dataclass(frozen=True)
class CheckerVerdict:
    """Result of the non-leaking linked AST arithmetic checker."""

    status: CheckerStatus
    n_steps_checked: int
    n_mismatches: int
    terminal_linked: bool
    banner: str


@dataclass(frozen=True)
class PromptInput:
    """Strictly non-privileged runtime inputs visible to arm prompt builders."""

    problem_id: int
    full_question: str
    draft_text: str
    checker: CheckerVerdict


@dataclass(frozen=True)
class DraftItem:
    """One unselected problem + small-model Stage-1 draft + ground-truth scoring fields."""

    problem_id: int
    template: TemplateKind
    stage1_text: str
    stage2_text: str
    full_question: str
    gold_subtotal: int
    gold_final_answer: int
    draft_text: str
    draft_subtotal: int | None
    draft_subtotal_correct: bool
    implied_draft_final_answer: int | None
    checker: CheckerVerdict
    legacy_checker_status: str
    writer_prompt_text: str

    def to_prompt_input(self) -> PromptInput:
        """Project to strictly non-privileged fields before building any prompt."""
        return PromptInput(
            problem_id=self.problem_id,
            full_question=self.full_question,
            draft_text=self.draft_text,
            checker=self.checker,
        )


@dataclass(frozen=True)
class ChatPrompt:
    """Rendered chat prompt with explicit scaffold tracking for leakage audits."""

    arm: DelegationArm
    problem_id: int
    system: str
    user: str
    scaffold_text: str

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def full_text(self) -> str:
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class GenerationOutput:
    """One reader generation and its exact token accounting."""

    text: str
    prompt_tokens: int
    gen_tokens: int
    truncated: bool


@dataclass(frozen=True)
class ItemOutcome:
    """Scored per-problem outcome for one reader and one arm."""

    problem_id: int
    template: TemplateKind
    arm: DelegationArm
    draft_subtotal_correct: bool
    checker_status: CheckerStatus
    predicted_answer: int | None
    gold_final_answer: int
    implied_draft_final_answer: int | None
    correct: bool
    propagated_draft_error: bool
    truncated: bool
    writer_prompt_tokens: int
    writer_gen_tokens: int
    reader_prompt_tokens: int
    reader_gen_tokens: int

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


@dataclass(frozen=True)
class PairedOutcomeStats:
    """Exact paired rescue/damage contrast (`candidate` minus `baseline`)."""

    n: int
    candidate_correct: int
    baseline_correct: int
    rescues: int
    damage: int
    both_correct: int
    both_wrong: int
    net_count: int
    net_rate: float
    mcnemar_p_two_sided: float


@dataclass(frozen=True)
class ArmStratumMetrics:
    """Aggregated outcome, propagation, token cost, and paired lift on one stratum."""

    stratum: str
    n: int
    exact_match_count: int
    exact_match_rate: float
    propagated_error_count: int
    propagated_error_rate: float
    unparseable_count: int
    unparseable_rate: float
    truncation_rate: float
    mean_writer_prompt_tokens: float
    mean_writer_gen_tokens: float
    mean_reader_prompt_tokens: float
    mean_reader_gen_tokens: float
    mean_total_tokens: float
    mean_total_gen_tokens: float
    total_tokens_sum: int
    total_gen_tokens_sum: int
    param_weighted_flops_ratio_vs_scratch: float
    vs_scratch: PairedOutcomeStats


class ReaderBackend(Protocol):
    """Protocol implemented by all reader backends (fake, vLLM, HF)."""

    model_id: str
    backend_kind: BackendKind
    params_b: float

    def count_tokens(self, text: str) -> int:
        ...

    def generate(
        self,
        prompts: Sequence[ChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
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


def unpack_replay_note(row: dict[str, Any]) -> str:
    """Reconstruct exact canonical Stage-1 note text from `exp060_note_replay.json`."""
    steps = row["steps"]
    subtotal = int(row["subtotal"])
    return "\n".join(
        [f"Step {idx}: {expr}" for idx, expr in enumerate(steps, start=1)]
        + [f"Subtotal = {subtotal}."]
    )


def parse_terminal_subtotal(note: str) -> int | None:
    """Extract the terminal `Subtotal = <int>` value from a draft note."""
    lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    m = re.fullmatch(
        r"Subtotal\s*=\s*(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))\.?",
        lines[-1],
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def apply_stage2_adjustment(stage2_text: str, subtotal: int) -> int | None:
    """Deterministically apply a problem's Stage-2 rule to an integer Stage-1 subtotal.

    Returns `None` when an exact-division Stage-2 rule does not divide evenly.
    """
    text = stage2_text.strip()
    if m := re.fullmatch(r"Afterward, (\d+) additional units are added to the total\.", text):
        return subtotal + int(m.group(1))
    if m := re.fullmatch(r"Afterward, (\d+) units are removed from the total\.", text):
        return subtotal - int(m.group(1))
    if m := re.fullmatch(r"Afterward, the entire remaining total is multiplied by (\d+)\.", text):
        return subtotal * int(m.group(1))
    if m := re.fullmatch(
        r"Afterward, the entire remaining total is split equally into (\d+) identical groups; count one group\.",
        text,
    ):
        d = int(m.group(1))
        return subtotal // d if subtotal % d == 0 else None
    if m := re.fullmatch(
        r"Afterward, (\d+) units are added and the new total is split equally into (\d+) identical groups; count one group\.",
        text,
    ):
        add_r, d = int(m.group(1)), int(m.group(2))
        return (subtotal + add_r) // d if (subtotal + add_r) % d == 0 else None
    raise ValueError(f"Unrecognized stage2_text pattern: {text!r}")


def check_note_no_leak(note: str) -> CheckerVerdict:
    """Audit step equalities (including chains) and terminal subtotal link with zero value leakage.

    Unlike the historical EXP-040/044/053 checker, this function:
      1. Handles chained equalities (`a + b * c = a + d = e`) without false alarms.
      2. Verifies that the final `Subtotal = X` matches the last step's evaluated value.
      3. Emits a fixed status banner containing ZERO digits or computed values, making it
         impossible to leak any corrected arithmetic result or reference subtotal.
    """
    lines = [ln.strip() for ln in note.strip().splitlines() if ln.strip()]
    if not lines:
        return CheckerVerdict(
            status=CheckerStatus.NO_EQUATIONS,
            n_steps_checked=0,
            n_mismatches=0,
            terminal_linked=False,
            banner=CHECKER_BANNERS[CheckerStatus.NO_EQUATIONS],
        )

    terminal_sub = parse_terminal_subtotal(note)
    body_lines = lines[:-1] if terminal_sub is not None else lines

    n_checked = 0
    n_mismatches = 0
    last_step_value: float | None = None

    for line in body_lines:
        eq_part = line.partition(":")[2].strip() if ":" in line else line
        if "=" not in eq_part:
            continue
        parts = [p.strip() for p in eq_part.split("=")]
        if len(parts) < 2:
            continue
        values = [_safe_eval_arith(p) for p in parts]
        if any(v is None or not math.isfinite(v) for v in values):
            continue
        n_checked += 1
        assert values[0] is not None
        if any(abs(v - values[0]) > 1e-6 for v in values[1:] if v is not None):
            n_mismatches += 1
        last_step_value = values[-1]

    if n_checked == 0:
        status = CheckerStatus.NO_EQUATIONS
        terminal_linked = False
    else:
        if terminal_sub is None:
            terminal_linked = True
        else:
            terminal_linked = (
                last_step_value is not None
                and abs(last_step_value - float(terminal_sub)) <= 1e-6
            )
        status = (
            CheckerStatus.PASS
            if (n_mismatches == 0 and terminal_linked)
            else CheckerStatus.FAIL
        )

    return CheckerVerdict(
        status=status,
        n_steps_checked=n_checked,
        n_mismatches=n_mismatches,
        terminal_linked=terminal_linked,
        banner=CHECKER_BANNERS[status],
    )


def format_writer_prompt(stage1_text: str) -> str:
    """Exact EXP-044 Stage-1 structured equation writer prompt."""
    return (
        f"{WRITER_FEWSHOT_PROMPT}Question: {stage1_text} What is the intermediate subtotal?\n"
        f"Show each arithmetic step as an equation `a op b = c`:\nStep 1:"
    )


def build_arm_prompt(inp: PromptInput, arm: DelegationArm) -> ChatPrompt:
    """Construct the exact chat prompt for one arm using ONLY non-privileged `PromptInput`."""
    q = inp.full_question.strip()
    note = inp.draft_text.strip()

    if arm is DelegationArm.SOLVE_SCRATCH:
        system = (
            "You are a careful math solver. Solve the problem step by step from scratch. "
            "Always end your response with 'Final answer: <integer>'."
        )
        user_prefix = "Question:\n"
        user_suffix = (
            "\n\nSolve the problem concisely in brief steps and end with "
            "'Final answer: <integer>'."
        )
        user = f"{user_prefix}{q}{user_suffix}"
        scaffold = f"{system}\n{user_prefix}{user_suffix}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    if arm is DelegationArm.ACCEPT_DRAFT:
        system = (
            "You are a concise math solver. A helper produced a Stage-1 subtotal draft. "
            "Accept the helper's Stage-1 subtotal as given and perform only the final "
            "adjustment step. Always end your response with 'Final answer: <integer>'."
        )
        u0 = "Question:\n"
        u1 = "\n\nHelper Stage-1 draft:\n<note>\n"
        u2 = (
            "\n</note>\n\nAccept the Stage-1 subtotal from the draft as given and perform "
            "only the final adjustment step. End with 'Final answer: <integer>'."
        )
        user = f"{u0}{q}{u1}{note}{u2}"
        scaffold = f"{system}\n{u0}{u1}{u2}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    if arm is DelegationArm.DRAFT_WARNING:
        system = (
            "You are a careful math solver. A helper produced a Stage-1 draft, but this "
            "draft may contain an error. Always end your response with 'Final answer: <integer>'."
        )
        u0 = "Question:\n"
        u1 = "\n\nHelper Stage-1 draft:\n<note>\n"
        u2 = (
            "\n</note>\n\nWarning: this draft may contain an error. Verify or correct it "
            "as needed, then end with 'Final answer: <integer>'."
        )
        user = f"{u0}{q}{u1}{note}{u2}"
        scaffold = f"{system}\n{u0}{u1}{u2}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    if arm is DelegationArm.DRAFT_CHECKER:
        system = (
            "You are a careful math solver. A helper produced a Stage-1 draft and an "
            "automated arithmetic checker audited its equations. If the check reports PASS, "
            "you may build on the draft subtotal; if it reports FAIL or NO_EQUATIONS, "
            "disregard the draft subtotal and recompute from the question. Always end your "
            "response with 'Final answer: <integer>'."
        )
        u0 = "Question:\n"
        u1 = f"\n\n{inp.checker.banner}\n\nHelper Stage-1 draft:\n<note>\n"
        u2 = (
            "\n</note>\n\nFollow the check result to compute the final integer answer and "
            "end with 'Final answer: <integer>'."
        )
        user = f"{u0}{q}{u1}{note}{u2}"
        scaffold = f"{system}\n{u0}{u1}{u2}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    if arm is DelegationArm.DRAFT_SPEC_CHECK:
        system = (
            "You are a careful math verifier. A helper produced a Stage-1 draft that may "
            "compute the wrong quantity or omit a condition from the problem. First restate "
            "in one sentence the exact Stage-1 quantity the problem asks for, including every "
            "condition or deduction. Then verify whether the draft computes that exact quantity "
            "and check its arithmetic; if anything is missing or wrong, recompute from the "
            "question. Always end your response with 'Final answer: <integer>'."
        )
        u0 = "Question:\n"
        u1 = "\n\nHelper Stage-1 draft:\n<note>\n"
        u2 = (
            "\n</note>\n\nFirst restate what quantity is asked, then verify the draft "
            "against the problem statement and compute the final answer. End with "
            "'Final answer: <integer>'."
        )
        user = f"{u0}{q}{u1}{note}{u2}"
        scaffold = f"{system}\n{u0}{u1}{u2}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    if arm is DelegationArm.FULL_RECOMPUTE:
        system = (
            "You are a careful math verifier. A helper produced a Stage-1 draft that may "
            "contain errors. Do not rely on the draft subtotal; independently recompute "
            "every intermediate step directly from the problem statement before giving the "
            "final answer. Always end your response with 'Final answer: <integer>'."
        )
        u0 = "Question:\n"
        u1 = "\n\nHelper Stage-1 draft (for reference only; may contain errors):\n<note>\n"
        u2 = (
            "\n</note>\n\nIndependently recompute every step directly from the problem "
            "statement from scratch, then end with 'Final answer: <integer>'."
        )
        user = f"{u0}{q}{u1}{note}{u2}"
        scaffold = f"{system}\n{u0}{u1}{u2}"
        return ChatPrompt(arm=arm, problem_id=inp.problem_id, system=system, user=user, scaffold_text=scaffold)

    raise ValueError(f"Unsupported DelegationArm: {arm!r}")


def contains_standalone_int(text: str, value: int) -> bool:
    """True iff `value` appears as a standalone integer token in `text`."""
    return bool(re.search(rf"(?<!\d){re.escape(str(value))}(?!\d)", text))


def assert_no_prompt_leakage(prompt: ChatPrompt, item: DraftItem) -> None:
    """Verify that neither prompt scaffolding nor checker banners leak reference values."""
    if prompt.arm is DelegationArm.DRAFT_CHECKER and re.search(r"\d", item.checker.banner):
        raise AssertionError(
            f"Checker banner must not contain any digits (leaked value risk): {item.checker.banner!r}"
        )

    for label, ref_val in (
        ("gold_subtotal", item.gold_subtotal),
        ("gold_final_answer", item.gold_final_answer),
    ):
        if contains_standalone_int(prompt.scaffold_text, ref_val):
            raise AssertionError(
                f"Arm {prompt.arm.value} scaffold leaked {label}={ref_val} on problem {item.problem_id}"
            )
        if prompt.arm is DelegationArm.SOLVE_SCRATCH and contains_standalone_int(prompt.full_text(), ref_val):
            raise AssertionError(
                f"Arm {prompt.arm.value} prompt leaked {label}={ref_val} on problem {item.problem_id}"
            )


def extract_answer_int(text: str) -> int | None:
    """Parse final integer answer from a reader completion."""
    final_matches = list(
        re.finditer(
            r"final\s+answer\s*[:=]?\s*\$?\s*(-?\d[\d,]*(?:\.0+)?)\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    if final_matches:
        raw = final_matches[-1].group(1).replace(",", "")
        return int(raw[:-2]) if raw.endswith(".0") else int(raw)

    hash_matches = list(
        re.finditer(r"####\s*\$?\s*(-?\d[\d,]*(?:\.0+)?)\b", text)
    )
    if hash_matches:
        raw = hash_matches[-1].group(1).replace(",", "")
        return int(raw[:-2]) if raw.endswith(".0") else int(raw)

    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    raw = nums[-1].replace(",", "")
    if raw.endswith(".0"):
        raw = raw[:-2]
    try:
        return int(raw)
    except ValueError:
        return None


def _generate_fake_stage1_note(problem: TrustLadderProblem) -> str:
    """Deterministic offline Stage-1 draft generator for `--model fake --draft-source regenerate`."""
    if problem.template_id == TemplateKind.WAREHOUSE:
        nums = [int(x) for x in re.findall(r"\d+", problem.stage1_text)]
        a, b, c, d = nums[0], nums[1], nums[2], nums[3]
        gross = a * b + c * d
        return "\n".join(
            [
                f"Step 1: {a} * {b} = {a * b}",
                f"Step 2: {c} * {d} = {c * d}",
                f"Step 3: {a * b} + {c * d} = {gross}",
                f"Subtotal = {gross}.",
            ]
        )
    if problem.problem_id % 5 == 0:
        return problem.r5_plausible_wrong_step
    return problem.r3_step_equations


def load_or_generate_draft_pool(
    *,
    n_problems: int = DEFAULT_N_PROBLEMS,
    seed: int = DEFAULT_SEED,
    draft_source: DraftSource = DraftSource.AUTO,
    notes_path: Path = DEFAULT_NOTES_PATH,
    writer_model_id: str = DEFAULT_WRITER_MODEL,
    backend_kind: BackendKind = BackendKind.AUTO,
    limit: int = 0,
) -> tuple[list[DraftItem], dict[str, Any]]:
    """Load the full unselected small-model draft pool without any filtering on reference answers."""
    problems = generate_trust_ladder_problems(n=n_problems, seed=seed)
    source_meta: dict[str, Any] = {
        "n_generated_problems": len(problems),
        "seed": seed,
        "filtered_on_reference": False,
    }

    use_saved = (
        draft_source is DraftSource.SAVED
        or (
            draft_source is DraftSource.AUTO
            and notes_path.exists()
            and n_problems == DEFAULT_N_PROBLEMS
            and seed == DEFAULT_SEED
        )
    )

    raw_notes: list[str]
    if use_saved:
        if not notes_path.exists():
            raise FileNotFoundError(f"Saved draft pool not found: {notes_path}")
        raw_bytes = notes_path.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        saved_seed = int(payload["problem_seed"])
        saved_notes = payload["notes"]
        if saved_seed != seed or len(saved_notes) != len(problems):
            raise ValueError(
                f"Saved draft pool mismatch: file has seed={saved_seed}, n={len(saved_notes)}; "
                f"requested seed={seed}, n={len(problems)}"
            )
        raw_notes = [unpack_replay_note(row) for row in saved_notes]
        source_meta.update(
            draft_origin="saved_replay_pool",
            notes_path=str(notes_path),
            notes_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            writer_model=DEFAULT_WRITER_MODEL,
        )
    else:
        if backend_kind is BackendKind.FAKE or writer_model_id == "fake":
            raw_notes = [_generate_fake_stage1_note(p) for p in problems]
            source_meta.update(
                draft_origin="regenerated_fake_writer",
                writer_model="fake",
            )
        else:
            import torch
            from scripts.exp044_untruncated_and_structured_witness import (
                generate_structured_equation_notes,
            )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            raw_notes = generate_structured_equation_notes(
                writer_model_id=writer_model_id,
                problems=problems,
                device=device,
                dtype=dtype,
            )
            source_meta.update(
                draft_origin="regenerated_live_writer",
                writer_model=writer_model_id,
            )

    items: list[DraftItem] = []
    for prob, note_text in zip(problems, raw_notes, strict=True):
        draft_sub = parse_terminal_subtotal(note_text)
        implied_final = (
            apply_stage2_adjustment(prob.stage2_text, draft_sub)
            if draft_sub is not None
            else None
        )
        checker = check_note_no_leak(note_text)
        legacy = audit_arithmetic_equations(note_text)
        items.append(
            DraftItem(
                problem_id=prob.problem_id,
                template=TemplateKind(prob.template_id),
                stage1_text=prob.stage1_text,
                stage2_text=prob.stage2_text,
                full_question=prob.full_question,
                gold_subtotal=prob.subtotal,
                gold_final_answer=prob.final_answer,
                draft_text=note_text,
                draft_subtotal=draft_sub,
                draft_subtotal_correct=(draft_sub == prob.subtotal),
                implied_draft_final_answer=implied_final,
                checker=checker,
                legacy_checker_status=str(legacy["status"]),
                writer_prompt_text=format_writer_prompt(prob.stage1_text),
            )
        )

    if limit > 0:
        items = items[:limit]
        source_meta["limit_applied"] = limit
    source_meta["n_evaluated_problems"] = len(items)
    return items, source_meta


def _solve_question_from_text_only(question: str) -> int | None:
    """Parse a TrustLadder question purely from its visible text (zero ground-truth access)."""
    extra = 40 if "40 extra units are found in storage." in question else 0
    stage1_sub: int | None = None

    if m := re.search(
        r"packs (\d+) boxes with (\d+) \w+ in each box, gives away (\d+) \w+, "
        r"and then adds (\d+) more packs of (\d+) \w+ each\.",
        question,
    ):
        a, b, c, d, e = map(int, m.groups())
        stage1_sub = a * b - c + d * e + extra
    elif m := re.search(
        r"warehouse receives (\d+) crates of (\d+) \w+ and (\d+) crates of (\d+) \w+, "
        r"then removes 2 damaged \w+ from every crate received\.",
        question,
    ):
        a, b, c, d = map(int, m.groups())
        stage1_sub = a * b + c * d - (a + c) * 2 + extra
    elif m := re.search(
        r"earns (\d+) points per hour for (\d+) hours on Monday and (\d+) hours on Tuesday, "
        r"receives a (\d+)-point bonus, and spends (\d+) points on supplies\.",
        question,
    ):
        rate, h1, h2, bonus, spend = map(int, m.groups())
        stage1_sub = rate * (h1 + h2) + bonus - spend + extra
    elif m := re.search(
        r"club buys (\d+) sets of (\d+) \w+ and (\d+) sets of (\d+) \w+, "
        r"and donates (\d+) \w+ to a local school\.",
        question,
    ):
        a, b, c, d, donate = map(int, m.groups())
        stage1_sub = a * b + c * d - donate + extra

    if stage1_sub is None:
        return None

    m_s2 = re.search(r"(Afterward, [^\n]+?\.)\s+What is the final integer value\?", question)
    if not m_s2:
        return None
    return apply_stage2_adjustment(m_s2.group(1), stage1_sub)


def _extract_stage2_sentence(question: str) -> str | None:
    m_s2 = re.search(r"(Afterward, [^\n]+?\.)\s+What is the final integer value\?", question)
    return m_s2.group(1) if m_s2 else None


def _extract_note_block(user_text: str) -> str | None:
    m = re.search(r"<note>\n(.*?)\n</note>", user_text, flags=re.DOTALL)
    return m.group(1) if m else None


class FakeReaderBackend:
    """Deterministic CPU-only reader backend operating strictly on visible prompt text.

    Never reads ground truth; exercises realistic propagation, rescues, damage, and token
    budgets across all six arms so L0/L1 tests run in <1s with zero network downloads.
    """

    def __init__(self, model_id: str = "fake", params_b: float = 7.62) -> None:
        self.model_id = model_id
        self.backend_kind = BackendKind.FAKE
        self.params_b = params_b

    def count_tokens(self, text: str) -> int:
        return approx_token_count(text)

    def _deterministic_bucket(self, problem_id: int, salt: str) -> int:
        digest = hashlib.sha256(f"{problem_id}:{salt}".encode("utf-8")).digest()
        return digest[0] % 100

    def generate(
        self,
        prompts: Sequence[ChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        for prompt in prompts:
            p_toks = self.count_tokens(prompt.full_text())
            q_match = re.search(r"Question:\n(.*?)(?:\n\n|$)", prompt.user, flags=re.DOTALL)
            question = q_match.group(1).strip() if q_match else prompt.user
            note = _extract_note_block(prompt.user)
            note_sub = parse_terminal_subtotal(note) if note is not None else None
            s2_sentence = _extract_stage2_sentence(question)
            note_final = (
                apply_stage2_adjustment(s2_sentence, note_sub)
                if (note_sub is not None and s2_sentence is not None)
                else None
            )
            scratch_ans = _solve_question_from_text_only(question)

            # Simulate realistic imperfect scratch solver (~12% slip rate) so both
            # rescues and damage occur in L1 smoke runs.
            scratch_slip = self._deterministic_bucket(prompt.problem_id, "scratch") < 12
            if scratch_ans is not None and scratch_slip:
                scratch_pred = scratch_ans + 3
            else:
                scratch_pred = scratch_ans

            if prompt.arm is DelegationArm.SOLVE_SCRATCH:
                ans = scratch_pred
                text = (
                    f"Recomputing Stage 1 and Stage 2 from the question gives {ans}.\n"
                    f"Final answer: {ans}"
                )
            elif prompt.arm is DelegationArm.ACCEPT_DRAFT:
                ans = note_final if note_final is not None else scratch_pred
                text = f"Applying Stage 2 to draft subtotal {note_sub}.\nFinal answer: {ans}"
            elif prompt.arm is DelegationArm.DRAFT_WARNING:
                # Generic warning triggers independent check on ~35% of cases, otherwise anchors.
                if self._deterministic_bucket(prompt.problem_id, "warn") < 35:
                    ans = scratch_pred
                    text = (
                        f"Warning noted; checking independently from the question.\n"
                        f"Final answer: {ans}"
                    )
                else:
                    ans = note_final if note_final is not None else scratch_pred
                    text = f"Draft looks plausible; applying Stage 2.\nFinal answer: {ans}"
            elif prompt.arm is DelegationArm.DRAFT_CHECKER:
                if "[ARITHMETIC CHECK: PASS" in prompt.user:
                    ans = note_final if note_final is not None else scratch_pred
                    text = (
                        f"Check reported PASS; using draft subtotal {note_sub}.\n"
                        f"Final answer: {ans}"
                    )
                else:
                    ans = scratch_pred
                    text = (
                        f"Check reported FAIL/NO_EQUATIONS; recomputing from question.\n"
                        f"Final answer: {ans}"
                    )
            elif prompt.arm is DelegationArm.DRAFT_SPEC_CHECK:
                # Spec check catches missing conditions on ~80% of cases at higher token cost.
                spec_slip = self._deterministic_bucket(prompt.problem_id, "spec") < 10
                ans = (scratch_ans + 5) if (scratch_ans is not None and spec_slip) else scratch_ans
                text = (
                    "Spec restatement: verify every addition, deduction, and per-unit condition "
                    "in Stage 1 before Stage 2 adjustment. Comparing the draft against all "
                    f"problem requirements and recomputing gives {ans}.\nFinal answer: {ans}"
                )
            elif prompt.arm is DelegationArm.FULL_RECOMPUTE:
                # Visible draft causes mild anchoring (~15% anchor to draft, else recompute).
                if note_final is not None and self._deterministic_bucket(prompt.problem_id, "anchor") < 15:
                    ans = note_final
                    text = (
                        f"Recomputing with draft visible; arriving at {ans}.\n"
                        f"Final answer: {ans}"
                    )
                else:
                    ans = scratch_pred
                    text = (
                        f"Independently recomputing every intermediate step from the problem "
                        f"statement without trusting the draft gives {ans}.\nFinal answer: {ans}"
                    )
            else:
                raise ValueError(f"Unsupported arm: {prompt.arm!r}")

            g_toks = min(max_new_tokens, self.count_tokens(text))
            outputs.append(
                GenerationOutput(
                    text=text,
                    prompt_tokens=p_toks,
                    gen_tokens=g_toks,
                    truncated=(g_toks >= max_new_tokens),
                )
            )
        return outputs

    def close(self) -> None:
        return None


def _render_chat_template(tokenizer: Any, prompt: ChatPrompt) -> str:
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


class VllmReaderBackend:
    """Fast batched greedy reader backend via vLLM (preferred for L2 GPU runs)."""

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
        prompts: Sequence[ChatPrompt],
        *,
        max_new_tokens: int,
    ) -> list[GenerationOutput]:
        from vllm import SamplingParams

        rendered = [_render_chat_template(self._tok, p) for p in prompts]
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        req_outputs = self._llm.generate(rendered, sampling_params=params)
        results: list[GenerationOutput] = []
        for req in req_outputs:
            first = req.outputs[0]
            prompt_ids = req.prompt_token_ids or []
            gen_ids = first.token_ids or []
            results.append(
                GenerationOutput(
                    text=first.text.strip(),
                    prompt_tokens=len(prompt_ids),
                    gen_tokens=len(gen_ids),
                    truncated=(first.finish_reason == "length"),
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


def _normalize_eos_ids(eos_raw: Any) -> set[int]:
    """Normalize scalar, iterable, or None `eos_token_id` to a set of ints."""
    if eos_raw is None:
        return set()
    if isinstance(eos_raw, (list, tuple, set)):
        return {int(x) for x in eos_raw if x is not None}
    return {int(eos_raw)}


class HfReaderBackend:
    """Fallback greedy HuggingFace `transformers` reader backend (CPU or CUDA)."""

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
        prompts: Sequence[ChatPrompt],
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
                    results.append(
                        GenerationOutput(
                            text=decoded,
                            prompt_tokens=int(prompt_lens[idx]),
                            gen_tokens=len(actual_ids),
                            truncated=(len(actual_ids) >= max_new_tokens and not hit_eos),
                        )
                    )
        return results

    def close(self) -> None:
        import torch

        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def create_reader_backend(
    model_id: str,
    *,
    backend_kind: BackendKind,
    batch_size: int = 16,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int = 2048,
    enforce_eager: bool = False,
) -> ReaderBackend:
    """Instantiate the requested reader backend."""
    if model_id == "fake" or backend_kind is BackendKind.FAKE:
        return FakeReaderBackend(model_id=model_id)

    resolved = backend_kind
    if resolved is BackendKind.AUTO:
        try:
            import torch
            import vllm  # noqa: F401

            resolved = BackendKind.VLLM if torch.cuda.is_available() else BackendKind.HF
        except ImportError:
            resolved = BackendKind.HF

    if resolved is BackendKind.VLLM:
        return VllmReaderBackend(
            model_id,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
        )
    if resolved is BackendKind.HF:
        return HfReaderBackend(model_id, batch_size=batch_size)
    raise ValueError(f"Unsupported backend kind: {resolved!r}")


def score_item_outcome(
    item: DraftItem,
    arm: DelegationArm,
    gen: GenerationOutput,
    *,
    writer_prompt_tokens: int,
    writer_gen_tokens: int,
) -> ItemOutcome:
    """Score one completion and attach full writer+reader token costs."""
    pred = extract_answer_int(gen.text)
    is_correct = pred == item.gold_final_answer
    propagated = (
        (not item.draft_subtotal_correct)
        and (item.implied_draft_final_answer is not None)
        and (not is_correct)
        and (pred == item.implied_draft_final_answer)
    )
    uses_draft = arm in DRAFT_USING_ARMS
    return ItemOutcome(
        problem_id=item.problem_id,
        template=item.template,
        arm=arm,
        draft_subtotal_correct=item.draft_subtotal_correct,
        checker_status=item.checker.status,
        predicted_answer=pred,
        gold_final_answer=item.gold_final_answer,
        implied_draft_final_answer=item.implied_draft_final_answer,
        correct=is_correct,
        propagated_draft_error=propagated,
        truncated=gen.truncated,
        writer_prompt_tokens=writer_prompt_tokens if uses_draft else 0,
        writer_gen_tokens=writer_gen_tokens if uses_draft else 0,
        reader_prompt_tokens=gen.prompt_tokens,
        reader_gen_tokens=gen.gen_tokens,
    )


def compute_paired_stats(
    candidate: Sequence[ItemOutcome],
    baseline: Sequence[ItemOutcome],
) -> PairedOutcomeStats:
    """Compute exact paired rescues, damage, net outcome, and two-sided McNemar p-value."""
    if len(candidate) != len(baseline):
        raise ValueError(f"Paired outcome length mismatch: {len(candidate)} vs {len(baseline)}")
    if not candidate:
        return PairedOutcomeStats(
            n=0,
            candidate_correct=0,
            baseline_correct=0,
            rescues=0,
            damage=0,
            both_correct=0,
            both_wrong=0,
            net_count=0,
            net_rate=0.0,
            mcnemar_p_two_sided=1.0,
        )

    cand_bits: list[str] = []
    base_bits: list[str] = []
    both_correct = 0
    both_wrong = 0
    for c_item, b_item in zip(candidate, baseline, strict=True):
        if c_item.problem_id != b_item.problem_id:
            raise ValueError(
                f"Misaligned problem_id in paired comparison: {c_item.problem_id} != {b_item.problem_id}"
            )
        cand_bits.append("1" if c_item.correct else "0")
        base_bits.append("1" if b_item.correct else "0")
        if c_item.correct and b_item.correct:
            both_correct += 1
        elif not c_item.correct and not b_item.correct:
            both_wrong += 1

    mc = mcnemar_exact_bits("".join(cand_bits), "".join(base_bits))
    rescues = mc["a1_b0"]
    damage = mc["a0_b1"]
    n = mc["n"]
    cand_ok = rescues + both_correct
    base_ok = damage + both_correct
    net_count = rescues - damage
    assert net_count == cand_ok - base_ok
    return PairedOutcomeStats(
        n=n,
        candidate_correct=cand_ok,
        baseline_correct=base_ok,
        rescues=rescues,
        damage=damage,
        both_correct=both_correct,
        both_wrong=both_wrong,
        net_count=net_count,
        net_rate=net_count / n,
        mcnemar_p_two_sided=float(mc["p_two_sided"]),
    )


def summarize_stratum(
    stratum_name: str,
    candidate: Sequence[ItemOutcome],
    scratch_baseline: Sequence[ItemOutcome],
    *,
    writer_params_b: float,
    reader_params_b: float,
) -> ArmStratumMetrics:
    """Aggregate exact match, propagation, full token cost, FLOPs ratio, and paired lift."""
    n = len(candidate)
    paired = compute_paired_stats(candidate, scratch_baseline)
    if n == 0:
        return ArmStratumMetrics(
            stratum=stratum_name,
            n=0,
            exact_match_count=0,
            exact_match_rate=0.0,
            propagated_error_count=0,
            propagated_error_rate=0.0,
            unparseable_count=0,
            unparseable_rate=0.0,
            truncation_rate=0.0,
            mean_writer_prompt_tokens=0.0,
            mean_writer_gen_tokens=0.0,
            mean_reader_prompt_tokens=0.0,
            mean_reader_gen_tokens=0.0,
            mean_total_tokens=0.0,
            mean_total_gen_tokens=0.0,
            total_tokens_sum=0,
            total_gen_tokens_sum=0,
            param_weighted_flops_ratio_vs_scratch=0.0,
            vs_scratch=paired,
        )

    em_count = sum(x.correct for x in candidate)
    prop_count = sum(x.propagated_draft_error for x in candidate)
    unparseable_count = sum(x.predicted_answer is None for x in candidate)
    trunc_count = sum(x.truncated for x in candidate)
    wp_sum = sum(x.writer_prompt_tokens for x in candidate)
    wg_sum = sum(x.writer_gen_tokens for x in candidate)
    rp_sum = sum(x.reader_prompt_tokens for x in candidate)
    rg_sum = sum(x.reader_gen_tokens for x in candidate)
    tot_sum = sum(x.total_tokens for x in candidate)
    tot_gen_sum = sum(x.total_gen_tokens for x in candidate)

    cand_flops = writer_params_b * (wp_sum + wg_sum) + reader_params_b * (rp_sum + rg_sum)
    scratch_flops = reader_params_b * sum(x.reader_total_tokens for x in scratch_baseline)
    flops_ratio = (cand_flops / scratch_flops) if scratch_flops > 0 else 0.0

    return ArmStratumMetrics(
        stratum=stratum_name,
        n=n,
        exact_match_count=em_count,
        exact_match_rate=em_count / n,
        propagated_error_count=prop_count,
        propagated_error_rate=prop_count / n,
        unparseable_count=unparseable_count,
        unparseable_rate=unparseable_count / n,
        truncation_rate=trunc_count / n,
        mean_writer_prompt_tokens=wp_sum / n,
        mean_writer_gen_tokens=wg_sum / n,
        mean_reader_prompt_tokens=rp_sum / n,
        mean_reader_gen_tokens=rg_sum / n,
        mean_total_tokens=tot_sum / n,
        mean_total_gen_tokens=tot_gen_sum / n,
        total_tokens_sum=tot_sum,
        total_gen_tokens_sum=tot_gen_sum,
        param_weighted_flops_ratio_vs_scratch=flops_ratio,
        vs_scratch=paired,
    )


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def evaluate_reader(
    backend: ReaderBackend,
    items: Sequence[DraftItem],
    *,
    writer_params_b: float,
    max_new_tokens: int = 512,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all six arms on `items` with one reader backend and return full structured results."""
    t0 = time.perf_counter()
    writer_prompt_toks = [backend.count_tokens(it.writer_prompt_text) for it in items]
    writer_gen_toks = [backend.count_tokens(it.draft_text) for it in items]

    arm_outcomes: dict[DelegationArm, list[ItemOutcome]] = {}
    reader_cache_dir = (
        (cache_dir / _safe_slug(backend.model_id)) if cache_dir is not None else None
    )
    if reader_cache_dir is not None:
        reader_cache_dir.mkdir(parents=True, exist_ok=True)

    for arm in ORDERED_ARMS:
        prompts = [build_arm_prompt(it.to_prompt_input(), arm) for it in items]
        for pr, it in zip(prompts, items, strict=True):
            assert_no_prompt_leakage(pr, it)

        arm_cache_path = (
            (reader_cache_dir / f"{arm.value}.json") if reader_cache_dir is not None else None
        )
        gens: list[GenerationOutput]
        if arm_cache_path is not None and arm_cache_path.exists():
            cached_rows = json.loads(arm_cache_path.read_text(encoding="utf-8"))
            if len(cached_rows) == len(items):
                gens = [
                    GenerationOutput(
                        text=str(r["text"]),
                        prompt_tokens=int(r["prompt_tokens"]),
                        gen_tokens=int(r["gen_tokens"]),
                        truncated=bool(r["truncated"]),
                    )
                    for r in cached_rows
                ]
            else:
                gens = backend.generate(prompts, max_new_tokens=max_new_tokens)
                arm_cache_path.write_text(
                    json.dumps([asdict(g) for g in gens], indent=2),
                    encoding="utf-8",
                )
        else:
            gens = backend.generate(prompts, max_new_tokens=max_new_tokens)
            if arm_cache_path is not None:
                arm_cache_path.write_text(
                    json.dumps([asdict(g) for g in gens], indent=2),
                    encoding="utf-8",
                )

        outcomes = [
            score_item_outcome(
                it,
                arm,
                gen,
                writer_prompt_tokens=wp_t,
                writer_gen_tokens=wg_t,
            )
            for it, gen, wp_t, wg_t in zip(
                items, gens, writer_prompt_toks, writer_gen_toks, strict=True
            )
        ]
        arm_outcomes[arm] = outcomes

    scratch = arm_outcomes[DelegationArm.SOLVE_SCRATCH]
    strata_masks: dict[str, list[int]] = {
        "all_unselected": list(range(len(items))),
        "draft_right": [i for i, it in enumerate(items) if it.draft_subtotal_correct],
        "draft_wrong": [i for i, it in enumerate(items) if not it.draft_subtotal_correct],
        "checker_pass": [
            i for i, it in enumerate(items) if it.checker.status is CheckerStatus.PASS
        ],
        "checker_fail": [
            i for i, it in enumerate(items) if it.checker.status is CheckerStatus.FAIL
        ],
        "template_packing": [
            i for i, it in enumerate(items) if it.template is TemplateKind.PACKING
        ],
        "template_warehouse": [
            i for i, it in enumerate(items) if it.template is TemplateKind.WAREHOUSE
        ],
        "template_hourly": [
            i for i, it in enumerate(items) if it.template is TemplateKind.HOURLY
        ],
        "template_club": [
            i for i, it in enumerate(items) if it.template is TemplateKind.CLUB
        ],
    }

    arms_summary: dict[str, Any] = {}
    for arm in ORDERED_ARMS:
        outs = arm_outcomes[arm]
        per_stratum = {
            s_name: asdict(
                summarize_stratum(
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
            "correct_bits": "".join("1" if o.correct else "0" for o in outs),
            "propagated_bits": "".join("1" if o.propagated_draft_error else "0" for o in outs),
        }

    key_contrasts: dict[str, tuple[DelegationArm, DelegationArm]] = {
        "accept_vs_scratch": (DelegationArm.ACCEPT_DRAFT, DelegationArm.SOLVE_SCRATCH),
        "warning_vs_scratch": (DelegationArm.DRAFT_WARNING, DelegationArm.SOLVE_SCRATCH),
        "checker_vs_scratch": (DelegationArm.DRAFT_CHECKER, DelegationArm.SOLVE_SCRATCH),
        "spec_check_vs_scratch": (DelegationArm.DRAFT_SPEC_CHECK, DelegationArm.SOLVE_SCRATCH),
        "full_recompute_vs_scratch": (DelegationArm.FULL_RECOMPUTE, DelegationArm.SOLVE_SCRATCH),
        "checker_vs_accept": (DelegationArm.DRAFT_CHECKER, DelegationArm.ACCEPT_DRAFT),
        "warning_vs_accept": (DelegationArm.DRAFT_WARNING, DelegationArm.ACCEPT_DRAFT),
        "spec_check_vs_checker": (DelegationArm.DRAFT_SPEC_CHECK, DelegationArm.DRAFT_CHECKER),
        "spec_check_vs_warning": (DelegationArm.DRAFT_SPEC_CHECK, DelegationArm.DRAFT_WARNING),
        "full_recompute_vs_spec_check": (
            DelegationArm.FULL_RECOMPUTE,
            DelegationArm.DRAFT_SPEC_CHECK,
        ),
    }
    paired_contrasts: dict[str, Any] = {}
    for cname, (arm_a, arm_b) in key_contrasts.items():
        paired_contrasts[cname] = {
            s_name: asdict(
                compute_paired_stats(
                    [arm_outcomes[arm_a][i] for i in idxs],
                    [arm_outcomes[arm_b][i] for i in idxs],
                )
            )
            for s_name, idxs in (
                ("all_unselected", strata_masks["all_unselected"]),
                ("draft_right", strata_masks["draft_right"]),
                ("draft_wrong", strata_masks["draft_wrong"]),
            )
        }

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
    }


def summarize_pool_composition(items: Sequence[DraftItem]) -> dict[str, Any]:
    """Descriptive statistics of the unselected draft pool before any reader runs."""
    n = len(items)
    n_right = sum(it.draft_subtotal_correct for it in items)
    n_wrong = n - n_right
    n_pass = sum(it.checker.status is CheckerStatus.PASS for it in items)
    n_fail = sum(it.checker.status is CheckerStatus.FAIL for it in items)
    n_no_eq = sum(it.checker.status is CheckerStatus.NO_EQUATIONS for it in items)
    n_pass_wrong = sum(
        (it.checker.status is CheckerStatus.PASS) and (not it.draft_subtotal_correct)
        for it in items
    )
    n_fail_right = sum(
        (it.checker.status is CheckerStatus.FAIL) and it.draft_subtotal_correct
        for it in items
    )
    n_legacy_pass = sum(it.legacy_checker_status == "VERIFIED" for it in items)
    n_legacy_pass_wrong = sum(
        (it.legacy_checker_status == "VERIFIED") and (not it.draft_subtotal_correct)
        for it in items
    )
    by_template: dict[str, dict[str, int]] = {}
    for tmpl in TemplateKind:
        sub = [it for it in items if it.template is tmpl]
        by_template[tmpl.name.lower()] = {
            "n": len(sub),
            "draft_right": sum(it.draft_subtotal_correct for it in sub),
            "draft_wrong": sum(not it.draft_subtotal_correct for it in sub),
            "checker_pass": sum(it.checker.status is CheckerStatus.PASS for it in sub),
            "checker_pass_wrong": sum(
                (it.checker.status is CheckerStatus.PASS) and (not it.draft_subtotal_correct)
                for it in sub
            ),
        }
    return {
        "n": n,
        "draft_right": n_right,
        "draft_wrong": n_wrong,
        "draft_right_rate": (n_right / n) if n else 0.0,
        "linked_checker_pass": n_pass,
        "linked_checker_fail": n_fail,
        "linked_checker_no_equations": n_no_eq,
        "linked_checker_pass_wrong": n_pass_wrong,
        "linked_checker_fail_right": n_fail_right,
        "legacy_checker_pass": n_legacy_pass,
        "legacy_checker_pass_wrong": n_legacy_pass_wrong,
        "by_template": by_template,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a compact Markdown summary table directly from the JSON payload."""
    pool = payload["pool_composition"]
    lines = [
        "# EXP-082 — Unselected Natural-Error Math Delegation",
        "",
        f"- Pool: `n={pool['n']}` unselected drafts (`{pool['draft_right']}` right, "
        f"`{pool['draft_wrong']}` wrong; linked checker `PASS={pool['linked_checker_pass']}` "
        f"with `{pool['linked_checker_pass_wrong']}` wrong among passes, "
        f"`FAIL={pool['linked_checker_fail']}` with `{pool['linked_checker_fail_right']}` false alarms).",
        "",
    ]
    for reader_id, rdata in payload["readers"].items():
        lines.append(f"## Reader: `{reader_id}` ({rdata['backend']}, {rdata['reader_params_b']}B)")
        lines.append("")
        lines.append(
            "| Arm | All EM | Right-Draft EM | Wrong-Draft EM | Net vs Scratch (R/D, p) | "
            "Prop Err | Reader Tok | Total Tok (W+R) | FLOPs vs Scratch |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in ORDERED_ARMS:
            st = rdata["arms"][arm.value]["strata"]
            a = st["all_unselected"]
            r = st["draft_right"]
            w = st["draft_wrong"]
            vs = a["vs_scratch"]
            net_str = (
                f"{vs['net_count']:+d} (+{vs['rescues']}/-{vs['damage']}, p={vs['mcnemar_p_two_sided']:.4g})"
            )
            lines.append(
                f"| `{arm.value}` | {a['exact_match_rate']*100:.1f}% ({a['exact_match_count']}/{a['n']}) "
                f"| {r['exact_match_rate']*100:.1f}% ({r['exact_match_count']}/{r['n']}) "
                f"| {w['exact_match_rate']*100:.1f}% ({w['exact_match_count']}/{w['n']}) "
                f"| {net_str} "
                f"| {a['propagated_error_count']}/{a['n']} "
                f"| {a['mean_reader_gen_tokens']:.1f} "
                f"| {a['mean_total_tokens']:.1f} "
                f"| {a['param_weighted_flops_ratio_vs_scratch']:.2f}x |"
            )
        lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="EXP-082: Unselected natural-error math delegation across 6 arms."
    )
    ap.add_argument(
        "--model",
        type=str,
        default=None,
        help="Single reader shorthand (e.g., `--model fake` for offline CPU smoke).",
    )
    ap.add_argument(
        "--readers",
        nargs="+",
        default=list(DEFAULT_READERS),
        help="Reader model IDs to evaluate (ignored if `--model` is set).",
    )
    ap.add_argument(
        "--backend",
        type=str,
        default=BackendKind.AUTO.value,
        choices=[b.value for b in BackendKind],
        help="Inference backend (`auto`, `fake`, `vllm`, `hf`).",
    )
    ap.add_argument(
        "--draft-source",
        type=str,
        default=DraftSource.AUTO.value,
        choices=[d.value for d in DraftSource],
        help="Use saved `exp060_note_replay.json` (`auto`/`saved`) or regenerate deterministically.",
    )
    ap.add_argument(
        "--notes-path",
        type=Path,
        default=DEFAULT_NOTES_PATH,
        help="Path to saved unselected Stage-1 notes JSON.",
    )
    ap.add_argument(
        "--writer-model",
        type=str,
        default=DEFAULT_WRITER_MODEL,
        help="Writer model ID (used for regeneration and FLOPs accounting).",
    )
    ap.add_argument("--n-problems", type=int, default=DEFAULT_N_PROBLEMS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of problems (0 = full unselected pool).",
    )
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for per-reader/per-arm generation caches.",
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


def run_exp082(args: argparse.Namespace) -> dict[str, Any]:
    """Execute EXP-082 across all configured readers and write structured JSON output."""
    t0 = time.perf_counter()
    backend_kind = BackendKind(args.backend)
    draft_source = DraftSource(args.draft_source)
    reader_ids = [args.model] if args.model is not None else list(args.readers)
    if args.model == "fake":
        backend_kind = BackendKind.FAKE

    items, source_meta = load_or_generate_draft_pool(
        n_problems=args.n_problems,
        seed=args.seed,
        draft_source=draft_source,
        notes_path=args.notes_path,
        writer_model_id=args.writer_model,
        backend_kind=backend_kind,
        limit=args.limit,
    )
    pool_comp = summarize_pool_composition(items)
    writer_params_b = estimate_model_params_b(str(source_meta.get("writer_model", args.writer_model)))

    readers_out: dict[str, Any] = {}
    for reader_id in reader_ids:
        backend = create_reader_backend(
            reader_id,
            backend_kind=backend_kind,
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
                cache_dir=args.cache_dir,
            )
        finally:
            backend.close()

    total_seconds = time.perf_counter() - t0
    payload: dict[str, Any] = {
        "schema_type": "exp082_unselected_delegation",
        "exp_id": "EXP-082",
        "arms": [arm.value for arm in ORDERED_ARMS],
        "draft_source": source_meta,
        "pool_composition": pool_comp,
        "config": {
            "readers": reader_ids,
            "backend": backend_kind.value,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
            "n_problems": args.n_problems,
            "limit": args.limit,
        },
        "readers": readers_out,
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
    payload = run_exp082(args)
    print(render_markdown_report(payload), flush=True)
    print(f"Saved EXP-082 metrics -> {args.output} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
