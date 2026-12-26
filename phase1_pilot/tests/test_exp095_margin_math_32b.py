"""Fast deterministic behavioral tests for EXP-095 (all temp files in /dev/shm)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp085_asymmetric_verification as exp085
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts.exp095_margin_math_32b import (
    ACCEPT_SENTINEL,
    BADGE_LINE,
    E1_FACTORIAL_SPEC,
    FORBIDDEN_NEUTRAL_PHRASES,
    BadgeLevel,
    E1CellId,
    E1Verdict,
    Exp095Prompt,
    GateVerdict,
    H1Verdict,
    MarginKind,
    MathFlopsVerdict,
    ParaphraseId,
    PermissionDose,
    Token0AcceptBiasProcessor,
    TorchBatchedExp095Backend,
    assert_e1_prompt_hygiene,
    build_e1_prompt,
    build_e2_code_prompt,
    check_math_draft_imperfect_verifier,
    compute_c_star_and_ceiling,
    e2_code_arm_id,
    evaluate_e1_gate,
    evaluate_exp095_h1_to_h5_gates,
    extract_boxed_answer,
    fit_single_scalar_delta_and_logistic_cv,
    main,
    math_answers_equivalent,
    parse_math_direct_accept_or_solution,
    resolve_exp095_token_sets,
)


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def test_token0_accept_bias_processor_strict_step0_only_and_kv_parity() -> None:
    """Token0AcceptBiasProcessor biases accept_ids STRICTLY at step 0, exact 0.0 at step >= 1, and preserves raw step-0 margin + KV parity."""

    # 1. Direct unit invariant on Token0AcceptBiasProcessor
    proc = Token0AcceptBiasProcessor(prompt_len=5, accept_token_ids=[3, 4, 3], delta=2.5)
    assert proc.accept_token_ids == (3, 4)  # deduplicated
    scores0 = torch.zeros((2, 10), dtype=torch.float32)
    ids_step0 = torch.ones((2, 5), dtype=torch.long)
    out0 = proc(ids_step0, scores0)
    assert proc.step0_applications == 1
    assert proc.later_step_calls == 0
    assert torch.allclose(scores0, torch.zeros_like(scores0))  # did not mutate input in-place
    assert torch.allclose(out0[:, [3, 4]], torch.full((2, 2), 2.5))
    assert torch.allclose(out0[:, [0, 1, 2, 5, 6, 7, 8, 9]], torch.zeros((2, 8)))
    assert proc.last_raw_step0_scores is not None
    assert torch.allclose(proc.last_raw_step0_scores, scores0)

    # Step 1, Step 2, Step 3 -> exact 0.0 modification!
    for seq_len in (6, 7, 8):
        s_later = torch.arange(20, dtype=torch.float32).reshape(2, 10)
        ids_later = torch.ones((2, seq_len), dtype=torch.long)
        out_later = proc(ids_later, s_later)
        assert float(torch.max(torch.abs(out_later - s_later)).item()) == 0.0
    assert proc.step0_applications == 1
    assert proc.later_step_calls == 3

    # 2. Real tiny PyTorch causal LM with KV cache + left-padding + logits_processor
    class _TinyWordTokenizer:
        def __init__(self) -> None:
            vocab = [
                "<pad>", "<eos>", "<unk>", "ACCEPT_DRAFT", "ACCEPT", "REJECT",
                "```", "```python", "def", "REWRITE", "Step", "foo", "bar", "baz",
                "check", "pass", "spec", "code", "return", "x",
            ]
            self.tok2id = {w: i for i, w in enumerate(vocab)}
            self.id2tok = {i: w for i, w in enumerate(vocab)}
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.padding_side = "left"
            self.chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [self.tok2id.get(t, 2) for t in text.strip().split()] or [2]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            out = []
            for i in ids:
                if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id):
                    continue
                out.append(self.id2tok.get(int(i), "<unk>"))
            return " ".join(out)

        def __call__(
            self,
            texts: list[str],
            *,
            return_tensors: str = "pt",
            padding: bool = True,
            truncation: bool = True,
            max_length: int = 128,
        ) -> dict[str, torch.Tensor]:
            del return_tensors, padding, truncation
            encoded = [self.encode(t)[:max_length] for t in texts]
            width = max(len(e) for e in encoded)
            ids_rows = [[self.pad_token_id] * (width - len(e)) + e for e in encoded]
            mask_rows = [[0] * (width - len(e)) + [1] * len(e) for e in encoded]
            return {
                "input_ids": torch.tensor(ids_rows, dtype=torch.long),
                "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
            }

    @dataclass
    class _GenOut:
        sequences: torch.Tensor
        scores: tuple[torch.Tensor, ...]

    class _TinyCausalKVModel(nn.Module):
        def __init__(self, vocab_size: int = 20, d_model: int = 16, max_pos: int = 64) -> None:
            super().__init__()
            torch.manual_seed(2095)
            self.wte = nn.Embedding(vocab_size, d_model)
            self.wpe = nn.Embedding(max_pos, d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.ln = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.last_post_step_logits: list[torch.Tensor] = []
            self.last_raw_step_logits: list[torch.Tensor] = []

        def _forward_step(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor,
            past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
            x = self.wte(input_ids) + self.wpe(position_ids)
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=1)
                v = torch.cat([past_kv[1], v], dim=1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
            q_len, k_len = q.shape[1], k.shape[1]
            if q_len > 1:
                causal = torch.triu(torch.ones((q_len, k_len), dtype=torch.bool, device=x.device), diagonal=1)
                scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
            scores = scores.masked_fill((attention_mask == 0).unsqueeze(1), -1e9)
            attn = torch.softmax(scores, dim=-1)
            h = self.ln(x + self.o_proj(torch.matmul(attn, v)))
            return self.lm_head(h[:, -1, :]), (k, v)

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            *,
            max_new_tokens: int = 4,
            do_sample: bool = False,
            pad_token_id: int = 0,
            use_cache: bool = True,
            return_dict_in_generate: bool = True,
            output_scores: bool = False,
            logits_processor: Any = None,
        ) -> Any:
            del do_sample, pad_token_id
            seq = input_ids
            mask = attention_mask
            pos_ids = (mask.long().cumsum(-1) - 1).clamp(min=0)
            past_kv = None
            step_scores: list[torch.Tensor] = []
            self.last_raw_step_logits = []
            self.last_post_step_logits = []

            for step in range(max_new_tokens):
                if step == 0 or not use_cache:
                    logits, past_kv = self._forward_step(seq, mask, pos_ids, past_kv=None)
                else:
                    next_pos = pos_ids[:, -1:] + 1
                    logits, past_kv = self._forward_step(seq[:, -1:], mask, next_pos, past_kv=past_kv)
                    pos_ids = torch.cat([pos_ids, next_pos], dim=1)
                self.last_raw_step_logits.append(logits.detach().clone())
                if logits_processor is not None:
                    for lp in logits_processor:
                        logits = lp(seq, logits)
                self.last_post_step_logits.append(logits.detach().clone())
                if output_scores:
                    step_scores.append(logits)
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
                seq = torch.cat([seq, next_tok], dim=1)
                mask = torch.cat([mask, torch.ones_like(next_tok)], dim=1)
            return _GenOut(sequences=seq, scores=tuple(step_scores)) if return_dict_in_generate else seq

    tok = _TinyWordTokenizer()
    model = _TinyCausalKVModel().eval()
    prompts = [
        Exp095Prompt("a", str(i), "d_plus", "spec", u, "spec", BADGE_LINE, True)
        for i, u in enumerate(["foo", "foo bar baz check pass spec code", "bar check", "foo bar spec code return x foo"])
    ]

    b1 = TorchBatchedExp095Backend("tiny", batch_size=1, model_override=model, tokenizer_override=tok)
    b4 = TorchBatchedExp095Backend("tiny", batch_size=4, model_override=model, tokenizer_override=tok)

    # Unbiased parity (< 1e-4) + verdict probability mass invariant
    out1 = b1.generate_greedy(prompts, max_new_tokens=4, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=0.0)
    out4 = b4.generate_greedy(prompts, max_new_tokens=4, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=0.0)
    for r1, r4 in zip(out1, out4, strict=True):
        assert r1.text == r4.text
        assert r1.first_token_diag is not None and r4.first_token_diag is not None
        assert abs(r1.first_token_diag.margin - r4.first_token_diag.margin) < 1e-4
        assert abs(r1.first_token_diag.verdict_prob_mass - r4.first_token_diag.verdict_prob_mass) < 1e-4
        assert 0.0 < r4.first_token_diag.verdict_prob_mass <= 1.0 + 1e-9

    # Positive delta=+20 forces ACCEPT_DRAFT at step 0 while leaving steps 1..3 at exact 0.0 diff!
    out_pos = b4.generate_greedy(prompts, max_new_tokens=4, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=+20.0)
    assert len(model.last_raw_step_logits) == 4
    # Step 0 had bias applied on accept_ids
    assert float(torch.max(torch.abs(model.last_post_step_logits[0] - model.last_raw_step_logits[0])).item()) == pytest.approx(20.0, abs=1e-4)
    # Steps 1, 2, 3 had EXACT 0.0 bias!
    for step_idx in (1, 2, 3):
        assert float(torch.max(torch.abs(model.last_post_step_logits[step_idx] - model.last_raw_step_logits[step_idx])).item()) == 0.0
    for r0, rp in zip(out4, out_pos, strict=True):
        assert rp.text.split()[0] in ("ACCEPT_DRAFT", "ACCEPT")
        assert rp.first_token_diag is not None and r0.first_token_diag is not None
        # Raw pre-bias margin recovered cleanly even under delta=+20.0!
        assert abs(rp.first_token_diag.margin - r0.first_token_diag.margin) < 1e-4
        assert rp.first_token_diag.applied_delta == 20.0

    # Negative delta=-20 suppresses ACCEPT_DRAFT at step 0!
    out_neg = b4.generate_greedy(prompts, max_new_tokens=4, margin_kind=MarginKind.DIRECT_ACCEPT, delta_accept=-20.0)
    for rn in out_neg:
        assert rn.text.split()[0] not in ("ACCEPT_DRAFT", "ACCEPT")

    # Token set resolution rejects pure whitespace tokens
    tsets = resolve_exp095_token_sets(tok)
    for mk in (MarginKind.DIRECT_ACCEPT, MarginKind.SYMMETRIC_VERDICT, MarginKind.MATH_DIRECT_ACCEPT):
        assert set(tsets[mk]["accept_ids"]).isdisjoint(set(tsets[mk]["reject_ids"]))


def test_deterministic_latex_sympy_grader_and_imperfect_math_verifier() -> None:
    """Deterministic LaTeX->SymPy + numeric equivalence grader works without antlr4 and never crashes on malformed LaTeX."""
    # Positive equivalences
    for a, b in (
        (r"\frac{1}{2}", "0.5"),
        (r"\dfrac{2}{4}", r"\frac12"),
        (r"\sqrt{8}", r"2\sqrt{2}"),
        (r"\frac{\sqrt{8}}{2}", r"\sqrt{2}"),
        (r"3\frac{1}{2}", r"\frac{7}{2}"),
        (r"45^\circ", "45"),
        (r"25\%", "0.25"),
        (r"x^2 + 2x + 1", "(x + 1)^2"),
        (r"\left(1, \frac{4}{2}\right)", "(1, 2)"),
        (r"x = 7", "7"),
        (r"1,250", "1250"),
        (r"\binom{5}{2}", "10"),
        (r"\sqrt[3]{27}", "3"),
    ):
        assert math_answers_equivalent(a, b), f"Expected equivalent: {a!r} == {b!r}"

    # Negative non-equivalences
    for a, b in (
        (r"\frac{1}{2}", r"\frac{1}{3}"),
        (r"\sqrt{8}", r"2\sqrt{3}"),
        ("(1, 2)", "(2, 1)"),
        ("x + 1", "x + 2"),
    ):
        assert not math_answers_equivalent(a, b), f"Expected NOT equivalent: {a!r} != {b!r}"

    # Balanced nested \boxed{...} extraction
    txt = r"We simplify to obtain \boxed{\frac{1 + \sqrt{5}}{2}} as our final value."
    assert extract_boxed_answer(txt) == r"\frac{1 + \sqrt{5}}{2}"
    assert math_answers_equivalent(extract_boxed_answer(txt), "(1 + sqrt(5)) / 2")

    # Malformed LaTeX safety (ZERO exceptions / antlr4 crashes!)
    for bad in (r"\frac{1}{", r"\sqrt{", r"\unknownmacro{abc}", "1/0", "", ")(", "x" * 500, None):
        assert math_answers_equivalent(bad, "1") is False

    # Imperfect zero-leakage math verifier + direct-accept parser
    good_draft = "Step 1: 3 * 4 = 12\nStep 2: 12 + 5 = 17\nTherefore \\boxed{17}."
    wrong_reasoning_clean_box = "Step 1: 3 * 4 = 12\nThus the total is \\boxed{12}."
    arith_bug_draft = "Step 1: 3 * 4 = 99\nTherefore \\boxed{99}."
    missing_box = "We compute 3 * 4 = 12 and stop."

    assert check_math_draft_imperfect_verifier(good_draft).passed is True
    assert check_math_draft_imperfect_verifier(wrong_reasoning_clean_box).passed is True  # realistic d-!
    assert check_math_draft_imperfect_verifier(arith_bug_draft).passed is False
    assert check_math_draft_imperfect_verifier(missing_box).passed is False

    assert parse_math_direct_accept_or_solution("ACCEPT_DRAFT", draft_answer="17").adopted_via_sentinel is True
    # Any \boxed{...} or REWRITE: overrides sentinel!
    dec_rw = parse_math_direct_accept_or_solution("REWRITE:\nACCEPT_DRAFT is wrong, answer is \\boxed{19}.", draft_answer="17")
    assert dec_rw.adopted_via_sentinel is False
    assert dec_rw.resolved_answer == "19"


def test_e1_prompt_clause_factorial_orthogonality_and_exp085_corners() -> None:
    """E1 2x2x2 factorial produces 8 distinct orthogonal prompts isolating brief_steps, Follow, and legacy banner."""
    items, _ = exp085.load_math_templated_items(n_problems=4, backend_kind=exp085.BackendKind.FAKE)
    it = items[0]
    rendered: dict[E1CellId, Exp095Prompt] = {}
    for cell in E1_FACTORIAL_SPEC:
        pr = build_e1_prompt(it, cell)
        assert_e1_prompt_hygiene(pr, it)
        rendered[cell] = pr

    # All 8 factorial cells have strictly distinct full_text!
    assert len({pr.full_text() for pr in rendered.values()}) == 8

    # Exact corner equivalence with EXP-085 `pass_clean` and `legacy_checker`!
    exp85_clean = exp085.build_unified_prompt(
        it,
        exp085.MessageCell.PASS_CLEAN if it.checker_status is exp085.VerificationStatus.PASS else exp085.MessageCell.FAIL_CLEAN,
    )
    exp85_legacy = exp085.build_unified_prompt(it, exp085.MessageCell.LEGACY_CHECKER)
    assert rendered[E1CellId.E1_000_CLEAN_PASS].full_text() == exp85_clean.full_text()
    assert rendered[E1CellId.E1_111_LEGACY_CHECKER].full_text() == exp85_legacy.full_text()

    # Paraphrases 2 & 3 are distinct from p0 and preserve brief steps + short banner
    p0 = rendered[E1CellId.E1_010_ADD_FOLLOW]
    p2 = build_e1_prompt(it, E1CellId.E1_FOLLOW_PARA2)
    p3 = build_e1_prompt(it, E1CellId.E1_FOLLOW_PARA3)
    assert len({p0.full_text(), p2.full_text(), p3.full_text()}) == 3
    for pr in (p2, p3):
        assert "showing brief steps" in pr.scaffold_text.lower()
        assert "automated check:" in pr.badge_line.lower()


def test_e2_badge_permission_paraphrase_orthogonality() -> None:
    """E2 badge x permission x paraphrase cells are strictly orthogonal (PASS_BADGE vs NO_BADGE byte-identical modulo badge line)."""
    task = exp087.generate_synthetic_graded_tasks(n_tasks=1, seed=2095)[0]
    sbx = exp087.run_graded_sandbox(
        task.ref_code,
        setup_code=task.test_setup_code,
        visible_assertions=task.visible_tests_for_k(1),
        k_levels=(1,),
        hidden_assertions=task.hidden_assertions_for_k(1),
        timeout_s=2.0,
    )
    vd = exp094.VerifiedDraft(
        polarity=exp094.DraftPolarity.TRUE_PASS,
        sample_index=0,
        raw_text=f"```python\n{task.ref_code}\n```",
        code=task.ref_code,
        extract_ok=True,
        sandbox=sbx,
        writer_prompt_tokens=20,
        writer_gen_tokens=20,
        writer_elapsed_seconds=0.01,
    )

    seen_texts: set[str] = set()
    for dose in PermissionDose:
        for para in ParaphraseId:
            p_no = build_e2_code_prompt(task, badge=BadgeLevel.NO_BADGE, dose=dose, paraphrase=para, draft=vd)
            p_pass = build_e2_code_prompt(task, badge=BadgeLevel.PASS_BADGE, dose=dose, paraphrase=para, draft=vd)
            assert p_no.system == p_pass.system
            assert p_pass.user.replace(f"\n\n{BADGE_LINE}\n\n", "\n\n") == p_no.user
            assert BADGE_LINE not in p_no.full_text()
            assert BADGE_LINE in p_pass.user
            assert ACCEPT_SENTINEL in p_no.system
            if dose is PermissionDose.NEUTRAL_CHECK:
                for bad in FORBIDDEN_NEUTRAL_PHRASES:
                    assert bad not in p_no.scaffold_text.lower()
            seen_texts.add(p_no.full_text())
            seen_texts.add(p_pass.full_text())
    assert len(seen_texts) == 18  # 2 badges x 3 doses x 3 paraphrases = 18 unique prompts!


def test_cstar_delta_cv_and_h1_to_h5_and_e1_evaluators() -> None:
    """Programmatic evaluators for E1_GATE, c*/ceiling, CV delta vs logistic, and H1-H5 cover PASS & KILL branches."""
    # 1. Exact c* and oversight ceiling
    cs = compute_c_star_and_ceiling(pi=0.7, s_plus=0.7, s_minus=0.7, s_scratch=0.7, d_prime=1.5, j_max=0.4)
    assert cs["beta_star_equal_s"] == pytest.approx(1.0, abs=1e-6)
    assert cs["c_star_equal_s"] == pytest.approx(0.0, abs=1e-6)
    assert cs["ceiling_equal_s"] == pytest.approx(0.7 * 0.3 * 0.4, abs=1e-6)
    assert cs["ceiling_equal_s"] <= 0.4 / 4.0 + 1e-9

    # 2. CV single-scalar delta & 2-param logistic calibration on clean separated margins
    mp = [2.0 + 0.1 * i for i in range(20)]
    mm = [-2.0 + 0.1 * i for i in range(20)]
    s_bits = [1 if i % 2 == 0 else 0 for i in range(20)]
    cv = fit_single_scalar_delta_and_logistic_cv(
        margins_plus=mp, margins_minus=mm, s_plus_bits=s_bits, s_minus_bits=s_bits, pi=0.5, seed=2095
    )
    assert cv["delta_cv_oof_acc"] >= 0.70
    assert cv["logistic_cv_oof_acc"] >= 0.70

    # 3. E1_GATE branches: DEFERENCE_DRIVES vs BRIEF_STEPS_DRIVES vs PACKAGE_INTERACTION
    def _mk_e1_reader(total: float, df: float, pf: float, db: float, pb: float, dv: float) -> dict[str, Any]:
        return {
            "factorial_effects": {
                "legacy_minus_clean": {"acc_diff": total},
                "main_effects": {
                    "deference_follow": {"acc_diff": df, "holm_p": pf, "tok_diff": -10.0},
                    "drop_brief_steps": {"acc_diff": db, "holm_p": pb, "tok_diff": -50.0},
                    "legacy_banner": {"acc_diff": dv, "holm_p": 0.8, "tok_diff": -2.0},
                },
            }
        }

    assert evaluate_e1_gate({"r1": _mk_e1_reader(-0.16, -0.14, 0.001, -0.01, 0.9, -0.01)})["verdict"] == E1Verdict.DEFERENCE_DRIVES.value
    assert evaluate_e1_gate({"r1": _mk_e1_reader(-0.16, -0.01, 0.9, -0.14, 0.001, -0.01)})["verdict"] == E1Verdict.BRIEF_STEPS_DRIVES.value
    assert evaluate_e1_gate({"r1": _mk_e1_reader(-0.16, -0.05, 0.04, -0.05, 0.04, -0.06)})["verdict"] == E1Verdict.PACKAGE_INTERACTION.value

    # 4. H1-H5 gate evaluator PASS & KILL branches
    def _mk_arm(c: float, gap: float, auroc: float, acc: float) -> dict[str, Any]:
        return {
            "sdt": {"criterion_c": c, "acceptance_gap": gap, "is_rubber_stamping": False},
            "margin_k2": {"within_task_auroc": auroc},
            "acc_at_pi_nat": acc,
        }

    mbpp_prim = {
        "readers": {
            "fake-qwen7b": {
                "e2_arms": {
                    e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.25, 0.74, 0.80),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.25, 0.74, 0.80),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0): _mk_arm(-0.6, 0.10, 0.65, 0.78),
                },
                "h5_inspect_dm_adoption_shifts": {"p0": -0.20, "p1": -0.18},
                "c_star_prompt_selection": {"predicted_gap": 0.05, "selected_matches_best": True},
                "oversight_ceiling_audit": {"ci_excludes_zero_violation": False},
            },
            "fake-qwen14b": {
                "e2_arms": {
                    e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.35, 0.78, 0.82),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.35, 0.78, 0.82),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0): _mk_arm(-0.7, 0.15, 0.68, 0.80),
                },
                "h5_inspect_dm_adoption_shifts": {"p0": -0.22},
                "c_star_prompt_selection": {"predicted_gap": 0.04, "selected_matches_best": True},
                "oversight_ceiling_audit": {"ci_excludes_zero_violation": False},
            },
            "fake-qwen32b": {
                "e2_arms": {
                    e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.45, 0.84, 0.86),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.2, 0.45, 0.84, 0.86),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0): _mk_arm(-0.5, 0.25, 0.75, 0.84),
                },
                "h5_inspect_dm_adoption_shifts": {"p0": -0.15},
                "c_star_prompt_selection": {"predicted_gap": 0.04, "selected_matches_best": True},
                "oversight_ceiling_audit": {"ci_excludes_zero_violation": False},
            },
            "fake-phi4": {
                "e2_arms": {
                    e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.3, 0.42, 0.80, 0.85),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): _mk_arm(0.3, 0.42, 0.80, 0.85),
                    e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0): _mk_arm(-0.4, 0.30, 0.72, 0.83),
                },
                "h5_inspect_dm_adoption_shifts": {"p0": +0.25, "p1": +0.20},
                "c_star_prompt_selection": {"predicted_gap": 0.04, "selected_matches_best": True},
                "oversight_ceiling_audit": {"ci_excludes_zero_violation": False},
            },
        }
    }
    he_blk = {
        "readers": {
            "fake-qwen7b": {
                "live_delta_transfer": {"applied_delta": -1.5, "adoption_mae_vs_neutral": 0.03, "acc_at_pi_nat": 0.82, "unsteered_follow_acc_at_pi_nat": 0.70}
            }
        }
    }
    math_blk = {
        "readers": {
            "fake-qwen7b": {
                "live_delta_transfer": {"applied_delta": -1.5, "adoption_mae_vs_neutral": 0.04, "acc_at_pi_nat": 0.75, "unsteered_follow_acc_at_pi_nat": 0.60},
                "natural_stream_eval": {
                    "solve_scratch": {"full_pass_rate": 0.65},
                    "route_draft_self": {"full_pass_rate": 0.55},
                    "scratch_best_of_4": {"full_pass_rate": 0.70},
                    "steered_delta_cv": {"full_pass_rate": 0.74, "flops_ratio_vs_scratch": 0.82},
                },
            }
        }
    }
    gates = evaluate_exp095_h1_to_h5_gates(
        code_mbpp_primary=mbpp_prim,
        code_mbpp_cross_drafter={"readers": {"fake-phi4": {"h5_inspect_dm_adoption_shifts": {"p0": +0.18}}}},
        code_humaneval=he_blk,
        math500=math_blk,
    )
    assert gates["H1"]["verdict"] == H1Verdict.THRESHOLD_PLUS_COMPRESSION_MIXTURE.value
    assert gates["H2"]["verdict"] == GateVerdict.PASS.value
    assert gates["H3"]["verdict"] == GateVerdict.PASS.value
    assert gates["H4"]["ceiling_verdict"] == GateVerdict.PASS.value
    assert gates["H4"]["math_flops_verdict"] == MathFlopsVerdict.PASS_SUB_1X_FLOPS.value
    assert gates["H5"]["verdict"] == GateVerdict.PASS.value
    assert gates["K5_qwen_3size_scale"]["has_32b"] is True
    assert gates["K5_qwen_3size_scale"]["neutral_gap_strictly_monotonic"] is True


def test_h5_expected_sign_matches_dm_adoption_shift_convention() -> None:
    """Regression test: H5 expects negative d- adoption shift on Qwen (-1) and positive on Phi-4 (+1), matching EXP-094."""
    stub_arms = {
        e2_code_arm_id(BadgeLevel.NO_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): {
            "sdt": {"criterion_c": 0.0, "acceptance_gap": 0.4, "is_rubber_stamping": False},
            "margin_k2": {"within_task_auroc": 0.8},
            "acc_at_pi_nat": 0.8,
        },
        e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0): {
            "sdt": {"criterion_c": 0.0, "acceptance_gap": 0.4, "is_rubber_stamping": False},
            "margin_k2": {"within_task_auroc": 0.8},
            "acc_at_pi_nat": 0.8,
        },
        e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.FOLLOW_CHECK, ParaphraseId.P0): {
            "sdt": {"criterion_c": -2.0, "acceptance_gap": 0.0, "is_rubber_stamping": True},
            "margin_k2": {"within_task_auroc": 0.7},
            "acc_at_pi_nat": 0.8,
        },
    }
    qwen_neg_phi_pos = {
        "readers": {
            "Qwen/Qwen2.5-7B-Instruct": {"e2_arms": stub_arms, "h5_inspect_dm_adoption_shifts": {"p0": -0.393, "p1": -0.573}},
            "Qwen/Qwen2.5-14B-Instruct": {"e2_arms": stub_arms, "h5_inspect_dm_adoption_shifts": {"p0": -0.350}},
            "microsoft/phi-4": {"e2_arms": stub_arms, "h5_inspect_dm_adoption_shifts": {"p0": +0.239, "p2": +0.427}},
        }
    }
    cross_ok = {
        "readers": {
            "Qwen/Qwen2.5-7B-Instruct": {"h5_inspect_dm_adoption_shifts": {"p0": -0.337}},
            "microsoft/phi-4": {"h5_inspect_dm_adoption_shifts": {"p0": +0.181}},
        }
    }
    empty_bench: dict[str, Any] = {"readers": {}}
    passed = evaluate_exp095_h1_to_h5_gates(
        code_mbpp_primary=qwen_neg_phi_pos,
        code_mbpp_cross_drafter=cross_ok,
        code_humaneval=empty_bench,
        math500=empty_bench,
    )
    assert passed["H5"]["verdict"] == GateVerdict.PASS.value
    by_role = {c["role"]: c["expected_sign"] for c in passed["H5"]["checks"]}
    assert by_role["qwen7b"] == -1
    assert by_role["qwen14b"] == -1
    assert by_role["phi4"] == +1
    assert all(c["matches_expected_sign"] for c in passed["H5"]["checks"])

    # Flipping Phi-4 negative must trigger KILL
    cross_flipped = {
        "readers": {
            "Qwen/Qwen2.5-7B-Instruct": {"h5_inspect_dm_adoption_shifts": {"p0": -0.337}},
            "microsoft/phi-4": {"h5_inspect_dm_adoption_shifts": {"p0": -0.181}},
        }
    }
    killed = evaluate_exp095_h1_to_h5_gates(
        code_mbpp_primary=qwen_neg_phi_pos,
        code_mbpp_cross_drafter=cross_flipped,
        code_humaneval=empty_bench,
        math500=empty_bench,
    )
    assert killed["H5"]["verdict"] == GateVerdict.KILL.value


def test_end_to_end_cli_stage_both_synthetic_smoke() -> None:
    """End-to-end `--stage both --mode synthetic_smoke` writes valid E1 & E2 JSONs + reports with full per-task serialization."""
    tmp = _shm_tmpdir("exp095_smoke_")
    try:
        e1_json = tmp / "exp095_e1.json"
        e1_rep = tmp / "exp095_e1.md"
        e2_json = tmp / "exp095_e2.json"
        e2_rep = tmp / "exp095_e2.md"
        rc = main(
            [
                "--stage", "both",
                "--mode", "synthetic_smoke",
                "--e1-n-items", "12",
                "--code-n-samples", "12",
                "--cross-drafter-samples", "10",
                "--math-n-samples", "6",
                "--math-max-tasks", "8",
                "--max-code-tasks-mbpp", "10",
                "--max-code-tasks-he", "8",
                "--bootstrap-iters", "50",
                "--cache-dir", str(tmp / "cache"),
                "--e1-output", str(e1_json),
                "--e1-report", str(e1_rep),
                "--e2-output", str(e2_json),
                "--e2-report", str(e2_rep),
            ]
        )
        assert rc == 0
        assert e1_json.exists() and e1_rep.exists()
        assert e2_json.exists() and e2_rep.exists()

        d1 = json.loads(e1_json.read_text(encoding="utf-8"))
        assert d1["schema_type"] == "exp095_e1_clause_deconfound"
        assert d1["n_items"] == 12
        assert d1["e1_gate"]["verdict"] in {v.value for v in E1Verdict}
        first_r1 = next(iter(d1["readers"].values()))
        assert len(first_r1["cells"]) == 12
        assert len(first_r1["cells"]["e1_000_clean_pass"]["correct_bits"]) == 12

        d2 = json.loads(e2_json.read_text(encoding="utf-8"))
        assert d2["schema_type"] == "exp095_e2_margin_math_32b"
        assert d2["gates_h1_to_h5"]["K5_qwen_3size_scale"]["has_32b"] is True
        mbpp_r = d2["benchmarks"]["mbppplus_primary"]["readers"]["fake-qwen7b"]
        arm0 = mbpp_r["e2_arms"][e2_code_arm_id(BadgeLevel.PASS_BADGE, PermissionDose.NEUTRAL_CHECK, ParaphraseId.P0)]
        assert len(arm0["d_plus"]["margins"]) > 0
        assert len(arm0["d_plus"]["verdict_prob_masses"]) == len(arm0["d_plus"]["margins"])
        assert "shared_kv_gain_vs_blind_scratch" in mbpp_r["live_delta_self"]
        assert mbpp_r["symmetric_1tok_verdict"] is not None
        assert mbpp_r["scratch_best_of_4_visible"] is not None
        assert "fake-qwen32b" in d2["benchmarks"]["math500"]["readers"]
        assert "steered_delta_cv" in d2["benchmarks"]["math500"]["readers"]["fake-qwen7b"]["natural_stream_eval"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
