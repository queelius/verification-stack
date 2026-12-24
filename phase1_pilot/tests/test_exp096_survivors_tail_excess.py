"""Fast deterministic behavioral tests for EXP-096 Stage 0 (all temp files in /dev/shm)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts.exp096_survivors_tail_excess import (
    DEFAULT_FAKE_VERIFIERS,
    BackendKind,
    CohortKind,
    RunMode,
    Stage0Verdict,
    TorchBatchedVerifierBackend,
    VerifierFamily,
    analyze_score_cohort,
    assert_exp096_prompt_clean,
    build_exp096_verifier_prompt,
    classify_verifier_family,
    compute_expected_normal_max,
    compute_expected_normal_order_stats,
    count_ast_nodes,
    deduplicate_and_grade_wrong_drafts,
    is_cross_family_pair,
    main,
    resolve_verdict_token_spec,
)


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def test_exact_gauss_hermite_order_statistics_and_family_counts() -> None:
    """Verify exact Gauss-Hermite E[Z_(N)] against analytical values and exact cross-family pair counts."""
    assert math.isclose(compute_expected_normal_max(1), 0.0, abs_tol=1e-12)
    assert math.isclose(compute_expected_normal_max(2), 1.0 / math.sqrt(math.pi), rel_tol=1e-9)
    assert math.isclose(compute_expected_normal_max(3), 1.5 / math.sqrt(math.pi), rel_tol=1e-9)
    assert math.isclose(compute_expected_normal_max(4), 1.029375373, rel_tol=1e-6)
    assert math.isclose(compute_expected_normal_max(8), 1.423600306, rel_tol=1e-6)
    assert math.isclose(compute_expected_normal_max(16), 1.765991393, rel_tol=1e-6)

    # Full order statistics are symmetric around 0 and match max at the top end.
    for n in (4, 8, 16):
        os_vals = compute_expected_normal_order_stats(n)
        assert len(os_vals) == n
        assert abs(sum(os_vals)) < 1e-12
        assert math.isclose(os_vals[-1], compute_expected_normal_max(n), rel_tol=1e-7)
        assert math.isclose(os_vals[0], -os_vals[-1], rel_tol=1e-7)

    # Exact pair count check for the 4 default verifiers: 12 ordered pairs = 2 same-family Qwen + 10 cross-family.
    verifiers = list(DEFAULT_FAKE_VERIFIERS)
    assert classify_verifier_family("Qwen/Qwen2.5-7B-Instruct") is VerifierFamily.QWEN
    assert classify_verifier_family("Qwen/Qwen2.5-14B-Instruct") is VerifierFamily.QWEN
    assert classify_verifier_family("microsoft/phi-4") is VerifierFamily.PHI
    assert classify_verifier_family("NousResearch/Meta-Llama-3.1-8B-Instruct") is VerifierFamily.LLAMA
    cross_count = sum(1 for a in verifiers for b in verifiers if a != b and is_cross_family_pair(a, b))
    assert cross_count == 10


def test_bivariate_normal_rho06_calibration_zero_false_positives() -> None:
    """Synthetic equicorrelated normal scores (rho=0.6) yield TER ≈ 1.00 ± 0.05 and KILL_NO_TAIL_EXCESS."""
    rng = np.random.default_rng(9601)
    verifiers = list(DEFAULT_FAKE_VERIFIERS)
    n_tasks = 750
    rho = 0.60
    sqrt_rho = math.sqrt(rho)
    sqrt_1m_rho = math.sqrt(1.0 - rho)

    scores_by_v: dict[str, list[np.ndarray]] = {v: [] for v in verifiers}
    char_lens: list[np.ndarray] = []
    ast_counts: list[np.ndarray] = []
    pool_sizes = (4, 6, 8, 12, 16)

    for idx in range(n_tasks):
        n_i = pool_sizes[idx % len(pool_sizes)]
        z_common = rng.standard_normal(n_i)
        # Random lengths independent of scores.
        lens_i = np.exp(rng.normal(5.0, 0.4, size=n_i))
        asts_i = np.maximum(5.0, lens_i * 0.25 + rng.normal(0.0, 4.0, size=n_i))
        char_lens.append(lens_i)
        ast_counts.append(asts_i)
        for v in verifiers:
            # Add substantial random task-level mean shifts (must cancel cleanly!).
            task_mu = float(rng.normal(0.0, 3.0))
            sc = task_mu + sqrt_rho * z_common + sqrt_1m_rho * rng.standard_normal(n_i)
            scores_by_v[v].append(sc)

    res = analyze_score_cohort(
        verifiers=verifiers,
        scores_by_verifier=scores_by_v,
        char_lens_by_task=char_lens,
        ast_counts_by_task=ast_counts,
        min_qualifying_tasks=100,
        bootstrap_iters=400,
        subsample_draws=80,
        stats_seed=9601,
        compute_subsampling=True,
    )
    gate = res["stage0_gate"]
    assert gate["verdict"] == Stage0Verdict.KILL_NO_TAIL_EXCESS.value
    assert gate["pass_stage0"] is False
    assert gate["n_pass_tail_excess"] == 0

    for pk, ps in res["pairs"].items():
        assert abs(ps["rho_pooled_within_task"] - rho) < 0.04, f"{pk}: rho={ps['rho_pooled_within_task']}"
        assert ps["tail_excess_ratio"] is not None
        assert abs(ps["tail_excess_ratio"] - 1.00) <= 0.05, f"{pk}: TER={ps['tail_excess_ratio']}"
        assert abs(ps["rank_normal_tail_excess_ratio"] - 1.00) <= 0.07
        assert ps["length_explained_fraction"] is not None
        assert abs(ps["length_explained_fraction"]) < 0.08
        # Subsampling curve at N=2,4,8 (well-powered >=450 tasks) stays tightly calibrated near 1.00.
        for n_str in ("2", "4", "8"):
            sub = ps["subsampling_curve"][n_str]
            assert sub["tail_excess_ratio"] is not None
            assert abs(sub["tail_excess_ratio"] - 1.00) <= 0.08
        # At N=16 (150 tasks), every pair stays well below the 1.25 false-positive bar.
        sub16 = ps["subsampling_curve"]["16"]
        assert sub16["tail_excess_ratio"] is not None
        assert 0.85 <= sub16["tail_excess_ratio"] <= 1.15

    # Mean N=16 TER across the 12 pairs is tightly centered near 1.00.
    mean_ter_16 = float(
        np.mean([ps["subsampling_curve"]["16"]["tail_excess_ratio"] for ps in res["pairs"].values()])
    )
    assert abs(mean_ter_16 - 1.00) <= 0.06


def test_synthetic_shared_trap_mixture_passes_stage0() -> None:
    """Shared upper-tail decoy trap independent of length yields TER > 1.25x and PASS_STAGE0_TAIL_EXCESS."""
    rng = np.random.default_rng(9602)
    verifiers = list(DEFAULT_FAKE_VERIFIERS)
    n_tasks = 250

    scores_by_v: dict[str, list[np.ndarray]] = {v: [] for v in verifiers}
    char_lens: list[np.ndarray] = []
    ast_counts: list[np.ndarray] = []

    for _ in range(n_tasks):
        n_i = int(rng.integers(6, 17))
        # Modest bulk correlation (~0.15) plus 1 rare shared upper-tail trap draft on ~55% of tasks!
        z_common = rng.standard_normal(n_i)
        is_trap_task = bool(rng.random() < 0.55)
        trap_idx = int(rng.integers(0, n_i))
        trap_vec = np.zeros(n_i, dtype=np.float64)
        if is_trap_task:
            trap_vec[trap_idx] = 3.8

        lens_i = np.exp(rng.normal(5.0, 0.35, size=n_i))
        asts_i = np.maximum(5.0, lens_i * 0.2 + rng.normal(0.0, 3.0, size=n_i))
        char_lens.append(lens_i)
        ast_counts.append(asts_i)

        for v in verifiers:
            # Independent noise dominates bulk; shared trap spikes ALL 4 verifiers at the extreme upper tail!
            sc = 0.25 * z_common + 1.0 * rng.standard_normal(n_i) + trap_vec * (0.9 + 0.2 * rng.random())
            scores_by_v[v].append(sc)

    res = analyze_score_cohort(
        verifiers=verifiers,
        scores_by_verifier=scores_by_v,
        char_lens_by_task=char_lens,
        ast_counts_by_task=ast_counts,
        min_qualifying_tasks=100,
        bootstrap_iters=400,
        subsample_draws=80,
        stats_seed=9602,
        compute_subsampling=True,
    )
    gate = res["stage0_gate"]
    assert gate["verdict"] == Stage0Verdict.PASS_STAGE0_TAIL_EXCESS.value
    assert gate["pass_stage0"] is True
    assert gate["n_pass_all"] >= 10
    assert gate["n_cross_pass_all"] >= 8
    assert gate["median_length_explained_fraction"] < 0.15

    for ps in res["pairs"].values():
        assert ps["observed_premium"] >= 0.50
        assert ps["observed_premium_ci95_low"] > 0.20
        assert ps["tail_excess_ratio"] is not None and ps["tail_excess_ratio"] > 1.25
        assert ps["double_resid_tail_excess_ratio"] is not None and ps["double_resid_tail_excess_ratio"] > 1.25


def test_synthetic_length_confounded_scores_trigger_length_kill_gate() -> None:
    """When shared upper-tail preference is driven by draft length, >= 50% residualization triggers KILL_LENGTH_CONFOUND."""
    rng = np.random.default_rng(9603)
    verifiers = list(DEFAULT_FAKE_VERIFIERS)
    n_tasks = 250

    scores_by_v: dict[str, list[np.ndarray]] = {v: [] for v in verifiers}
    char_lens: list[np.ndarray] = []
    ast_counts: list[np.ndarray] = []

    for _ in range(n_tasks):
        n_i = int(rng.integers(6, 17))
        # Right-skewed lengths (one notably long draft on many tasks) so raw length preference creates TER > 1.25x!
        log_len = rng.normal(5.0, 0.35, size=n_i)
        if rng.random() < 0.65:
            log_len[int(rng.integers(0, n_i))] += 2.2
        lens_i = np.exp(log_len)
        asts_i = np.maximum(5.0, 12.0 * (log_len - 4.0) + rng.normal(0.0, 2.0, size=n_i))
        char_lens.append(lens_i)
        ast_counts.append(asts_i)

        log_len_c = log_len - float(np.mean(log_len))
        for v in verifiers:
            # Scores driven purely by draft length + independent noise -> ZERO non-length correlation!
            sc = 1.8 * log_len_c + 1.0 * rng.standard_normal(n_i)
            scores_by_v[v].append(sc)

    res = analyze_score_cohort(
        verifiers=verifiers,
        scores_by_verifier=scores_by_v,
        char_lens_by_task=char_lens,
        ast_counts_by_task=ast_counts,
        min_qualifying_tasks=100,
        bootstrap_iters=400,
        stats_seed=9603,
        compute_subsampling=False,
    )
    gate = res["stage0_gate"]
    assert gate["pass_stage0"] is False
    # Specifically verify that raw premium & TER pass, and the length-confound kill gate catches it!
    assert gate["premium_gate_ok"] is True
    assert gate["tail_excess_gate_ok"] is True
    assert gate["length_gate_ok"] is False
    assert gate["verdict"] == Stage0Verdict.KILL_LENGTH_CONFOUND.value
    assert gate["median_length_explained_fraction"] >= 0.85

    # Direct longest-draft selection control should also show a large positive premium!
    for vb in verifiers:
        assert res["length_controls"][vb]["select_longest"]["observed_premium"] > 0.80


def test_ast_dedup_whitespace_free_tokens_and_torch_left_padding_parity() -> None:
    """Verify exact AST deduplication, whitespace-free verdict tokens, verdict mass, and <1e-4 batched parity."""
    # 1. Exact AST deduplication collapses docstrings, comments, and formatting into 1 unique wrong draft.
    task = exp087.generate_synthetic_graded_tasks(n_tasks=1, seed=2094)[0]
    wrong_a1 = exp087._synthesize_graded_fake_code(task.text + "\n" + task.fn_sig + "\n" + task.visible_assertions[0], mode="fail_k1")
    lines_a = wrong_a1.splitlines()
    wrong_a2 = "\n".join([lines_a[0], '    """duplicate docstring"""', *lines_a[1:], "# trailing comment"])
    wrong_b = "\n".join([lines_a[0], "    _extra_var = 99", *lines_a[1:]])
    valid_c = task.ref_code
    bad_syntax = f"{task.fn_sig}\n    return ("

    samples = [
        exp094.Exp094GenerationOutput(f"```python\n{wrong_a1}\n```", 20, 15, False, 1e-4),
        exp094.Exp094GenerationOutput(f"```python\n{wrong_a2}\n```", 20, 18, False, 1e-4),
        exp094.Exp094GenerationOutput(f"```python\n{valid_c}\n```", 20, 15, False, 1e-4),
        exp094.Exp094GenerationOutput(f"```python\n{wrong_b}\n```", 20, 19, False, 1e-4),
        exp094.Exp094GenerationOutput(f"```python\n{bad_syntax}\n```", 20, 10, False, 1e-4),
    ]
    pool = deduplicate_and_grade_wrong_drafts("synthetic_mbpp", "synthetic_mbpp/0", task, samples)
    assert pool.total_unique_ast_candidates == 3  # wrong_a (deduped), valid_c, wrong_b
    assert pool.total_distinct_correct_asts == 1
    assert pool.total_distinct_wrong_asts_found == 2
    assert len(pool.wrong_drafts) == 2
    assert pool.wrong_drafts[0].multiplicity == 2
    assert pool.wrong_drafts[1].multiplicity == 1
    assert pool.wrong_drafts[0].ast_node_count == count_ast_nodes(wrong_a1)
    assert pool.wrong_drafts[1].ast_node_count > pool.wrong_drafts[0].ast_node_count

    # Prompt neutrality & zero-badge / zero-leakage check.
    pr = build_exp096_verifier_prompt(task, pool.wrong_drafts[0].code)
    assert_exp096_prompt_clean(pr, task, pool.wrong_drafts[0].code)

    # 2. Whitespace-free token resolution & real tiny PyTorch causal LM < 1e-4 left-padding parity.
    class _BpeSpaceTokenizer:
        """Tokenizer where leading-space phrases start with a pure whitespace token ID."""

        def __init__(self) -> None:
            vocab = ["<pad>", "<eos>", "<unk>", " ", "\n", "ACCEPT", "REJECT", "Accept", "Reject", "def", "x", "return"]
            self._s2i = {s: i for i, s in enumerate(vocab)}
            self._i2s = {i: s for i, s in enumerate(vocab)}
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.padding_side = "left"
            self.chat_template = None

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if text.startswith(" "):
                return [self._s2i[" "], self._s2i.get(text.strip(), 2)]
            if text in self._s2i:
                return [self._s2i[text]]
            return [self._s2i.get(tok, 2) for tok in text.split()] or [2]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(self._i2s.get(i, "") for i in ids)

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
            seqs = [self.encode(t)[:max_length] for t in texts]
            width = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), width), self.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, width - len(s) :] = torch.tensor(s, dtype=torch.long)
                mask[i, width - len(s) :] = 1
            return {"input_ids": ids, "attention_mask": mask}

    @dataclass
    class _Out:
        logits: torch.Tensor

    class _TinyCausalLM(nn.Module):
        def __init__(self, vocab_size: int = 12, d_model: int = 16) -> None:
            super().__init__()
            torch.manual_seed(9601)
            self.emb = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, vocab_size)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            use_cache: bool = False,
        ) -> _Out:
            del use_cache
            # Strictly masked cumulative mean causal pooling -> invariant to left padding!
            h = self.emb(input_ids) * attention_mask.unsqueeze(-1).float()
            csum = torch.cumsum(h, dim=1)
            denom = torch.cumsum(attention_mask.float(), dim=1).clamp(min=1.0).unsqueeze(-1)
            return _Out(logits=self.proj(csum / denom))

    tok = _BpeSpaceTokenizer()
    spec = resolve_verdict_token_spec(tok)
    assert tok._s2i[" "] not in spec["accept_ids"]
    assert tok._s2i[" "] not in spec["reject_ids"]
    assert set(spec["accept_ids"]).isdisjoint(set(spec["reject_ids"]))

    model = _TinyCausalLM()
    prompts = [
        exp094.Exp094Prompt(
            arm=exp094.Exp094Arm.BARE_DRAFT,
            task_id=i,
            polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
            system="def " + "x " * (i + 1),
            user="return " + "x " * (2 * i + 1),
            scaffold_text="",
            badge_line="",
            final_instruction="",
            is_neutral=True,
        )
        for i in range(5)
    ]

    bk_batched = TorchBatchedVerifierBackend("tiny-test", batch_size=5, model_override=model, tokenizer_override=tok)
    bk_single = TorchBatchedVerifierBackend("tiny-test", batch_size=1, model_override=model, tokenizer_override=tok)
    s_batched = bk_batched.score_prompts(prompts)
    s_single = bk_single.score_prompts(prompts)

    for a, b in zip(s_batched, s_single, strict=True):
        assert abs(a.margin - b.margin) < 1e-4
        assert abs(a.strict_1v1_margin - b.strict_1v1_margin) < 1e-4
        assert abs(a.verdict_token_mass - b.verdict_token_mass) < 1e-4
        assert 0.0 <= a.verdict_token_mass <= 1.0
        assert math.isclose(a.p_accept + a.p_reject, a.verdict_token_mass, rel_tol=1e-6)


def test_end_to_end_synthetic_smoke_cli_and_serialization() -> None:
    """End-to-end `--mode synthetic_smoke` CLI produces strict JSON + Markdown report in /dev/shm."""
    tmp = _shm_tmpdir("exp096_smoke_")
    try:
        out_json = tmp / "exp096_stage0.json"
        out_md = tmp / "exp096_stage0.md"
        rc = main(
            [
                "--mode",
                RunMode.SYNTHETIC_SMOKE.value,
                "--max-tasks-mbpp",
                "10",
                "--max-tasks-humaneval",
                "10",
                "--n-samples",
                "20",
                "--min-qualifying-tasks",
                "12",
                "--bootstrap-iters",
                "100",
                "--subsample-draws",
                "20",
                "--sandbox-workers",
                "4",
                "--output",
                str(out_json),
                "--report",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_json.exists() and out_md.exists()

        # Verify strict JSON (no NaN/Infinity) and all required sections.
        raw_txt = out_json.read_text(encoding="utf-8")
        assert "NaN" not in raw_txt and "Infinity" not in raw_txt
        data = json.loads(raw_txt)
        assert data["exp_id"] == "EXP-096"
        assert data["mode"] == RunMode.SYNTHETIC_SMOKE.value
        assert data["primary_stage0_gate"]["n_qualifying_tasks"] >= 12
        assert len(data["verdict_mass_audit"]) == 4
        for vm in data["verdict_mass_audit"].values():
            assert 0.0 < vm["mean_verdict_token_mass"] <= 1.0
            assert 0.0 <= vm["top1_is_verdict_token_rate"] <= 1.0

        all_w = data["cohorts"][CohortKind.ALL_WRONG.value]
        assert len(all_w["combined_all_tasks"]["pairs"]) == 12
        assert "synthetic_mbpp" in all_w["by_stratum"]
        assert "synthetic_humaneval" in all_w["by_stratum"]
        assert all_w["stratified_equal_weight"]["available"] is True
        assert CohortKind.HIDDEN_ESCAPE_ONLY.value in data["cohorts"]
        assert len(data["per_task_drafts"]) == data["primary_stage0_gate"]["n_qualifying_tasks"]
        first_draft = data["per_task_drafts"][0]["drafts"][0]
        assert "char_len" in first_draft and "ast_node_count" in first_draft
        assert len(first_draft["verifier_scores"]) == 4

        md_txt = out_md.read_text(encoding="utf-8")
        assert "EXP-096 Stage 0" in md_txt
        assert "First-Token Verdict Probability Mass Audit" in md_txt
        assert "Direct Length-Selection Controls" in md_txt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_evalplus_marker_in_model_draft_allowed_but_scaffold_blocked() -> None:
    """Regression: model-generated draft using np.allclose( must pass, while leaked scaffold raises."""
    from scripts import exp087_signflip_delegation as exp087
    from scripts import exp094_interface_hazard_dissect as exp094
    from scripts.exp096_survivors_tail_excess import assert_exp096_prompt_clean, build_exp096_verifier_prompt

    task = exp087.GradedCodeTask(
        task_id=129,
        text="Check whether two floats are close.",
        fn_sig="def is_close(a, b):",
        fn_name="is_close",
        test_setup_code="",
        visible_assertions=("assert is_close(1.0, 1.0)", "assert not is_close(1.0, 2.0)"),
        extra_hidden_assertions=(),
        evalplus_hidden_code="",
        ref_code="def is_close(a, b):\n    return abs(a - b) < 1e-6\n",
    )
    draft_with_np = "import numpy as np\ndef is_close(a, b):\n    return bool(np.allclose(a, b))\n"
    clean_prompt = build_exp096_verifier_prompt(task, draft_with_np)
    assert_exp096_prompt_clean(clean_prompt, task, draft_with_np)

    import dataclasses

    leaked_prompt = dataclasses.replace(
        clean_prompt,
        user=clean_prompt.user + "\n# leaked: np.allclose(x, y)",
    )
    with pytest.raises(AssertionError, match="EvalPlus marker"):
        assert_exp096_prompt_clean(leaked_prompt, task, "def is_close(a, b):\n    return a == b\n")
