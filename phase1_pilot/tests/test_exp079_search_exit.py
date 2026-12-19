"""L0 unit and smoke tests for EXP-079 (Stage 1 matched-budget search & Stage 2 frozen-reader ExIt)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp079_search_exit_notes import (
    BudgetExceededError,
    BudgetLedger,
    BudgetedScoringWrapper,
    CandidateScore,
    DomainChoice,
    ExItConfig,
    FilterMode,
    FilteredNoteItem,
    FrozenLoRABaseReader,
    MultiBranchAgg,
    PlacementMode,
    SearchConfig,
    SearchMethod,
    SearchNotesBackend,
    SearchResult,
    SelectionObjective,
    build_tiny_gpt2,
    evaluate_writer_on_split,
    filter_winning_notes,
    freeze_model_strict,
    generate_token_continuation,
    inject_writer_lora,
    load_domain_datasets,
    lora_disabled,
    parse_args,
    run_best_of_n_search,
    run_cli,
    run_stage2_exit,
    run_tree_search,
    sft_writer_step,
    state_dict_sha256,
)
from scripts.log_experiment import detect_metrics_schema


# ---------------------------------------------------------------------------
# Minimal Contract-Matching Test Fakes (matching `phase1_pilot.search_notes`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FakeBranchTarget:
    branch_id: str
    local_prefix: str
    target: str


@dataclass(frozen=True)
class _FakeNoteExample:
    example_id: str
    domain: str
    background: str
    counterfactual_background: str
    branches: tuple[_FakeBranchTarget, ...]
    metadata: dict[str, str]


@dataclass(frozen=True)
class _FakeContinuationScore:
    total_logprob: float
    mean_logprob: float
    n_tokens: int
    first_token_logprob: float


@dataclass(frozen=True)
class _FakeNoteArmScores:
    local_only: _FakeContinuationScore
    full_context: _FakeContinuationScore
    literal_excerpt: _FakeContinuationScore
    note_matched: _FakeContinuationScore
    note_swapped: _FakeContinuationScore
    full_plus_note: _FakeContinuationScore


def _fake_format_reader_prompt(note: str | None, background: str | None, local_prefix: str) -> str:
    parts: list[str] = []
    if note is not None:
        parts.append(f"[NOTE]\n{note}\n[/NOTE]")
    if background is not None:
        parts.append(f"[BACKGROUND]\n{background}\n[/BACKGROUND]")
    parts.append(f"[LOCAL]\n{local_prefix}")
    return "\n".join(parts)


def _fake_make_literal_excerpt(background: str, max_chars: int) -> str:
    return background[: max(0, max_chars)]


@torch.no_grad()
def _fake_score_continuation_nll(
    model: Any,
    tokenizer: Any,
    prefix: str,
    target: str,
    device: str = "cpu",
) -> _FakeContinuationScore:
    model.eval()
    p_ids = tokenizer.encode(prefix, add_special_tokens=False)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    if not t_ids:
        return _FakeContinuationScore(0.0, 0.0, 0, 0.0)
    if not p_ids:
        p_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
    full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
    logits = model(input_ids=full, use_cache=False).logits[0].float()
    start = len(p_ids) - 1
    tgt_logits = logits[start : start + len(t_ids)]
    log_probs = F.log_softmax(tgt_logits, dim=-1)
    tok_lps = log_probs.gather(-1, torch.tensor(t_ids, dtype=torch.long, device=device).unsqueeze(-1)).squeeze(-1)
    total = float(tok_lps.sum().item())
    n = len(t_ids)
    return _FakeContinuationScore(
        total_logprob=total,
        mean_logprob=total / n,
        n_tokens=n,
        first_token_logprob=float(tok_lps[0].item()),
    )


def _fake_evaluate_note_arms(
    model: Any,
    tokenizer: Any,
    ex: _FakeNoteExample,
    note: str,
    swapped_note: str,
    device: str = "cpu",
) -> dict[str, _FakeNoteArmScores]:
    lit = _fake_make_literal_excerpt(ex.background, len(note.strip()))
    out: dict[str, _FakeNoteArmScores] = {}
    for br in ex.branches:
        out[br.branch_id] = _FakeNoteArmScores(
            local_only=_fake_score_continuation_nll(
                model, tokenizer, _fake_format_reader_prompt(None, None, br.local_prefix), br.target, device=device
            ),
            full_context=_fake_score_continuation_nll(
                model,
                tokenizer,
                _fake_format_reader_prompt(None, ex.background, br.local_prefix),
                br.target,
                device=device,
            ),
            literal_excerpt=_fake_score_continuation_nll(
                model, tokenizer, _fake_format_reader_prompt(lit, None, br.local_prefix), br.target, device=device
            ),
            note_matched=_fake_score_continuation_nll(
                model, tokenizer, _fake_format_reader_prompt(note, None, br.local_prefix), br.target, device=device
            ),
            note_swapped=_fake_score_continuation_nll(
                model,
                tokenizer,
                _fake_format_reader_prompt(swapped_note, None, br.local_prefix),
                br.target,
                device=device,
            ),
            full_plus_note=_fake_score_continuation_nll(
                model,
                tokenizer,
                _fake_format_reader_prompt(note, ex.background, br.local_prefix),
                br.target,
                device=device,
            ),
        )
    return out


def _fake_summarize_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    gains_loc: list[float] = []
    gains_lit: list[float] = []
    gains_full_plus: list[float] = []
    both_loc = 0
    rescues_loc = 0
    damage_loc = 0
    swap_b0: list[float] = []
    swap_b1: list[float] = []
    for rec in records:
        arms = rec["arms"]
        all_ok = True
        for b_idx, (bid, a) in enumerate(arms.items()):
            gl = a.note_matched.total_logprob - a.local_only.total_logprob
            glit = a.note_matched.total_logprob - a.literal_excerpt.total_logprob
            gfp = a.full_plus_note.total_logprob - a.full_context.total_logprob
            gains_loc.append(gl)
            gains_lit.append(glit)
            gains_full_plus.append(gfp)
            if gl > 0.0:
                rescues_loc += 1
            elif gl < 0.0:
                damage_loc += 1
            if gl <= 0.0:
                all_ok = False
            sw = a.note_matched.total_logprob - a.note_swapped.total_logprob
            if b_idx == 0:
                swap_b0.append(sw)
            else:
                swap_b1.append(sw)
        if all_ok:
            both_loc += 1
    n_ex = max(1, len(records))
    n_br = max(1, len(gains_loc))
    sw0 = sum(swap_b0) / max(1, len(swap_b0))
    sw1 = sum(swap_b1) / max(1, len(swap_b1))
    return {
        "n_examples": len(records),
        "n_branches_total": len(gains_loc),
        "mean_log_gain_vs_local": sum(gains_loc) / n_br,
        "mean_log_gain_vs_literal": sum(gains_lit) / n_br,
        "mean_log_gain_full_plus_note_vs_full": sum(gains_full_plus) / n_br,
        "both_branches_improve_vs_local_count": both_loc,
        "both_branches_improve_vs_local_rate": both_loc / n_ex,
        "rescues_vs_local": rescues_loc,
        "damage_vs_local": damage_loc,
        "net_rescues_vs_local": rescues_loc - damage_loc,
        "net_outcome_rate_vs_local": (rescues_loc - damage_loc) / n_br,
        "swap_delta_edited_branch": sw0,
        "swap_delta_unedited_branch": sw1,
        "targeted_swap_specificity": sw0 - sw1,
    }


def _fake_state_dataset(n_train: int = 4, n_eval: int = 4, seed: int = 0) -> tuple[list[_FakeNoteExample], list[_FakeNoteExample]]:
    def _mk(prefix: str, n: int) -> list[_FakeNoteExample]:
        items: list[_FakeNoteExample] = []
        for i in range(n):
            c0, c1 = ("red", "blue") if (i + seed) % 2 == 0 else ("green", "yellow")
            bg = f"Key is in {c0} box. Coin is in {c1} box. Boxes stay closed."
            cf = f"Key is in {c1} box. Coin is in {c1} box. Boxes stay closed."
            items.append(
                _FakeNoteExample(
                    example_id=f"{prefix}_{i}",
                    domain="state_tracking",
                    background=bg,
                    counterfactual_background=cf,
                    branches=(
                        _FakeBranchTarget("branch_0", "To find the key, open the ", c0),
                        _FakeBranchTarget("branch_1", "To find the coin, open the ", c1),
                    ),
                    metadata={"edited_branch": "branch_0", "unedited_branch": "branch_1"},
                )
            )
        return items

    return _mk("st_tr", n_train), _mk("st_ev", n_eval)


def _fake_python_dataset(max_examples: int = 8, seed: int = 0, source_dirs: Any = None) -> tuple[list[_FakeNoteExample], list[_FakeNoteExample]]:
    # Mirror real 75/25 train/eval split in `build_python_bg_dataset` to catch under-allocation bugs.
    n_tr = max(1, int(0.75 * max_examples))
    n_ev = max(1, max_examples - n_tr)
    def _mk(prefix: str, n: int) -> list[_FakeNoteExample]:
        return [
            _FakeNoteExample(
                example_id=f"{prefix}_{i}",
                domain="python_bg",
                background=f"SCALE_{i} = {i + 2}\nOFFSET_{i} = {i + 1}\n",
                counterfactual_background=f"SCALE_{i} = {i + 9}\nOFFSET_{i} = {i + 1}\n",
                branches=(
                    _FakeBranchTarget("branch_0", f"def f{i}(x): return x * ", f"SCALE_{i}"),
                    _FakeBranchTarget("branch_1", f"def g{i}(x): return x + ", f"OFFSET_{i}"),
                ),
                metadata={"edited_branch": "branch_0", "unedited_branch": "branch_1"},
            )
            for i in range(n)
        ]

    return _mk("py_tr", n_tr), _mk("py_ev", n_ev)


def _make_fake_backend(score_fn: Any = None) -> SearchNotesBackend:
    return SearchNotesBackend(
        generate_state_tracking_dataset=_fake_state_dataset,
        build_python_bg_dataset=_fake_python_dataset,
        make_literal_excerpt=_fake_make_literal_excerpt,
        format_reader_prompt=_fake_format_reader_prompt,
        score_continuation_nll=score_fn or _fake_score_continuation_nll,
        evaluate_note_arms=_fake_evaluate_note_arms,
        summarize_eval_records=_fake_summarize_eval_records,
    )


# ---------------------------------------------------------------------------
# L0 High-Signal Tests
# ---------------------------------------------------------------------------


def test_matched_budget_bon_vs_tree_and_zero_hidden_reader_calls() -> None:
    model, tok = build_tiny_gpt2(seed=7, prefer_hf_gpt2=False)
    train_ex, _ = _fake_state_dataset(n_train=1, n_eval=1, seed=0)
    ex = train_ex[0]

    for placement in (PlacementMode.BACKGROUND_DELETED, PlacementMode.PREPEND_FULL):
        for method in (SearchMethod.BEST_OF_N, SearchMethod.TREE_SEARCH):
            spy_calls = 0

            def _spy_score(m: Any, t: Any, p: str, tgt: str, device: str = "cpu") -> _FakeContinuationScore:
                nonlocal spy_calls
                spy_calls += 1
                return _fake_score_continuation_nll(m, t, p, tgt, device=device)

            be = _make_fake_backend(score_fn=_spy_score)
            cfg = SearchConfig(
                method=method,
                selection_objective=SelectionObjective.MULTI_BRANCH,
                multi_branch_agg=MultiBranchAgg.SUM,
                placement_mode=placement,
                budget_tokens=32,
                max_note_tokens=8,
                max_reader_calls=8,
                tree_depth=2,
                tree_branching=2,
                tree_beam_width=2,
            )
            # Precompute baselines with unspied backend so spy counts ONLY search scoring calls.
            baselines = None
            from scripts.exp079_search_exit_notes import compute_example_baselines

            baselines = compute_example_baselines(model, tok, ex, max_note_chars=32, backend=_make_fake_backend())
            if method is SearchMethod.BEST_OF_N:
                res = run_best_of_n_search(model, model, tok, ex, cfg, baselines=baselines, seed=11, backend=be)
            else:
                res = run_tree_search(model, model, tok, ex, cfg, baselines=baselines, seed=11, backend=be)

            assert spy_calls == res.budget.reader_scoring_calls
            assert res.budget.reader_scoring_calls <= 8
            assert res.budget.generated_tokens <= 32
            assert res.budget.generated_tokens > 0
            assert len(res.all_candidates) >= 1

    # Hard cap in BudgetedScoringWrapper must raise BudgetExceededError if exceeded.
    wrapper = BudgetedScoringWrapper(_fake_score_continuation_nll, max_calls=1, budget=BudgetLedger())
    wrapper.score(model, tok, "a", "b")
    with pytest.raises(BudgetExceededError):
        wrapper.score(model, tok, "a", "b")


def test_single_branch_zero_hindsight_leakage_during_search() -> None:
    model, tok = build_tiny_gpt2(seed=3, prefer_hf_gpt2=False)
    train_ex, _ = _fake_state_dataset(n_train=1, n_eval=1, seed=1)
    ex = train_ex[0]
    b1_prefix = ex.branches[1].local_prefix
    b1_target = ex.branches[1].target
    be = _make_fake_backend()

    for method in (SearchMethod.BEST_OF_N, SearchMethod.TREE_SEARCH):
        seen_during_search: list[tuple[str, str]] = []
        cfg = SearchConfig(
            method=method,
            selection_objective=SelectionObjective.SINGLE_BRANCH,
            placement_mode=PlacementMode.BACKGROUND_DELETED,
            budget_tokens=24,
            max_note_tokens=6,
            max_reader_calls=4,
            tree_depth=2,
        )
        fn = run_best_of_n_search if method is SearchMethod.BEST_OF_N else run_tree_search
        res = fn(
            model,
            model,
            tok,
            ex,
            cfg,
            seed=5,
            backend=be,
            audit_hook=lambda p, t: seen_during_search.append((p, t)),
        )
        assert len(seen_during_search) == res.budget.reader_scoring_calls
        for prefix, target in seen_during_search:
            assert b1_prefix not in prefix
            assert target != b1_target
        # Post-hoc unseen sibling evaluation is populated strictly AFTER selection.
        assert res.best_candidate.unseen_branch_mean_gain is not None
        assert "branch_1" in res.best_candidate.unseen_branch_gains
        assert res.budget.eval_reader_scoring_calls == 1


@pytest.mark.parametrize("use_lora,share_base", [(False, False), (True, True)])
def test_stage2_exit_strict_frozen_reader_and_matched_control_steps(
    use_lora: bool, share_base: bool
) -> None:
    base_model, tok = build_tiny_gpt2(seed=13, prefer_hf_gpt2=False)
    reader_model, _ = build_tiny_gpt2(seed=13, prefer_hf_gpt2=False)
    train_ex, eval_ex = _fake_state_dataset(n_train=3, n_eval=2, seed=2)

    # Guarantee at least one positive-margin candidate so optimizer steps actually execute.
    def _positive_margin_scorer(
        m: Any, t: Any, prefix: str, target: str, device: str = "cpu"
    ) -> _FakeContinuationScore:
        cs = _fake_score_continuation_nll(m, t, prefix, target, device=device)
        bonus = 1.5 if "[NOTE]" in prefix else 0.0
        return _FakeContinuationScore(
            total_logprob=cs.total_logprob + bonus,
            mean_logprob=cs.mean_logprob + bonus / max(1, cs.n_tokens),
            n_tokens=cs.n_tokens,
            first_token_logprob=cs.first_token_logprob + bonus,
        )

    be = _make_fake_backend(score_fn=_positive_margin_scorer)
    cfg = ExItConfig(
        search=SearchConfig(
            method=SearchMethod.BEST_OF_N,
            selection_objective=SelectionObjective.MULTI_BRANCH,
            budget_tokens=16,
            max_note_tokens=4,
            max_reader_calls=8,
        ),
        num_rounds=2,
        filter_mode=FilterMode.ADVANTAGE_WEIGHTED,
        lr=1e-3,
        batch_size=2,
        max_steps_per_round=2,
        use_lora=use_lora,
        lora_rank=4,
        lora_alpha=8.0,
        share_frozen_reader_base=share_base,
    )

    reader_sha_init = state_dict_sha256(reader_model)
    out = run_stage2_exit(
        base_model,
        None if share_base else reader_model,
        tok,
        train_ex,
        eval_ex,
        cfg,
        seed=19,
        backend=be,
    )

    assert out["reader_integrity"]["reader_frozen_verified"] is True
    assert out["reader_integrity"]["reader_sha_before"] == out["reader_integrity"]["reader_sha_after"]
    if not share_base:
        assert state_dict_sha256(reader_model) == reader_sha_init
        assert all(p.grad is None for p in reader_model.parameters())
    assert out["step_parity"]["steps_matched"] is True
    assert out["step_parity"]["total_exit_optimizer_steps"] > 0
    assert out["step_parity"]["total_exit_optimizer_steps"] == out["step_parity"]["total_control_optimizer_steps"]
    for rnd in out["rounds"]:
        assert rnd["train_stats"]["exit_optimizer_steps"] == rnd["train_stats"]["control_optimizer_steps"]
        assert "duplicate_note_collapse" in rnd["kill_flags"]
    # Zero-search test-time eval budget bounded by 2 single-sample notes per eval example.
    assert out["final_exit_writer_eval"]["eval_budget"]["eval_generated_tokens"] <= 2 * len(eval_ex) * 4


def test_filter_modes_and_sft_writer_step() -> None:
    model, tok = build_tiny_gpt2(seed=21, prefer_hf_gpt2=False)
    train_ex, _ = _fake_state_dataset(n_train=3, n_eval=1, seed=0)
    by_id = {e.example_id: e for e in train_ex}

    def _mk_res(eid: str, adv: float, toks: tuple[int, ...], hit_eos: bool = False) -> SearchResult:
        c = CandidateScore("note", toks, len(toks), {"branch_0": adv}, {"branch_0": adv}, adv, hit_eos=hit_eos)
        return SearchResult(
            example_id=eid,
            method=SearchMethod.BEST_OF_N,
            selection_objective=SelectionObjective.MULTI_BRANCH,
            placement_mode=PlacementMode.BACKGROUND_DELETED,
            best_candidate=c,
            all_candidates=(c,),
            reference_branch_scores={"branch_0": -1.0},
            literal_excerpt_branch_scores={"branch_0": -1.0},
            best_advantage_vs_ref=adv,
            best_advantage_vs_literal=adv,
            budget=BudgetLedger(),
            unique_note_fraction=1.0,
            score_std=0.1,
        )

    results = [
        _mk_res(train_ex[0].example_id, -0.5, (65, 66), hit_eos=False),
        _mk_res(train_ex[1].example_id, 0.4, (67, 68, 69), hit_eos=False),
        _mk_res(train_ex[2].example_id, 1.2, (70, 71), hit_eos=True),
    ]
    pos = filter_winning_notes(
        results, by_id, tok, filter_mode=FilterMode.POSITIVE_MARGIN, max_note_tokens=3
    )
    assert [x.example_id for x in pos] == [train_ex[1].example_id, train_ex[2].example_id]
    # Full-length non-EOS note does NOT append EOS; concise/hit_eos note DOES append EOS.
    assert pos[0].note_ids == (67, 68, 69)
    assert pos[1].note_ids == (70, 71, tok.eos_token_id)

    top = filter_winning_notes(results, by_id, tok, filter_mode=FilterMode.TOP_FRACTION, top_fraction=0.5)
    assert [x.example_id for x in top] == [train_ex[2].example_id]

    weighted = filter_winning_notes(results, by_id, tok, filter_mode=FilterMode.ADVANTAGE_WEIGHTED)
    assert weighted[1].weight == pytest.approx(3.0 * weighted[0].weight, rel=1e-6)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sha_before = state_dict_sha256(model)
    loss_val, n_tok = sft_writer_step(model, opt, weighted, pad_id=tok.pad_token_id, device="cpu")
    assert loss_val > 0.0 and n_tok > 0
    assert state_dict_sha256(model) != sha_before


def test_cli_smoke_end_to_end_and_log_experiment_schema(tmp_path: Path) -> None:
    out_json = tmp_path / "exp079_smoke.json"
    args = parse_args(
        [
            "--mode",
            "smoke",
            "--domain",
            "both",
            "--model",
            "tiny-gpt2",
            "--seed",
            "0",
            "--budget-tokens",
            "16",
            "--max-note-tokens",
            "4",
            "--rounds",
            "1",
            "--n-train",
            "2",
            "--n-eval",
            "2",
            "--output-json",
            str(out_json),
        ]
    )
    payload = run_cli(args, backend=_make_fake_backend())
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert detect_metrics_schema(loaded) == "diagnostic_summary"
    assert set(loaded["domains"].keys()) == {
        DomainChoice.STATE_TRACKING.value,
        DomainChoice.PYTHON_BG.value,
    }
    for dom in loaded["domains"].values():
        assert dom["n_train"] == 2 and dom["n_eval"] == 2
        assert set(dom["stage1"]["cells"].keys()) == {
            "best_of_n__single_branch",
            "best_of_n__multi_branch",
            "tree_search__single_branch",
            "tree_search__multi_branch",
        }
        assert dom["stage2"]["reader_integrity"]["reader_frozen_verified"] is True
        assert dom["stage2"]["step_parity"]["steps_matched"] is True
    assert payload["exp_id"] == "EXP-079"

    # Verify python_bg 75/25 split does not under-allocate n_eval when n_train == n_eval.
    ds = load_domain_datasets(DomainChoice.PYTHON_BG, n_train=12, n_eval=12, seed=0, backend=_make_fake_backend())
    py_tr, py_ev = ds[DomainChoice.PYTHON_BG.value]
    assert len(py_tr) == 12 and len(py_ev) == 12


def test_hf_gpt2_conv1d_lora_and_frozen_reader_when_transformers_available() -> None:
    pytest.importorskip("transformers")
    model, tok = build_tiny_gpt2(seed=42, prefer_hf_gpt2=True)
    x = torch.tensor([[65, 66, 67, 68]], dtype=torch.long)
    base_logits = model(input_ids=x, use_cache=False).logits.detach().clone()

    replaced = inject_writer_lora(model, rank=4, alpha=8.0)
    assert replaced > 0
    # Step-0 exact identity (B=0).
    assert torch.allclose(model(input_ids=x, use_cache=False).logits, base_logits, atol=1e-6)

    # Mutate adapter and verify FrozenLoRABaseReader matches exact base logits.
    for n, p in model.named_parameters():
        if n.endswith(".lora_b"):
            with torch.no_grad():
                p.fill_(0.25)
    assert not torch.allclose(model(input_ids=x, use_cache=False).logits, base_logits, atol=1e-4)

    frozen_reader = FrozenLoRABaseReader(model)
    assert torch.allclose(frozen_reader(input_ids=x, use_cache=False).logits, base_logits, atol=1e-6)
    with lora_disabled(model):
        assert torch.allclose(model(input_ids=x, use_cache=False).logits, base_logits, atol=1e-6)


def test_post_sft_eval_mode_zero_grad_and_kv_cache_regression() -> None:
    """Regression for EXP-080 post-SFT eval slowdown: eval() mode, zero grad, and KV cache."""
    model, tok = build_tiny_gpt2(seed=31, prefer_hf_gpt2=False)
    model.config.use_cache = True
    inject_writer_lora(model, rank=4, alpha=8.0)
    reader = FrozenLoRABaseReader(model)
    freeze_model_strict(reader)
    assert not model.training
    assert not reader.training

    _, eval_ex = _fake_state_dataset(n_train=1, n_eval=2, seed=4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    item = FilteredNoteItem(
        example_id="st_0",
        prompt_ids=(65, 66, 67, 68, 69),
        note_ids=(70, 71, 72),
        advantage=1.0,
        weight=1.0,
        hit_eos=False,
    )

    # 1. Both non-empty and empty SFT steps must restore eval(), use_cache, and clear grads.
    loss_val, n_tok = sft_writer_step(model, opt, [item], pad_id=tok.pad_token_id, device="cpu")
    assert loss_val > 0.0 and n_tok > 0
    assert not model.training
    assert model.config.use_cache is True
    assert all(p.grad is None for p in model.parameters())

    loss_empty, n_empty = sft_writer_step(model, opt, [], pad_id=tok.pad_token_id, device="cpu")
    assert loss_empty == 0.0 and n_empty == 0
    assert not model.training
    assert model.config.use_cache is True

    # 2. Inside evaluate_writer_on_split, writer/reader stay in eval() with torch.no_grad()
    #    and zero per-example train()/eval() mode toggling; outputs match explicit eval() exactly.
    observed_states: list[tuple[bool, bool, bool]] = []

    def _spy_eval_arms(m: Any, t: Any, ex: Any, note: str, swapped: str, device: str = "cpu") -> Any:
        observed_states.append((model.training, reader.training, torch.is_grad_enabled()))
        return _fake_evaluate_note_arms(m, t, ex, note, swapped, device=device)

    be = SearchNotesBackend(
        generate_state_tracking_dataset=_fake_state_dataset,
        build_python_bg_dataset=_fake_python_dataset,
        make_literal_excerpt=_fake_make_literal_excerpt,
        format_reader_prompt=_fake_format_reader_prompt,
        score_continuation_nll=_fake_score_continuation_nll,
        evaluate_note_arms=_spy_eval_arms,
        summarize_eval_records=_fake_summarize_eval_records,
    )

    mode_transitions = 0
    orig_train = model.train

    def _counting_train(mode: bool = True) -> Any:
        nonlocal mode_transitions
        if model.training != mode:
            mode_transitions += 1
        return orig_train(mode)

    model.train = _counting_train  # type: ignore[method-assign]
    out_post_sft = evaluate_writer_on_split(
        model, reader, tok, eval_ex, max_note_tokens=4, greedy_eval=True, seed=9, backend=be
    )
    assert mode_transitions == 0
    assert len(observed_states) == len(eval_ex)
    assert all(st == (False, False, False) for st in observed_states)
    assert all(p.grad is None for p in model.parameters())

    # Even if a caller passes a model left in train() mode, eval enters eval() once (not per-example)
    # and returns identical outputs.
    observed_states.clear()
    orig_train(True)
    mode_transitions = 0
    out_from_train = evaluate_writer_on_split(
        model, reader, tok, eval_ex, max_note_tokens=4, greedy_eval=True, seed=9, backend=be
    )
    # Only 2 transitions total: True->False at eval entry and False->True on exit (zero inside loop).
    assert mode_transitions == 2
    assert all(st == (False, False, False) for st in observed_states)
    assert out_from_train["summary"] == out_post_sft["summary"]
    assert out_from_train["bits"] == out_post_sft["bits"]
    assert out_from_train["note_diversity"] == out_post_sft["note_diversity"]
    assert all(p.grad is None for p in model.parameters())

    # 3. On HF Qwen2 (transformers 4.x `past_key_values` and 5.x `cache`), verify KV cache
    #    is active after step 0 (decode input width == 1) and matches uncached decoding.
    transformers = pytest.importorskip("transformers")
    q_cfg = transformers.Qwen2Config(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(77)
    q_model = transformers.Qwen2ForCausalLM(q_cfg).eval()
    ctx = [10, 20, 30, 40, 50, 60]
    seen_seq_lens: list[int] = []
    orig_fwd = q_model.forward

    def _spy_fwd(*args: Any, **kwargs: Any) -> Any:
        inp = kwargs.get("input_ids", args[0] if args else None)
        if inp is not None:
            seen_seq_lens.append(int(inp.shape[1]))
        return orig_fwd(*args, **kwargs)

    # Monkey-patch forward preserving signature so KV-cache introspection works identically.
    import functools

    q_model.forward = functools.wraps(orig_fwd)(_spy_fwd)  # type: ignore[method-assign]
    emitted_kv, steps_kv, hit_eos_kv = generate_token_continuation(
        q_model, tok, ctx, 5, greedy=True, device="cpu"
    )
    assert steps_kv >= 2
    assert seen_seq_lens[0] == len(ctx)
    assert all(w == 1 for w in seen_seq_lens[1:])

    # Verify exact token parity against uncached decoding.
    with torch.no_grad():
        cur = torch.tensor([ctx], dtype=torch.long)
        ref_emitted: list[int] = []
        ref_hit_eos = False
        for _ in range(5):
            logits = orig_fwd(input_ids=cur, attention_mask=torch.ones_like(cur), use_cache=False).logits[0, -1, :]
            nxt = int(torch.argmax(logits.float()).item())
            if nxt == tok.eos_token_id:
                ref_hit_eos = True
                break
            ref_emitted.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    assert emitted_kv == ref_emitted
    assert hit_eos_kv == ref_hit_eos
