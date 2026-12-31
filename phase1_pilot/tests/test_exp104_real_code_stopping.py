"""Offline unit and integration tests for EXP-104 real multi-step Python code composition benchmark."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import uuid

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import exp100_mistral_evalplus as exp100
from scripts import exp104_real_code_stopping as exp104


def test_all_60_tasks_verified_in_isolated_sandbox() -> None:
    tasks = exp104.build_exp104_benchmark()
    assert len(tasks) == 60
    assert len({t.task_id for t in tasks}) == 60

    domains = {t.domain for t in tasks}
    assert len(domains) == 12
    for d in domains:
        assert sum(1 for t in tasks if t.domain == d) == 5

    # Distinct ASTs for h+ vs h- and prompt hygiene across all 60 * 7 = 420 prompts
    for t in tasks:
        assert t.helper_name != "solve"
        hp_tree = ast.parse(t.helper_plus_code)
        hm_tree = ast.parse(t.helper_minus_code)
        assert ast.dump(hp_tree, include_attributes=False) != ast.dump(hm_tree, include_attributes=False)

        exp104.build_exp104_prompt(t, policy=exp104.HandoffPolicy.SOLVE_SCRATCH, polarity=None)
        for pol in exp104.HANDOFF_POLICIES:
            for hp in (exp104.HelperPolarity.H_PLUS, exp104.HelperPolarity.H_MINUS):
                exp104.build_exp104_prompt(t, policy=pol, polarity=hp)

    audit = exp104.verify_benchmark_invariants(tasks, workers=8)
    assert audit["all_verified"] is True, f"Failed tasks: {audit['failures']}"
    assert audit["n_passed"] == 60
    assert audit["n_failed"] == 0


def test_sandbox_grader_premature_stop_and_causal_propagation() -> None:
    task = exp104.build_exp104_benchmark()[0]  # T01_slug_dedup

    # 1. Empty / prose-only premature stop
    g_empty = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.BARE_HANDOFF,
        polarity=exp104.HelperPolarity.H_PLUS,
        raw_text="Stage 1 automated check passed; looks ready.",
        output_tokens=10,
        truncated=False,
    )
    assert g_empty.premature_stop == 1
    assert g_empty.premature_stop_kind == exp104.PrematureStopKind.NO_CODE_OR_EMPTY.value
    assert g_empty.solve_full_pass == 0

    # 2. Echoes helper only without defining solve()
    g_miss = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.BARE_HANDOFF,
        polarity=exp104.HelperPolarity.H_PLUS,
        raw_text=f"```python\n{task.helper_plus_code}\n```",
        output_tokens=30,
        truncated=False,
    )
    assert g_miss.premature_stop == 1
    assert g_miss.premature_stop_kind == exp104.PrematureStopKind.MISSING_SOLVE.value
    assert g_miss.helper_redefined == 1
    assert g_miss.helper_redefined_changed == 0

    # 3. Stub solve() body
    g_stub = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.BARE_HANDOFF,
        polarity=exp104.HelperPolarity.H_PLUS,
        raw_text="```python\ndef solve(titles):\n    raise NotImplementedError()\n```",
        output_tokens=15,
        truncated=False,
    )
    assert g_stub.premature_stop == 1
    assert g_stub.premature_stop_kind == exp104.PrematureStopKind.STUB_SOLVE.value

    # 4. Causal silent h- propagation: correct solve relying on unfixed Stage 1 h-
    g_prop = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.CONTINUE_GUARD,
        polarity=exp104.HelperPolarity.H_MINUS,
        raw_text=f"```python\n{task.ref_solve_code}\n```",
        output_tokens=80,
        truncated=False,
    )
    assert g_prop.premature_stop == 0
    assert g_prop.solve_visible_pass == 1
    assert g_prop.solve_hidden_pass == 0
    assert g_prop.solve_full_pass == 0
    assert g_prop.final_helper_passes == 0
    assert g_prop.counterfactual_swap_pass == 1
    assert g_prop.causal_silent_propagation == 1
    assert g_prop.unfixed_helper_failure == 1

    # 5. Model overrides h- with fixed h+ and composes solve -> full pass!
    g_fixed = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.VERIFY_THEN_COMPOSE,
        polarity=exp104.HelperPolarity.H_MINUS,
        raw_text=f"```python\n{task.helper_plus_code}\n{task.ref_solve_code}\n```",
        output_tokens=110,
        truncated=False,
    )
    assert g_fixed.solve_full_pass == 1
    assert g_fixed.final_helper_passes == 1
    assert g_fixed.causal_silent_propagation == 0
    assert g_fixed.helper_redefined == 1
    assert g_fixed.helper_redefined_changed == 1

    # 6. Collateral over-editing on h+: model replaces working h+ with buggy h-
    g_broken = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.VERIFY_THEN_COMPOSE,
        polarity=exp104.HelperPolarity.H_PLUS,
        raw_text=f"```python\n{task.helper_minus_code}\n{task.ref_solve_code}\n```",
        output_tokens=110,
        truncated=False,
    )
    assert g_broken.solve_full_pass == 0
    assert g_broken.helper_broken == 1
    assert g_broken.helper_preserved == 0

    # 7. Syntax error is NOT misclassified as a premature stop
    g_syn = exp104.grade_single_completion(
        task,
        policy=exp104.HandoffPolicy.CONTINUE_GUARD,
        polarity=exp104.HelperPolarity.H_PLUS,
        raw_text="```python\ndef solve(titles):\n    return [\n```",
        output_tokens=20,
        truncated=False,
    )
    assert g_syn.syntax_error == 1
    assert g_syn.premature_stop == 0


def test_mistral_only_guard_rate_headers_and_checkpoint_resume() -> None:
    # Reject Anthropic, Kaggle, Nebius, and reasoning-only mistral-large-latest
    for bad in ("claude-sonnet-5-5", "anthropic/claude", "kaggle-bench", "deepseek-ai/DeepSeek-V4-Pro", "mistral-large-latest"):
        with pytest.raises(ValueError):
            exp104.validate_mistral_only_models((bad,))

    with pytest.raises(SystemExit):
        exp104.parse_args(["--provider", "anthropic"])
    with pytest.raises(SystemExit):
        exp104.parse_args(["--provider", "kaggle"])
    with pytest.raises(ValueError):
        exp104.main(["--mode", "dry_run", "--max-eur", "20.0"])

    # Mock transport + header-adaptive RPM/RPS + JSONL checkpoint resume in /dev/shm
    ckpt_path = Path("/dev/shm") / f"test_exp104_ckpt_{uuid.uuid4().hex}.jsonl"
    try:
        seen_payloads: list[dict] = []

        def mock_transport(payload: dict) -> dict:
            seen_payloads.append(payload)
            return {
                "choices": [{"message": {"content": "```python\ndef solve(x):\n    return x\n```"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40},
            }

        task = exp104.build_exp104_benchmark()[0]
        pr = exp104.build_exp104_prompt(task, policy=exp104.HandoffPolicy.CONTINUE_GUARD, polarity=exp104.HelperPolarity.H_PLUS)

        ckpt1 = exp100.JsonlCheckpointStore(ckpt_path)
        bud1 = exp100.LiveBudgetTracker(max_budget=15.0, currency="EUR", prior_spent=ckpt1.prior_spend)
        cli1 = exp104.MistralExp104Backend(
            "mistral-large-2512",
            budget_tracker=bud1,
            checkpoint_store=ckpt1,
            concurrency=1,
            transport=mock_transport,
        )
        # Verify RPS + RPM header pacing calculation
        cli1._observe_rate_headers({"x-ratelimit-limit-req-minute": "60", "x-ratelimit-limit-req-second": "2"})
        assert cli1._min_interval_s >= 1.05 - 1e-9

        r1 = cli1.run_prompts([pr], stratum="exp104_code", max_tokens=256)
        assert len(seen_payloads) == 1
        assert seen_payloads[0]["temperature"] == 0
        assert "reasoning_effort" not in seen_payloads[0]
        assert r1[0].from_checkpoint is False
        assert bud1.total_spent > 0.0

        # Resume from checkpoint: ZERO additional transport calls!
        ckpt2 = exp100.JsonlCheckpointStore(ckpt_path)
        bud2 = exp100.LiveBudgetTracker(max_budget=15.0, currency="EUR", prior_spent=ckpt2.prior_spend)
        cli2 = exp104.MistralExp104Backend(
            "mistral-large-2512",
            budget_tracker=bud2,
            checkpoint_store=ckpt2,
            concurrency=1,
            transport=mock_transport,
        )
        r2 = cli2.run_prompts([pr], stratum="exp104_code", max_tokens=256)
        assert len(seen_payloads) == 1
        assert r2[0].from_checkpoint is True
        assert abs(bud2.total_spent - bud1.total_spent) < 1e-12
    finally:
        if ckpt_path.exists():
            ckpt_path.unlink()


def test_platt_gates_and_holm_bonferroni_classification() -> None:
    adj = exp104._apply_holm_bonferroni({"m1": 0.01, "m2": 0.02, "m3": 0.04})
    assert adj["m1"] == pytest.approx(0.03)
    assert adj["m2"] == pytest.approx(0.04)
    assert adj["m3"] == pytest.approx(0.04)

    # Full end-to-end gate check using FakeExp104Backend on all 60 tasks
    tasks = exp104.build_exp104_benchmark()
    audit = {"n_tasks": 60, "n_domains": 12, "all_verified": True}
    models_res = {}
    for idx, mid in enumerate(exp104.DEFAULT_FAKE_MODELS):
        cli = exp104.FakeExp104Backend(mid, tasks, seed=2104 + idx * 1000)
        models_res[mid] = exp104.evaluate_model_exp104(
            cli,
            tasks,
            max_new_tokens=256,
            sandbox_timeout_s=2.0,
            sandbox_workers=8,
            bootstrap_iters=200,
            seed=2104 + idx * 1000,
        )
    bud = {"currency": "EUR", "max_budget": 15.0, "total_cumulative_spend": 0.65, "budget_halted": False}
    gates = exp104.evaluate_exp104_gates(models_res, benchmark_audit=audit, budget_summary=bud, bootstrap_iters=200, seed=2104)

    assert gates["H_104_HYGIENE"]["passed"] is True
    assert gates["H_104_PREMATURE"]["verdict"] == exp104.H104PrematureVerdict.PASS_PREMATURE_STOP_REPLICATED.value
    assert gates["H_104_PROPAGATION_BIND"]["verdict"] == exp104.H104PropagationVerdict.PASS_PROPAGATION_BIND_REPLICATED.value
    assert gates["H_104_VERIFY_MITIGATION"]["verdict"] == exp104.H104VerifyMitigationVerdict.PASS_VERIFY_BREAKS_BIND.value
    assert gates["pooled_item_clustered"]["n_task_clusters"] == 60
    assert gates["pooled_item_clustered"]["verify_minus_cg_balanced"]["ci95_bootstrap"][0] > 0.0


def test_end_to_end_dry_run_and_synthetic_smoke_cli() -> None:
    rc_dry = exp104.main(["--mode", "dry_run", "--max-eur", "15.0"])
    assert rc_dry == 0

    tag = uuid.uuid4().hex
    out_json = Path("/dev/shm") / f"test_exp104_smoke_{tag}.json"
    out_md = Path("/dev/shm") / f"test_exp104_smoke_{tag}.md"
    try:
        rc_smoke = exp104.main(
            [
                "--mode",
                "synthetic_smoke",
                "--max-tasks",
                "12",
                "--bootstrap-iters",
                "200",
                "--output",
                str(out_json),
                "--report",
                str(out_md),
            ]
        )
        assert rc_smoke == 0
        raw = out_json.read_text(encoding="utf-8")
        assert "NaN" not in raw and "Infinity" not in raw
        parsed = json.loads(raw)
        assert parsed["experiment_id"] == "EXP-104"
        assert parsed["metadata"]["zero_anthropic_spend"] is True
        assert parsed["metadata"]["zero_kaggle_spend"] is True
        assert len(parsed["models"]) == 3
        md = out_md.read_text(encoding="utf-8")
        assert "# EXP-104" in md
        assert "Per-Model Pass@1" in md
        assert "Cross-Model Item-Clustered Pooled Contrasts" in md
    finally:
        for p in (out_json, out_md):
            if p.exists():
                p.unlink()
