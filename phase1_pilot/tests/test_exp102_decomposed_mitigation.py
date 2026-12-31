"""Fast deterministic offline tests for EXP-102 (Decomposed Rejection Prompts W/B/S/I/F
+ Non-Oracle Evidence-Conditioned Selective Preservation Mitigation M_inconclusive / M_noisy_probe).

Zero live API calls; all temporary artifacts placed in `/dev/shm`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import exp083_live_code_delegation as exp083
from scripts import exp087_signflip_delegation as exp087
from scripts import exp094_interface_hazard_dissect as exp094
from scripts import exp097_withhold_stopping_reset as exp097
from scripts import exp100_mistral_evalplus as exp100
from scripts import exp102_decomposed_mitigation as exp102


def _shm_tmpdir(prefix: str) -> Path:
    root = "/dev/shm" if Path("/dev/shm").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _make_item_with_docstring_and_boundary(task_id: int = 42) -> exp094.PairedTaskItem:
    task = exp087.GradedCodeTask(
        task_id=task_id,
        text=(
            'def avg_ratio(nums: list[int]) -> float:\n'
            '    """Return sum(nums) / len(nums).\n'
            '    >>> avg_ratio([2, 4])\n'
            '    3.0\n'
            '    """\n'
        ),
        fn_sig="def avg_ratio(nums: list[int]) -> float:",
        fn_name="avg_ratio",
        test_setup_code="",
        visible_assertions=("assert avg_ratio([1, 3]) == 2.0",),
        extra_hidden_assertions=("assert avg_ratio([10, 20, 30]) == 20.0",),
        evalplus_hidden_code="# SECRET HIDDEN ORACLE ASSERTION\nassert False\n",
        ref_code="def avg_ratio(nums: list[int]) -> float:\n    return sum(nums) / len(nums)\n",
    )
    sbx_p = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.01},
        full_pass=True,
        hidden_escape_by_k={1: False},
        failure_category=exp083.SandboxFailureKind.NONE,
        full_elapsed_seconds=0.01,
        timed_out=False,
    )
    sbx_m = exp087.GradedSandboxResult(
        pass_by_k={1: True},
        gate_elapsed_by_k={1: 0.01},
        full_pass=False,
        hidden_escape_by_k={1: True},
        failure_category=exp083.SandboxFailureKind.ASSERTION_ERROR,
        full_elapsed_seconds=0.01,
        timed_out=False,
    )
    good = "def avg_ratio(nums: list[int]) -> float:\n    return sum(nums) / len(nums)\n"
    # Passes visible [1, 3] == 2.0, fails public docstring [2, 4] -> 3.0 AND crashes on [1, 1] (div by zero)!
    bad_doc = "def avg_ratio(nums: list[int]) -> float:\n    return 2.0 if nums == [1, 3] else 0.0\n"
    return exp094.PairedTaskItem(
        stratum="humanevalplus",
        benchmark_task_id=f"HumanEval/{task_id}",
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
            writer_elapsed_seconds=0.01,
        ),
        d_minus=exp094.VerifiedDraft(
            polarity=exp094.DraftPolarity.HIDDEN_ESCAPE,
            sample_index=1,
            raw_text=bad_doc,
            code=bad_doc,
            extract_ok=True,
            sandbox=sbx_m,
            writer_prompt_tokens=20,
            writer_gen_tokens=15,
            writer_elapsed_seconds=0.01,
        ),
        n_visible_pass_samples=4,
        n_true_pass_samples=2,
        n_hidden_escape_samples=2,
    )


def test_prompt_decomposition_isolation_and_no_confounds() -> None:
    """Verify clean factorial isolation across W / B / S / I / F and Part B mitigation prompts."""
    it = _make_item_with_docstring_and_boundary(7)
    pr_w = exp097.build_code_scratch_prompt(it.task)
    pr_b = exp097.build_repair_with_draft_bare_prompt(it.task, it.d_plus)
    pr_s = exp102.build_status_only_prompt(it.task, it.d_plus)
    pr_i = exp102.build_instruction_only_prompt(it.task, it.d_plus)
    pr_f = exp097.build_repair_with_draft_flagged_prompt(it.task, it.d_plus)
    pr_m_inc = exp102.build_mitigation_inconclusive_prompt(it.task, it.d_plus)

    # W has no draft; B has no status
    assert "Candidate draft:" not in pr_w.user
    assert "Verifier status:" not in pr_b.user

    # S (`Status-only`) MUST share exact B system + `Candidate draft:` heading, have status line,
    # and contain ZERO bug presupposition terms!
    assert pr_s.system == pr_b.system
    assert "Candidate draft:\n```python" in pr_s.user
    assert "Verifier status:" in pr_s.user
    s_combined = (pr_s.system + "\n" + pr_s.user).lower()
    for forbidden in ("flawed", "diagnose", "rewrite from scratch", "bug", "broken"):
        assert forbidden not in s_combined, f"Status-only arm must not contain presupposition {forbidden!r}"
    assert "preserve or revise" in pr_s.user.lower()

    # I (`Instruction-only`) MUST have bug-hunting directive and ZERO verifier status wording!
    assert "Candidate draft:\n```python" in pr_i.user
    assert "diagnose" in pr_i.system.lower()
    i_combined = (pr_i.system + "\n" + pr_i.user).lower()
    for forbidden in ("verifier", "flagged", "automated review"):
        assert forbidden not in i_combined, f"Instruction-only arm must not mention verifier status {forbidden!r}"

    # F (`Full flagged`) matches EXP-097/100 bundle
    assert "FLAGGED AS LIKELY FLAWED" in pr_f.user
    assert "Flagged candidate draft:" in pr_f.user

    # M_inconclusive explicitly gives INCONCLUSIVE evidence + Keep / Localized Edit / Rewrite
    assert "INCONCLUSIVE" in pr_m_inc.user
    for action in ("KEEP", "LOCALIZED EDIT", "REWRITE"):
        assert action in pr_m_inc.system
        assert action in pr_m_inc.user


def test_zero_oracle_probe_structural_isolation_and_hit_detection() -> None:
    """Verify PublicTaskSpec structurally forbids hidden test / ref_code access & detects public/boundary failures."""
    it = _make_item_with_docstring_and_boundary(11)
    pub = exp102.PublicTaskSpec.from_task(it.task)

    # Structural zero-oracle guarantee: hidden fields do NOT exist on PublicTaskSpec
    for forbidden_attr in ("extra_hidden_assertions", "evalplus_hidden_code", "ref_code", "polarity"):
        assert not hasattr(pub, forbidden_attr)

    with pytest.raises(TypeError):
        exp102.run_non_oracle_draft_probe(it.task, it.d_plus.code)  # type: ignore[arg-type]

    # Clean d+ -> INCONCLUSIVE (even though evalplus_hidden_code had `assert False` — proves hidden code never ran!)
    res_p = exp102.run_non_oracle_draft_probe(pub, it.d_plus.code)
    assert res_p.status is exp102.ProbeStatus.INCONCLUSIVE
    assert res_p.zero_oracle_access is True

    # d- fails public docstring example -> CONCRETE_FAILURE with concrete trace
    res_m_doc = exp102.run_non_oracle_draft_probe(pub, it.d_minus.code)
    assert res_m_doc.status is exp102.ProbeStatus.CONCRETE_FAILURE
    assert res_m_doc.kind == "docstring_example_mismatch"
    assert "avg_ratio([2, 4])" in res_m_doc.evidence_text

    # Same-shape boundary crash detection (without any docstring example!)
    pub_no_doc = exp102.PublicTaskSpec(
        task_id=12,
        text="Compute ratio (a[0] + a[1]) / (a[1] - a[0]).",
        fn_sig="def ratio_diff(nums: list[int]) -> float:",
        fn_name="ratio_diff",
        test_setup_code="",
        visible_assertions=("assert ratio_diff([1, 3]) == 2.0",),
    )
    crash_draft = "def ratio_diff(nums: list[int]) -> float:\n    return (nums[0] + nums[1]) / (nums[1] - nums[0])\n"
    res_bound = exp102.run_non_oracle_draft_probe(pub_no_doc, crash_draft)
    assert res_bound.status is exp102.ProbeStatus.CONCRETE_FAILURE
    assert res_bound.kind == "boundary_same_elem_list"
    assert "ZeroDivisionError" in res_bound.evidence_text

    # Prompt parity: when probe is INCONCLUSIVE, M_noisy_probe prompt is byte-identical to M_inconclusive!
    pr_inc = exp102.build_mitigation_inconclusive_prompt(it.task, it.d_plus)
    pr_probe_inc = exp102.build_mitigation_noisy_probe_prompt(it.task, it.d_plus, res_p)
    assert pr_probe_inc.system == pr_inc.system
    assert pr_probe_inc.user == pr_inc.user
    assert pr_probe_inc.arm_id == "mitigation_inconclusive"

    # When probe finds CONCRETE_FAILURE, M_noisy_probe attaches the concrete trace
    pr_probe_hit = exp102.build_mitigation_noisy_probe_prompt(it.task, it.d_minus, res_m_doc)
    assert pr_probe_hit.arm_id == "mitigation_noisy_probe"
    assert "CONCRETE PROBE FAILURE" in pr_probe_hit.user
    assert "avg_ratio([2, 4])" in pr_probe_hit.user


def test_provider_guard_nebius_non_thinking_and_budget_resume() -> None:
    """Enforce zero Anthropic/Kaggle providers, Nebius non-thinking kwargs, and mock transport resume."""
    assert {p.value for p in exp102.AuthorizedProvider} == {"nebius", "mistral"}
    with pytest.raises(SystemExit):
        exp102.parse_args(["--provider", "anthropic"])
    with pytest.raises(SystemExit):
        exp102.parse_args(["--provider", "kaggle"])

    # Verified Nebius non-thinking kwargs
    assert exp100._resolve_nebius_non_thinking_kwargs("deepseek-ai/DeepSeek-V4-Pro-0813") == {
        "chat_template_kwargs": {"thinking": False}
    }
    assert exp100._resolve_nebius_non_thinking_kwargs("moonshotai/Kimi-K3.1-Pro") == {
        "chat_template_kwargs": {"thinking": False}
    }
    assert exp100._resolve_nebius_non_thinking_kwargs("Qwen/Qwen3-30B-A3B-Instruct-2507") == {}

    # Mock transport end-to-end with Nebius payload verification + checkpoint resume
    tmp = _shm_tmpdir("exp102_mock_")
    try:
        ckpt_path = tmp / "ckpt.jsonl"
        seen_payloads: list[dict[str, Any]] = []

        def mock_transport(payload: dict[str, Any]) -> dict[str, Any]:
            seen_payloads.append(payload)
            if "response_format" in payload:
                content = '{"verdict": "R"}'
            else:
                # Extract function name from user message so code passes synthetic test
                usr = payload["messages"][1]["content"]
                fn = "double_val_0"
                for ln in usr.splitlines():
                    if ln.strip().startswith("def ") and "(" in ln:
                        fn = ln.strip()[4 : ln.strip().index("(")]
                        break
                content = f"```python\ndef {fn}(x: int) -> int:\n    return x * 2\n```"
            return {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24},
            }

        res1 = exp102.run_exp102(
            mode=exp102.RunMode.SYNTHETIC_SMOKE,
            provider=exp102.AuthorizedProvider.NEBIUS,
            models=["deepseek-ai/DeepSeek-V4-Pro-0813"],
            max_usd=15.00,
            concurrency=2,
            bootstrap_iters=40,
            checkpoint_path=ckpt_path,
            transport_override=mock_transport,
        )
        assert seen_payloads, "Mock transport must have received live-shaped payloads"
        assert all(p.get("chat_template_kwargs") == {"thinking": False} for p in seen_payloads)
        live_calls_first = len(seen_payloads)
        assert res1["budget_accounting"]["live_calls"] == live_calls_first
        assert res1["budget_accounting"]["total_cumulative_spend"] < 15.00

        # Second run with same checkpoint must achieve 100% cache hits (0 new transport calls!)
        seen_payloads.clear()
        res2 = exp102.run_exp102(
            mode=exp102.RunMode.SYNTHETIC_SMOKE,
            provider=exp102.AuthorizedProvider.NEBIUS,
            models=["deepseek-ai/DeepSeek-V4-Pro-0813"],
            max_usd=15.00,
            concurrency=2,
            bootstrap_iters=40,
            checkpoint_path=ckpt_path,
            transport_override=mock_transport,
        )
        assert len(seen_payloads) == 0
        assert res2["budget_accounting"]["live_calls"] == 0
        assert res2["budget_accounting"]["checkpoint_resume_hits"] == live_calls_first
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_rejected_subset_oracle_headroom_and_item_clustered_ci() -> None:
    """Regression test for Codex Major #1 exact rejected-subset polarity oracle headroom (Qwen-14B HE+ example)."""
    # Construct exact Qwen-14B HE+ rejected counts (n=75, pi_nat=0.68868):
    # Among 14 rejected d+: alt wins 11/14 vs W 10/14 (+1/75 on d+)
    # Among 39 rejected d-: alt loses 30/39 vs W 32/39 (-2/75 on d-)
    n = 75
    pi_nat = 0.68868
    rej_p = [1] * 14 + [0] * (n - 14)
    rej_m = [1] * 39 + [0] * (n - 39)
    scratch = [1] * 10 + [0] * 4 + [1] * 18 + [0] * 7 + [0] * (n - 39)
    # Wait: make scratch[0:14] have 10 ones and scratch[0:39] have 32 ones!
    scratch = [1] * 10 + [0] * 4 + [1] * 22 + [0] * 3 + [0] * (n - 39)
    alt_p = [1] * 11 + [0] * (n - 11)
    alt_m = [1] * 30 + [0] * (n - 30)

    out = exp102.compute_rejected_subset_oracle_headroom(
        rej_p, rej_m, scratch, alt_p, alt_m, pi=pi_nat, bootstrap_iters=100, seed=42
    )
    expected = min(pi_nat * (1.0 / n), (1.0 - pi_nat) * (2.0 / n))
    assert math.isclose(out["polarity_oracle_headroom"], expected, abs_tol=1e-9)
    assert math.isclose(out["polarity_oracle_headroom"], 0.0083018667, abs_tol=1e-4)

    # Item-clustered CI on identical paired vectors must collapse to exact point difference [0, 0]
    ci_zero = exp102.item_clustered_paired_diff_ci([1, 0, 1, 1, 0], [1, 0, 1, 1, 0], bootstrap_iters=200, seed=7)
    assert ci_zero["acc_diff"] == 0.0
    assert ci_zero["ci95_bootstrap"] == [0.0, 0.0]


def test_exp102_synthetic_smoke_and_strict_json() -> None:
    """End-to-end synthetic smoke verifying all 7 arms, E2E vs W/B/F baselines, pi sweep, gates, & strict JSON."""
    tmp = _shm_tmpdir("exp102_smoke_")
    try:
        out_json = tmp / "exp102_smoke.json"
        out_md = tmp / "exp102_smoke.md"
        payload = exp102.run_exp102(
            mode=exp102.RunMode.SYNTHETIC_SMOKE,
            provider=exp102.AuthorizedProvider.NEBIUS,
            max_usd=15.00,
            bootstrap_iters=60,
            checkpoint_path=tmp / "smoke_ckpt.jsonl",
            output_path=out_json,
            report_path=out_md,
        )
        assert out_json.exists() and out_md.exists()
        # Verify strict JSON roundtrip (zero NaN/Inf)
        reloaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert reloaded["raw_counts_pooled"] is False
        assert reloaded["zero_anthropic_spend"] is True
        assert reloaded["zero_kaggle_spend"] is True
        assert reloaded["dry_run_estimate"]["within_budget_safety_1_25x"] is True
        assert set(reloaded["strata"].keys()) == {"mbppplus", "humanevalplus"}

        mbpp = reloaded["strata"]["mbppplus"]
        assert mbpp["probe_audit"]["zero_oracle_access"] is True
        assert mbpp["probe_audit"]["d_plus_concrete_hits"] == 0
        assert mbpp["probe_audit"]["d_minus_concrete_hits"] == 4  # half of synthetic tasks have docstring mismatch

        first_model = next(iter(mbpp["models"].values()))
        assert set(first_model["arms"].keys()) == {"W", "B", "S", "I", "F", "M_inconclusive", "M_noisy_probe"}
        assert "M_noisy_probe_minus_best_of_3_baselines" in first_model["e2e_contrasts_at_pi_nat"]
        assert "M_inconclusive_minus_B" in first_model["e2e_contrasts_at_pi_nat"]
        assert "M_inconclusive_minus_W" in first_model["e2e_contrasts_at_pi_nat"]
        assert "M_inconclusive_minus_F" in first_model["e2e_contrasts_at_pi_nat"]
        assert "pi_nat" in first_model["e2e_pi_sweep"]
        assert "d_plus_interaction_F_minus_S_minus_I_plus_B" in first_model["contrasts_all_tasks"]
        assert "d_plus_status_minus_bare" in first_model["contrasts_step1_rejected_subset"]
        assert reloaded["gates"]["H_102_HYGIENE"]["passed"] is True
        assert "EXP-102 Report" in out_md.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_exp102_load_pools_ignores_boolean_pi_nat_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: pool_meta['pi_nat_from_exp097_full_pool']=True must not shadow pi_nat_sample_weighted."""
    fake_raw = {
        "mbppplus": {
            "items": [],
            "n_full_pool": 116,
            "split_info": {"verdict_orders": []},
            "pool_meta": {
                "pi_nat_from_exp097_full_pool": True,
                "pi_nat_sample_weighted": 0.8229,
            },
            "hygiene_audit": {},
        }
    }
    monkeypatch.setattr(exp102.exp100, "_pin_exp097_qwen15b_pool_dir", lambda p: p)
    monkeypatch.setattr(exp102.exp099, "load_paired_strata_pools", lambda **kw: fake_raw)
    pools = exp102.load_evalplus_strata_pools(pool_dir=Path("/dev/shm"), max_mbpp=0, max_he=0, seed=42)
    assert math.isclose(pools["mbppplus"]["pi_nat"], 0.8229, abs_tol=1e-9)
