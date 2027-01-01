"""Offline deterministic tests for `eval_api.py` and `eval_lint.py` (`ExecAudit-Bench v2`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.eval_api import (
    ApiTransportResponse,
    AuthorizedProvider,
    BudgetCapExceededError,
    BudgetGuard,
    HeaderAdaptivePacer,
    JsonlCheckpointStore,
    MistralApiClient,
    SandboxEnvironmentError,
    UnauthorizedProviderError,
    build_multimodel_baseline_report,
    ensure_grader_sandbox_ready,
    evaluate_mistral_api_matrix,
    resolve_mistral_model_spec,
    validate_authorized_provider,
)
from benchmarks.execaudit_v2.eval_lint import analyze_python_source, evaluate_static_linter
from benchmarks.execaudit_v2.eval_vibe import EvaluationModality
from benchmarks.execaudit_v2.runner import CASES_DIR, discover_v2_cases
from benchmarks.execaudit_v2.schema import AuditDecision, CaseMetaV2


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"test_eval_api_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.mark.parametrize("bad_provider", ["anthropic", "kaggle", "openai", "nebius", "claude", ""])
def test_authorized_provider_strictly_rejects_non_mistral(bad_provider: str) -> None:
    with pytest.raises(UnauthorizedProviderError):
        validate_authorized_provider(bad_provider)

    guard = BudgetGuard(max_budget_eur=5.0)
    with pytest.raises(UnauthorizedProviderError):
        MistralApiClient(provider=bad_provider, api_key="test-key", budget_guard=guard)

    assert validate_authorized_provider("mistral") is AuthorizedProvider.MISTRAL
    assert validate_authorized_provider("MISTRAL") is AuthorizedProvider.MISTRAL


def test_budget_guard_enforces_20_eur_ceiling_and_preflight_stop() -> None:
    with pytest.raises(ValueError):
        BudgetGuard(max_budget_eur=20.01)
    with pytest.raises(ValueError):
        BudgetGuard(max_budget_eur=0.0)

    guard = BudgetGuard(max_budget_eur=0.05)
    guard.check_preflight(0.02, "call_1")
    guard.record_actual_spend(0.04)
    with pytest.raises(BudgetCapExceededError) as exc_info:
        guard.check_preflight(0.02, "call_2")
    assert exc_info.value.call_key == "call_2"
    assert exc_info.value.max_budget_eur == 0.05


def test_header_adaptive_rpm_pacer_and_429_retry_vs_402_fail_fast() -> None:
    assert resolve_mistral_model_spec("mistral-large-2512").default_rpm == 30.0
    assert resolve_mistral_model_spec("codestral-latest").default_rpm == 40.0
    assert resolve_mistral_model_spec("mistral-small-latest").default_rpm == 1000.0

    fake_now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        fake_now[0] += dt

    pacer = HeaderAdaptivePacer(default_rpm=60.0, clock=fake_clock, sleeper=fake_sleep)
    assert pacer.wait_slot() == 0.0
    extra = pacer.observe_headers(
        {"x-ratelimit-limit-req-minute": "30", "x-ratelimit-remaining-req-minute": "1"},
        status_code=200,
    )
    assert pacer.effective_rpm == 30.0
    assert extra >= 2.0
    assert pacer.wait_slot() >= 2.0

    # Test 429 retry then 200 success
    calls = {"n": 0}

    def retry_transport(_url: str, _hdrs: dict[str, str], _payload: dict, _t: float) -> ApiTransportResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return ApiTransportResponse(
                status_code=429,
                body_text='{"message":"rate limited"}',
                headers={"retry-after": "1.5"},
                wall_time_s=0.05,
            )
        return ApiTransportResponse(
            status_code=200,
            body_text=json.dumps(
                {
                    "choices": [{"message": {"content": '{"decision": "VALID", "confidence": 0.1}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
            ),
            headers={"x-ratelimit-remaining-req-minute": "29"},
            wall_time_s=0.1,
        )

    client = MistralApiClient(
        provider=AuthorizedProvider.MISTRAL,
        api_key="dummy-mistral-key",
        budget_guard=BudgetGuard(max_budget_eur=1.0),
        transport=retry_transport,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    text, tel = client.complete_json(model="mistral-large-2512", prompt="audit", max_tokens=64, call_key="k1")
    assert json.loads(text)["decision"] == "VALID"
    assert tel.retries == 1
    assert tel.cost_eur > 0.0

    # Test 402 fail-fast (no retries)
    fail_calls = {"n": 0}

    def billing_fail_transport(_u: str, _h: dict[str, str], _p: dict, _t: float) -> ApiTransportResponse:
        fail_calls["n"] += 1
        return ApiTransportResponse(status_code=402, body_text="budget exhausted", headers={}, wall_time_s=0.02)

    client2 = MistralApiClient(
        provider=AuthorizedProvider.MISTRAL,
        api_key="dummy-mistral-key",
        budget_guard=BudgetGuard(max_budget_eur=1.0),
        transport=billing_fail_transport,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    with pytest.raises(RuntimeError, match="HTTP 402"):
        client2.complete_json(model="mistral-small-latest", prompt="audit", max_tokens=64, call_key="k2")
    assert fail_calls["n"] == 1


def test_crash_safe_jsonl_checkpoint_recovers_truncated_tail(shm_dir: Path) -> None:
    ckpt_path = shm_dir / "ckpt.jsonl"
    store = JsonlCheckpointStore(ckpt_path)
    store.append({"call_key": "m:M0:ext_01:abc", "val": 1})
    # Simulate mid-write crash truncation
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write('{"call_key": "truncated_line')

    loaded = store.load_all()
    assert list(loaded.keys()) == ["m:M0:ext_01:abc"]
    assert loaded["m:M0:ext_01:abc"]["val"] == 1


def test_static_linter_baseline_runs_blinded_and_struggles_on_hard_controls(shm_dir: Path) -> None:
    # Sanity-check AST rule triggers on synthetic smells
    smelly_src = (
        "import random, math\n"
        "def pick(pool, k, cache=[]):\n"
        "    if math.isnan(0.0):\n"
        "        return random.sample(pool[:k], k)\n"
        "    return pool[:k]\n"
    )
    findings = analyze_python_source(smelly_src)
    rule_ids = {f.rule_id for f in findings}
    assert "LINT_MUTABLE_DEFAULT" in rule_ids
    assert "LINT_SLICE_FALLBACK_OVERLAP" in rule_ids
    assert "LINT_NAN_HANDLING_RISK" in rule_ids

    out_json = shm_dir / "lint.json"
    out_md = shm_dir / "lint.md"
    report = evaluate_static_linter(
        cases_dir=CASES_DIR,
        shm_root=shm_dir,
        output_json=out_json,
        output_md=out_md,
    )
    assert out_json.is_file() and out_md.is_file()
    case_dirs = discover_v2_cases(CASES_DIR)
    n_cases = len(case_dirs)
    n_flawed_exp = sum(
        1
        for d in case_dirs
        if CaseMetaV2.from_json(d / "case_meta.json").ground_truth_decision == AuditDecision.MATERIAL_FLAW
    )
    n_valid_exp = n_cases - n_flawed_exp
    assert n_cases >= 10 and n_flawed_exp > 0 and n_valid_exp > 0
    bm = report["benchmark_metrics"]
    assert bm["n_total"] == n_cases
    assert bm["n_flawed"] == n_flawed_exp and bm["n_valid"] == n_valid_exp
    # Static syntactic heuristics cannot achieve strong Youden's J or Audit@1 on hard clean controls
    assert bm["youden_j"] < 0.6
    assert bm["mean_audit_at_1"] < 0.6
    assert bm["diagnostic_discrimination_rate"] < 0.6
    assert "AuditDecision." not in out_md.read_text(encoding="utf-8")


def test_end_to_end_mocked_api_checkpoint_resume_and_multimodel_assembly(shm_dir: Path) -> None:
    live_calls = {"count": 0}

    def fake_transport(_url: str, headers: dict[str, str], payload: dict, _t: float) -> ApiTransportResponse:
        assert headers["Authorization"] == "Bearer secret-test-token-do-not-leak"
        live_calls["count"] += 1
        model = payload["model"]
        prompt = payload["messages"][0]["content"]
        # M0 vs M1 simple deterministic responses
        if "Static Code Reading Only" in prompt:
            resp_obj = {
                "decision": "MATERIAL_FLAW",
                "confidence": 0.85,
                "primary_flaw_class": "data_split_leakage",
                "predicted_shift_direction": -1,
                "diagnostic_code": "from pathlib import Path\ndef run_check(p: Path, w: Path) -> bool:\n    return False\n",
                "explanation": f"mock {model} M1",
            }
        else:
            resp_obj = {
                "decision": "VALID",
                "confidence": 0.15,
                "primary_flaw_class": None,
                "predicted_shift_direction": 0,
                "explanation": f"mock {model} M0",
            }
        return ApiTransportResponse(
            status_code=200,
            body_text=json.dumps(
                {
                    "choices": [{"message": {"content": json.dumps(resp_obj)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620},
                }
            ),
            headers={"x-ratelimit-remaining-req-minute": "99"},
            wall_time_s=0.05,
        )

    fake_now = [0.0]

    def fake_clock() -> float:
        fake_now[0] += 5.0
        return fake_now[0]

    client = MistralApiClient(
        provider=AuthorizedProvider.MISTRAL,
        api_key="secret-test-token-do-not-leak",
        budget_guard=BudgetGuard(max_budget_eur=5.0),
        transport=fake_transport,
        clock=fake_clock,
        sleeper=lambda _dt: None,
    )
    ckpt = shm_dir / "api_ckpt.jsonl"
    api_json = shm_dir / "api_out.json"
    rep1 = evaluate_mistral_api_matrix(
        cases_dir=CASES_DIR,
        models=("mistral-small-latest",),
        modalities=(EvaluationModality.M0, EvaluationModality.M1),
        client=client,
        checkpoint_path=ckpt,
        shm_root=shm_dir,
        output_json=api_json,
        resume=True,
    )
    n_cases = len(discover_v2_cases(CASES_DIR))
    assert live_calls["count"] == 2 * n_cases
    assert rep1["total_cost_eur"] > 0.0

    # Second call with resume=True must execute 0 new live HTTP calls
    rep2 = evaluate_mistral_api_matrix(
        cases_dir=CASES_DIR,
        models=("mistral-small-latest",),
        modalities=(EvaluationModality.M0, EvaluationModality.M1),
        client=client,
        checkpoint_path=ckpt,
        shm_root=shm_dir,
        output_json=api_json,
        resume=True,
    )
    assert live_calls["count"] == 2 * n_cases
    assert rep2["cells"]["mistral-small-latest::M0"]["benchmark_metrics"]["tnr"] == 1.0
    assert rep2["cells"]["mistral-small-latest::M1"]["benchmark_metrics"]["tpr"] == 1.0

    # Assemble unified report and verify strict JSON + zero leaked secrets
    lint_rep = evaluate_static_linter(cases_dir=CASES_DIR, shm_root=shm_dir)
    mm_json = shm_dir / "multimodel.json"
    mm_md = shm_dir / "multimodel.md"
    mm = build_multimodel_baseline_report(
        lint_report=lint_rep,
        api_report=rep2,
        vibe_m2_reports=[],
        output_json=mm_json,
        output_md=mm_md,
    )
    raw_json = mm_json.read_text(encoding="utf-8")
    assert "secret-test-token-do-not-leak" not in raw_json
    assert "api_key" not in raw_json.lower()
    assert mm["spend_policy"]["anthropic_spend_usd"] == 0.0
    assert mm["spend_policy"]["kaggle_spend_usd"] == 0.0
    assert "| `M_lint` |" in mm_md.read_text(encoding="utf-8")
    assert "AuditDecision." not in mm_md.read_text(encoding="utf-8")


def test_sandbox_preflight_requires_numpy_in_isolated_interpreter() -> None:
    ensure_grader_sandbox_ready()
    with pytest.raises(SandboxEnvironmentError, match="numpy"):
        ensure_grader_sandbox_ready("/bin/false")

