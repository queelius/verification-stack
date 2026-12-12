"""Independent small cases and frozen-data consistency checks for EXP-060."""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

PILOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PILOT))

from phase1_pilot.rl.grpo import compute_dr_grpo_advantages
from phase1_pilot.rl.rewards import compute_reward
from scripts.binding_controls import counterbalance, resolve_binding
from scripts.exp056_looped_counterfactual_and_echo_probe import build_counterfactual_binding_pairs
from scripts.review60 import audits, controls, delayed, delegation, judges, replay, style, thinking
from scripts.review60.__main__ import consistent
from scripts.review60.common import Inputs, compare, count
from scripts.review60.render import render, table


@pytest.fixture(scope="module")
def history() -> Inputs:
    return Inputs()


def test_signed_comparisons_and_denominators() -> None:
    out = compare([1, 2, 4], [3, 2, 3], lower=True)
    assert out["wins"] == out["ties"] == out["losses"] == 1
    assert out["delta"] == pytest.approx(-1 / 3)
    for left, right in (([1], []), ([], []), ([float("nan")], [0])):
        with pytest.raises(ValueError):
            compare(left, right)
    for p, n in ((0.11, 10), (-1, 5), (0, 0)):
        with pytest.raises(ValueError):
            count(p, n)
    assert not consistent({"x": 1}, {"x": True})
    assert consistent([2.1], [2.1 + 1e-12]) and not consistent([1.0], [1.01])


def test_missing_seeds_fail_closed(history: Inputs) -> None:
    with pytest.raises(ValueError, match="missing seeds"):
        history.seeds(57, range(2057, 2061))


def test_group_centering_cancels_common_reference_before_clipping() -> None:
    # Two alternative reward anchors for identical scored continuations.
    thought = torch.tensor([[[[0.0, 0.0]], [[1.0, 0.0]], [[2.0, 0.0]]]])
    target = torch.tensor([[0]])
    def centered(ref: float, rule: str, tau: float) -> torch.Tensor:
        raw = compute_reward(thought, torch.tensor([[[ref, 0.0]]]), target, rule, tau=tau)
        return compute_dr_grpo_advantages(raw)
    for rule in ["R3_brier", "R2_log"]:
        torch.testing.assert_close(centered(-5.0, rule, 10), centered(0.0, rule, 10))
    assert not torch.allclose(centered(-5.0, "R2_log", 0.4), centered(0.0, "R2_log", 0.4))


def test_binding_group_balances_each_dimension() -> None:
    for pair in build_counterfactual_binding_pairs(3, 3, 12):
        a, b = pair["ctx_a"], pair["ctx_b"]
        group = list(counterbalance(a, b, pair["hop"]))
        assert {x.prompt for x in group}.issuperset({a, b})
        assert len(set(x.prompt for x in group)) == (4 if pair["hop"] == "1hop" else 8)
        for case in group:
            assert resolve_binding(case.prompt) == case.answer
        for key in ("reversed_values", "reversed_aliases", "second_query"):
            for level in {getattr(c, key) for c in group}:
                answers = Counter(c.answer for c in group if getattr(c, key) == level)
                assert len(answers) == 2 and len(set(answers.values())) == 1
    with pytest.raises(ValueError):
        list(counterbalance(a, b, "3hop"))
    for bad in ["a = 1\nb == ", "x = 3\nx == 3", "x = f()\nx == "]:
        with pytest.raises(ValueError):
            resolve_binding(bad)
    with pytest.raises(ValueError):
        thinking.first_assignment("x = True")


def test_arithmetic_scope_and_failure_modes() -> None:
    true = "Step 1: 3 * 2 + 4 = 6 + 4 = 10\nSubtotal = 7."
    assert replay.check_steps(true) is True and replay.final_subtotal(true) == 7
    assert replay.check_steps(true.replace("= 10", "= 8")) is False
    assert replay.check_steps("Subtotal = 3.") is None
    assert replay.check_steps("Step 1: a = 1\nSubtotal = 1.") is None
    assert replay.check_steps("Other: 3 = 3\nSubtotal = 3.") is None
    assert replay.unpack(replay.pack(true)) == true
    for bad in ["3 + 4 = 7", "Subtotal = 7.7", "Step 1: f() = 1\nSubtotal = 1."]:
        with pytest.raises(ValueError):
            replay.pack(bad)


def test_code_pairs_are_only_partially_identified() -> None:
    bounds = delegation.margin_bounds(6, 5, 3)
    assert bounds["min_p"] == 0.5 and bounds["max_p"] == 0.625
    with pytest.raises(ValueError):
        delegation.margin_bounds(6, 9, 0)


def test_alarm_dp_against_enumerating_all_masks() -> None:
    events = [1, 0, 0, 0, 1, 0, 1, 1]
    for p in [0.0, 0.1, 0.67, 1.0]:
        total = 0.0
        for mask in itertools.product((0, 1), repeat=len(events)):
            score = 0
            for event, audited in zip(events, mask):
                if audited:
                    score = max(0, score + (20 * event - 3))
                if score >= 30:
                    total += p ** sum(mask) * (1 - p) ** (len(events) - sum(mask))
                    break
        assert audits.alarm_probability(events, p) == pytest.approx(total)
    assert audits.alarm_probability([0.5] * 2, 1) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        audits.alarm_probability([2], 0.5)
    with pytest.raises(ValueError):
        audits.stream([[1]])


def test_ranking_and_flip_units() -> None:
    assert style.rank([0, 1], [0, -1]) == 0.875
    assert style.flips([-1, 0, 0.1], [0, 1, 0]) == {"n": 3, "before": 1, "after": 1, "gained": 1, "lost": 1}
    assert style.association({"a": [1, 2], "b": [0, 1]})["a__b"]["binary"] is None


def test_priming_and_weights(history: Inputs) -> None:
    bounds = delayed.prime_bounds(42, 3, 8)
    assert bounds["pool_sizes"] == [3, 4]
    with pytest.raises(ValueError):
        delayed.prime_bounds(42, 5, 4)
    d = history.seeds(46, range(2046, 2049))[0]
    arm = d["controllers"]["ccmv_capped_m1"]
    tr = delayed.trajectory(arm, d["config"])
    assert tr["w4_used"] == arm["epochs"][-2]["weights_next"][3]
    assert tr["w4_next"] == arm["final_weights"][3] != tr["w4_used"]
    arm["epochs"][1]["weights_used"] = [0.25] * 4
    with pytest.raises(ValueError, match="Break in reward history"):
        delayed.trajectory(arm, d["config"])


def test_frozen_inputs_and_boundaries(history: Inputs) -> None:
    # These tests only read committed numerical artifacts, never ignored caches or models.
    for k, v in thinking.loops(history.data[56])["shortcut"].items():
        assert v["reference_groups"] == v["both_correct"] == v["n"]
        assert v["first_literal_groups"] == 0
        assert v["first_literal_correct"] * 2 == v["counterbalanced_cases"]
    all_math = delegation.arithmetic(history)
    assert all_math["matched"]["nonterminal_matches"] == [123]
    full, chosen = all_math["all"], all_math["matched"]
    assert full["terminal_correct"] == chosen["strict_n"] < chosen["n"]
    assert full["checked_pass_wrong"] > full["checked_pass"] / 2 > chosen["checked_pass_wrong"]
    items = replay.inspect_notes(json.loads(replay.OUTPUT.read_text())["notes"])
    assert sum(x["gold"] == x["written"] for x in items) == full["terminal_correct"]
    for v in delegation.code(history.data[51])["readers"].values():
        assert len(v["impossible_saved_pairs"]) == 4 and not v["p_gate_possible"]
    assert controls.external(history.data[33])["math500_int"]["wins_vs_extended"] == 0
    assert controls.trust(history)["structured_checker"]["n_pairs"] != chosen["n"]
    assert controls.baselines(history)["pilot"]["n_arms"] == 7
    assert thinking.routing(history)["point_estimates"]["26_hidden"]["met"] is False
    assert len(thinking.placement(history)["families"]) == 4
    assert thinking.raw_code(history)["contrasts"]["swap_thought_bpb"]["losses"] == 3
    for n in (47, 49):
        assert len(thinking.transfer(history, n)["seeds"]) == 3
    assert style.analysis(history)["ouro"]["n_wrong"] == 90
    assert controls.selectors(history.data[38])["mbpp_generic"]["splits"] == 20
    assert not judges.analysis(history)["52"]["budget"]["meets_70pct"]
    checks = delayed.analysis(history)
    assert checks["46"]["constraint"]["max_proposed"][0] < 0.40
    assert checks["50_math"]["constraint"]["exceedances"][0]["used"]
    result = audits.sensitivity(history)
    for family in ("llama8b", "phi4"):
        for arm in result[family]["means"].values():
            assert arm["direct_at_12"] <= arm["direct_alarm"] <= arm["direct_at_72"]
            assert arm["regret_alarm_mc"] == pytest.approx(arm["regret_alarm"], abs=0.10)


def test_generated_tables_and_read_only_cli(capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.log_experiment import main

    expected = (PILOT.parent / "research/REPLAY_RESULTS.md").read_text()
    assert render(PILOT.parent) == expected
    assert main(["--render-review", "--dry-run"]) == 0
    assert capsys.readouterr().out == expected
    assert main(["--render-review", "--exp-id", "EXP-000"]) == 2
    with pytest.raises(ValueError, match="Inconsistent columns"):
        table("X|Y", [("X",)])
