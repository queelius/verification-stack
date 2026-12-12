"""Review budgets and the value of a signal on small, fully enumerable populations."""

from __future__ import annotations

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp063_allocation import Screen, code_lotteries


def test_unrestricted_replacement_bounds_and_budget_thinning() -> None:
    truth = (0, 0, 1, 0, 1)
    flagged = (0, 1, 2)
    s = Screen(5, sum(truth), len(flagged), 1)
    bounds = s.bounds(2)
    totals = {sum(outputs) + sum(truth[3:]) for outputs in itertools.product((0, 1), repeat=3)}
    assert totals == set(range(bounds["min_right"], bounds["max_right"] + 1))
    assert bounds["wrong_flagged"] == 2 and bounds["right_flagged"] == 1
    for pool, k, name in [(range(5), 3, "random_wrong"), (flagged, 2, "common_wrong"),
                          (range(5), 2, "common_random_wrong")]:
        counts = [sum(1 - truth[i] for i in subset) for subset in itertools.combinations(pool, k)]
        assert bounds[name] == sum(counts) / len(counts)
    for invalid in (Screen(5, 5, 3, 1), Screen(5, 0, 3, 3), Screen(5, 1, 1, 1), Screen(5, 2.5, 1, 2)):
        with pytest.raises(ValueError):
            invalid.bounds(1)


def test_compare_with_every_subset_and_every_direction_of_gain() -> None:
    # Three tasks. A is a full pass, h a hidden failure and f a visible failure.
    initial = "Ahf"
    costs = (3, 2, 5)
    checks = set()

    def row(answers: str, selected: tuple[int, ...], use_gate: bool = False) -> dict[str, int]:
        return {"n": 3, "full": answers.count("A"), "escapes": answers.count("h"),
                "reader_tokens": sum(costs[i] for i in selected), "reader_calls": len(selected),
                "writer_calls": 3 if use_gate else 3 - len(selected), "gate_checks": 3 if use_gate else 0}

    for direct in itertools.product("Ahf", repeat=3):
        draft = row(initial, ())
        gate = row("Ah" + direct[2], (2,), True)
        routes = {"draft": draft, "self_only": row("".join(direct), (0, 1, 2)), "draft_self": gate}
        result = code_lotteries(Screen(3, 1, 1, 1), routes)
        for budget, sizes in (("calls", [1]), ("tokens", range(4))):
            # Exactly one call or every subset equally likely (q=1/2).
            observed = [row("".join(direct[i] if i in group else initial[i] for i in range(3)), group)
                        for k in sizes for group in itertools.combinations(range(3), k)]
            r = result[budget]
            for key, expectation in r["lottery"].items():
                assert expectation == sum(item[key] for item in observed) / len(observed)
            diff = [Fraction(gate[key]) - Fraction(sum(item[key] for item in observed), len(observed))
                    for key in ("full", "escapes")]
            gain, hidden = diff
            checks.add((gain > 0) - (gain < 0))
            assert r["more_passes"] == (gain > 0) and r["no_more_escapes"] == (hidden <= 0)
            assert r["penalty_tie"] == (float(gain / hidden) if min(diff) > 0 else None)
            assert r["extra_passes"] == pytest.approx(result["allocation"] + r["volume"])
    assert checks == {-1, 0, 1}
    with pytest.raises(ValueError, match="budget"):
        code_lotteries(Screen(3, 1, 1, 1), {**routes, "draft_self": {**gate, "reader_tokens": 100}})
    with pytest.raises(ValueError, match="conditional"):
        code_lotteries(Screen(3, 1, 1, 1), {**routes, "draft_self": {**gate, "full": 0}})


def test_pinned_replay_and_input_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from scripts import exp063_allocation as replay

    computed = replay.analyze()
    saved = json.loads(replay.REPORT.read_text())
    assert computed == {k: saved[k] for k in computed}
    for row in computed["results"].values():
        for key in ("tokens", "calls"):
            compare = row[key]
            assert compare["lottery"]["reader_" + key] == row["gate"]["reader_" + key]
            assert compare["lottery"]["writer_calls"] + compare["lottery"]["reader_calls"] == pytest.approx(160)
            assert compare["lottery"]["gate_checks"] == 0
    monkeypatch.setitem(replay.INPUTS, next(iter(replay.INPUTS)), "bad")
    with pytest.raises(ValueError, match="Different source"):
        replay.analyze()
