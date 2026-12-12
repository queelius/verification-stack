"""Small exhaustive checks of the replay, independent of the historical measurements."""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.exp062_routing import Allocation, BUCKETS, Counts, ROUTES, Route, decisions, read_counts, totals
from scripts.paired_outcomes import exact_tail


def test_fixed_margin_exact_tails_are_nondecreasing() -> None:
    for net in range(161):
        vals = [exact_tail(net + k, k) for k in range((160 - net) // 2 + 1)]
        assert vals == sorted(vals)


def test_malformed_summary_rejected() -> None:
    row = {"n": 4, "t0_pass": 0.75, "gold_pass": 0.50, "mean_gen_toks": 1.75}
    assert read_counts(row, 4, 3) == Counts(2, 3, 7, 4)
    for diff in ({"mean_gen_toks": 1.8}, {"gold_pass": 1.0}, {"n": 5}, {"t0_pass": float("nan")}):
        with pytest.raises(ValueError):
            read_counts({**row, **diff}, 4, 3)
    for cols in (["00102"], ["00"], ["00000"]):
        with pytest.raises(ValueError):
            Allocation.build(cols, [1, 2, 2], np.array([[1], [1], [1]]))


def test_visible_gate_budget_counts_the_failure_fallback() -> None:
    sizes = dict(zip(BUCKETS, (2, 1, 2), strict=True))
    cells = {(b, "draft"): Counts(n * (b == "valid"), n * (b != "buggy_visible"), 0, 0) for b, n in sizes.items()}
    for action in ("self_only", "exec_witness"):
        cells.update({(b, action): Counts(1, 1, n * 4, n) for b, n in sizes.items()})
    rows = {k: totals(sizes, cells, ROUTES[k]) for k in ("draft_self", "self_only", "exec_self", "exec_witness")}
    assert rows["draft_self"] == {"n": 5, "full": 3, "escapes": 1, "reader_calls": 2, "reader_tokens": 8,
                                   "writer_calls": 5, "gate_checks": 5, "message_checks": 0,
                                   "decode_margin_vs_self_per_task": 12 / 5}
    assert rows["exec_self"]["message_checks"] == 3
    assert rows["self_only"]["writer_calls"] == 0
    assert decisions(rows, {"unique": False}) == {"h62a": False, "h62b": True, "h62c": False}


def test_bounds_match_all_possible_assignments_and_one_branch_switches() -> None:
    pytest.importorskip("scipy.optimize")
    bits = ["000000", "010010", "000000", "011000"]
    margins = np.array([[0, 1, 0, 1], [0, 0, 0, 0], [0, 1, 0, 1]])
    alloc = Allocation.build(bits, [2, 2, 2], margins)
    deadline = time.monotonic() + 30
    n = range(6)
    all_rescues = []
    for labels in set(itertools.permutations([0, 0, 1, 1, 2, 2])):
        counts = [[sum(int(s[i]) for i in n if labels[i] == k) for s in bits] for k in range(3)]
        if not np.array_equal(counts, margins):
            continue
        all_rescues.append(sum(labels[i] == 2 and bits[3][i] > bits[1][i] for i in n))
    result = alloc.paired(0, ROUTES["self_exec"], Route("self_only", "coop"), 0, deadline)
    assert result["rescues_min"] == min(all_rescues) == 0
    assert result["rescues_max"] == max(all_rescues) == 1
    assert not result["unique"]
    exactly_one = alloc.paired(0, ROUTES["exec_self"], ROUTES["self_only"], 1, deadline)
    assert exactly_one["unique"] and exactly_one["rescues_min"] == 1 and exactly_one["damage_max"] == 0
    draft = alloc.paired(0, ROUTES["draft_self"], ROUTES["self_only"], 2, deadline)
    assert draft["unique"] and draft["rescues_max"] == 2
    with pytest.raises(ValueError, match="budget"):
        alloc.paired(0, ROUTES["draft_self"], ROUTES["self_only"], 2, 0.0)
    impossible = Allocation.build(["110000", "110000"], [2, 2, 2], np.array([[2, 0], [0, 2], [0, 0]]))
    with pytest.raises(ValueError, match="Uncertified optimum"):
        impossible.paired(0, ROUTES["coop"], ROUTES["self_only"], 0, deadline)


def test_archived_routes_preserve_observed_margins() -> None:
    import json

    from scripts.exp062_routing import REPORT, SOURCE, prepare

    raw = json.loads(SOURCE.read_bytes())
    saved = json.loads(REPORT.read_bytes())
    sizes = raw["stage1_bucket_counts"]
    allocation, inputs = prepare(raw)
    assert saved["pattern_count"] == len(allocation.patterns)
    for name, cells in inputs.items():
        entry = saved["results"][name]
        direct = entry["routes"]["self_only"]
        accept = entry["routes"]["draft_self"]
        checked = entry["routes"]["exec_self"]
        for route, spec in ROUTES.items():
            assert entry["routes"][route] == totals(sizes, cells, spec)
        # Conditioning on passes guarantees both gain and loss counts without a join.
        simple = entry["paired"]["draft_self_vs_self_only"]
        assert simple["unique"]
        assert simple["rescues_min"] == sizes["valid"] - cells["valid", "self_only"].full
        assert simple["damage_min"] == cells["stealth_bug", "self_only"].full
        assert accept["full"] == direct["full"] + simple["net"]
        assert checked["full"] - accept["full"] == entry["paired"]["exec_self_vs_draft_self"]["net"]
        original = entry["paired"]["visible_exec_vs_coop"]
        assert original["margins_min_p"] <= original["min_p"] <= original["max_p"] <= original["margins_max_p"]
        assert not original["gate_possible"]
    raw["readers"]["phi4_14b"]["conditions"]["self_only"]["overall_mean_toks"] += 1
    with pytest.raises(ValueError, match="Token totals"):
        prepare(raw)
