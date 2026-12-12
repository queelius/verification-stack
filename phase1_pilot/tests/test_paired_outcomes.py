"""Regression tests for the lost discordances in the original EXP-051 report."""

import itertools
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.exp051_code_execution_witness_delegation import compare_visible_failures
from scripts.paired_outcomes import exact_tail, mcnemar_exact_bits


def test_discordance_orientation_and_reference_by_enumeration():
    for n in range(8):
        for w in range(n + 1):
            assignments = itertools.product((0, 1), repeat=n)
            extreme = sum(abs(2 * sum(z) - n) >= abs(2 * w - n) for z in assignments)
            a = "1" * w + "0" * (n - w) + "01"
            b = "0" * w + "1" * (n - w) + "01"
            assert mcnemar_exact_bits(a, b) == {
                "n": n + 2, "a1_b0": w, "a0_b1": n - w, "p_two_sided": extreme / 2**n,
            }


def test_no_silent_coercion_or_truncation():
    with pytest.raises(TypeError):
        mcnemar_exact_bits([1], [0])
    for a, b in [("0", "10"), ("", ""), ("0", "x"), ("?", "1")]:
        with pytest.raises(ValueError):
            mcnemar_exact_bits(a, b)
    with pytest.raises(ValueError):
        exact_tail(2, -1)


def test_visible_failures_use_the_same_noncontiguous_indices():
    outcomes = {"exec_witness": "10110", "coop": "01001", "skeptical": "00010", "self_only": "00100"}
    result = compare_visible_failures(
        outcomes, ["buggy_visible", "stealth_bug", "buggy_visible", "buggy_visible", "valid"]
    )
    assert result["witness_vs_coop_buggy_visible"] == {
        "n": 3, "a1_b0": 3, "a0_b1": 0, "p_two_sided": 0.25,
    }
    assert result["coop_vs_self_only_buggy_visible"]["a0_b1"] == 1
    assert compare_visible_failures(outcomes, ["valid"] * 5) == {}
    with pytest.raises(ValueError):
        compare_visible_failures(outcomes, ["valid"] * 4)
