"""Exact two-sided McNemar comparisons for aligned binary outcomes."""

from __future__ import annotations

from math import comb
from typing import TypedDict


class PairedTest(TypedDict):
    n: int
    a1_b0: int
    a0_b1: int
    p_two_sided: float


def exact_tail(wins: int, losses: int) -> float:
    """Double the smaller binomial tail conditional on the discordant count."""
    if min(wins, losses) < 0:
        raise ValueError("Counts must be nonnegative")
    n = wins + losses
    numerator = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * numerator) / (1 << n))


def mcnemar_exact_bits(a_bits: str, b_bits: str) -> PairedTest:
    """Each position must refer to the same item in both nonempty bit strings."""
    if not isinstance(a_bits, str) or not isinstance(b_bits, str):
        raise TypeError("Both outcomes must be bit strings")
    if not a_bits or len(a_bits) != len(b_bits) or (set(a_bits) | set(b_bits)) - {"0", "1"}:
        raise ValueError("Expected equal-length, nonempty binary strings")
    wins = sum(a > b for a, b in zip(a_bits, b_bits, strict=True))
    losses = sum(a < b for a, b in zip(a_bits, b_bits, strict=True))
    return PairedTest(n=len(a_bits), a1_b0=wins, a0_b1=losses, p_two_sided=exact_tail(wins, losses))
