"""Bounded regret relative to the strong model."""

from fractions import Fraction
from math import isfinite

from certiroute.exact_values import ExactFloat


def regret(q_strong: float, q_cheap: float) -> float:
    if any(not isfinite(q) or not 0 <= q <= 1 for q in (q_strong, q_cheap)):
        raise ValueError("Quality scores must be finite and in [0, 1].")
    return ExactFloat(max(Fraction(0), Fraction(q_strong) - Fraction(q_cheap)))
