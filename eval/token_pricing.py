"""Shared pricing arithmetic for recorded per-million token rates."""

import sys
from fractions import Fraction

from eval.decimal_amounts import exact_dollars


def recorded_rate(rate: int | float) -> int | Fraction:
    return Fraction(str(rate)) if isinstance(rate, float) else rate


def token_dollars(numerator: int | Fraction, *, retain_exact: bool = False) -> float:
    """Scale the exact product before rounding. Saturate positive overflow."""
    dollars = Fraction(numerator, 1_000_000)
    try:
        return exact_dollars(dollars) if retain_exact else float(dollars)
    except OverflowError:
        if numerator < 0:
            raise
        return sys.float_info.max
