"""Shared pricing arithmetic for recorded per-million token rates."""

import sys
from fractions import Fraction

from eval.decimal_amounts import exact_dollars
from eval.exact_values import ExactFloat


def recorded_rate(rate: int | float) -> int | Fraction:
    return Fraction(str(rate)) if isinstance(rate, float) else rate


def token_dollars(numerator: int | Fraction, *, retain_exact: bool = False) -> float:
    """Scale the exact product and retain it behind the reported float.

    The journal uses a decimal token; offline metrics use a rational value.
    Saturate positive overflow in either case.
    """
    dollars = Fraction(numerator, 1_000_000)
    try:
        return exact_dollars(dollars) if retain_exact else ExactFloat(dollars)
    except OverflowError:
        if numerator < 0:
            raise
        return sys.float_info.max
