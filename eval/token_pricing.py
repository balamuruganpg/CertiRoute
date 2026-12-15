"""Shared pricing arithmetic for recorded per-million token rates."""

import sys
from fractions import Fraction


def recorded_rate(rate: int | float) -> int | Fraction:
    return Fraction(str(rate)) if isinstance(rate, float) else rate


def token_dollars(numerator: int | Fraction) -> float:
    """Scale the exact product before rounding. Saturate positive overflow."""
    try:
        return float(numerator / 1_000_000)
    except OverflowError:
        if numerator < 0:
            raise
        return sys.float_info.max
