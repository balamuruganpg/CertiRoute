"""Rational values with a binary64 view."""

from fractions import Fraction
from typing import Self


class ExactFloat(float):
    """Carry the unrounded value alongside its float view."""

    exact: Fraction

    def __new__(cls, value: Fraction | float) -> Self:
        result = super().__new__(cls, float(value))
        result.exact = Fraction(value)
        return result


def exact_fraction(value: float | Fraction) -> Fraction:
    """Use retained precision when available, including for values rounded to zero."""
    return value.exact if isinstance(value, ExactFloat) else Fraction(value)
