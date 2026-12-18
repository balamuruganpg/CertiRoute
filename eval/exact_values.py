"""Exact rational values with a float view for offline metric reporting."""

from fractions import Fraction
from typing import Self


class ExactFloat(float):
    """Carry the unrounded value through intermediate metric dictionaries."""

    exact: Fraction

    def __new__(cls, value: Fraction | float) -> Self:
        result = super().__new__(cls, float(value))
        result.exact = Fraction(value)
        return result


def exact_fraction(value: float) -> Fraction:
    """Use retained precision when available, including for values rounded to zero."""
    return value.exact if isinstance(value, ExactFloat) else Fraction(value)
