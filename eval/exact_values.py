"""Exact rational values with a float view for offline metric reporting."""

from collections.abc import Iterable
from fractions import Fraction
from statistics import mean
from typing import Any, Self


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


def exact_mean(values: Iterable[float]) -> ExactFloat:
    """Retain the rational mean for further aggregation."""
    return ExactFloat(mean(exact_fraction(value) for value in values))


def exact_record(record: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Keep numeric JSON fields and add rational strings for rounded values."""
    result = record.copy()
    for field in fields:
        value = record[field]
        if isinstance(value, ExactFloat) and value.exact != Fraction(value):
            result[field + "_exact"] = str(value.exact)
    return result


def restore_exact_fields(record: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Read exact sidecars when present, accepting older float-only records."""
    values = record.copy()
    for field in fields:
        exact = values.pop(field + "_exact", None)
        if exact is not None:
            values[field] = ExactFloat(Fraction(exact))
    return values
