"""Rational values with a binary64 view, shared by serving code and offline reports."""

from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction
from math import inf
from statistics import mean
from typing import Any, Self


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


class IntervalEndpoint(float):
    """Rounded interval endpoint with its ordering relative to the float view."""

    direction: int

    def __new__(cls, value: float | Fraction, direction: int = 0) -> Self:
        result = super().__new__(cls, float(value))
        result.direction = direction
        return result


def endpoint_exceeds(endpoint: float, target: float) -> bool:
    """Compare the underlying endpoint to a binary64 target before rounding."""
    return endpoint > target or (
        endpoint == target and isinstance(endpoint, IntervalEndpoint) and endpoint.direction > 0
    )


def exact_mean(values: Iterable[float]) -> ExactFloat:
    """Retain the rational mean for further aggregation."""
    return ExactFloat(mean(exact_fraction(value) for value in values))


def scaled_float(value: float, scale: int) -> float:
    """Convert display units with a single rounding of any retained exact value."""
    if not isinstance(value, ExactFloat):
        return value * scale
    scaled = exact_fraction(value) * scale
    try:
        return float(scaled)
    except OverflowError:
        # Match float multiplication's signed infinity for an overflowing result.
        return -inf if scaled < 0 else inf


def format_percent(value: float, places: int = 2) -> str:
    """Percent text from one rounding of any retained rational times 100."""
    return f"{scaled_float(value, 100):.{places}f}%"


def exact_text(value: object) -> str | None:
    """Sidecar text for a retained rational, including ratios past the digit limit."""
    if isinstance(value, ExactFloat) and value.exact != Fraction(value):
        try:
            return str(value.exact)
        except ValueError:
            # Means of many distinct ratios can exceed the integer string limit.
            return f"{Decimal(value.exact.numerator)}/{Decimal(value.exact.denominator)}"
    return None


def _exact_sidecar(value: object) -> str | None:
    return exact_text(value)


def _restore_exact(exact: str, saved: object) -> ExactFloat:
    """Sidecar rational for a saved float. It must round to that float.

    A sidecar only adds precision lost on rounding. One that denotes a different
    number would silently replace the saved metric, so it is malformed.
    """
    try:
        fraction = Fraction(exact)
    except ValueError:
        numerator, _, denominator = exact.partition("/")
        if not (numerator.removeprefix("-").isdecimal() and denominator.isdecimal()):
            raise
        fraction = Fraction(int(Decimal(numerator)), int(Decimal(denominator)))
    restored = ExactFloat(fraction)
    if isinstance(saved, bool) or not isinstance(saved, (int, float)) or float(restored) != saved:
        raise ValueError("Exact sidecar does not match its saved value.")
    return restored


def exact_record(record: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Keep numeric JSON fields and sidecars for precision lost on rounding."""
    result = record.copy()
    for field in fields:
        value = record[field]
        if isinstance(value, list):
            # One sidecar entry per displayed value, with null for exact float views.
            exact_values = [_exact_sidecar(item) for item in value]
            if any(item is not None for item in exact_values):
                result[field + "_exact"] = exact_values
        elif isinstance(value, dict):
            exact_map = {key: _exact_sidecar(item) for key, item in value.items()}
            if any(item is not None for item in exact_map.values()):
                result[field + "_exact"] = exact_map
        else:
            exact = _exact_sidecar(value)
            if exact is not None:
                result[field + "_exact"] = exact
    # Interval endpoints may be irrational. Their direction relative to the
    # displayed float suffices for exact comparisons against float targets.
    for field, value in record.items():
        if isinstance(value, list) and any(isinstance(v, IntervalEndpoint) for v in value):
            directions = [v.direction if isinstance(v, IntervalEndpoint) else 0 for v in value]
            if any(directions):
                result[field + "_endpoint_directions"] = directions
    return result


def restore_exact_fields(record: dict[str, Any], *fields: str) -> dict[str, Any]:
    """Read exact sidecars when present, accepting older float-only records."""
    values = record.copy()
    for field in fields:
        directions = values.pop(field + "_endpoint_directions", None)
        if directions is not None:
            values[field] = [
                IntervalEndpoint(value, direction)
                for value, direction in zip(values[field], directions, strict=True)
            ]
        exact = values.pop(field + "_exact", None)
        if isinstance(exact, list):
            values[field] = [
                _restore_exact(item, value) if item is not None else value
                for value, item in zip(values[field], exact, strict=True)
            ]
        elif isinstance(exact, dict):
            current = values[field]
            restored_map = {}
            for key, item in current.items():
                sidecar = exact.get(key)
                restored_map[key] = (
                    _restore_exact(sidecar, item) if isinstance(sidecar, str) else item
                )
            values[field] = restored_map
        elif exact is not None:
            values[field] = _restore_exact(exact, values.get(field))
    return values
