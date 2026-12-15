"""Exact nonnegative JSON dollars with a float view for reporting."""

import math
import sys
from collections import Counter
from collections.abc import Iterable
from decimal import Context, Decimal
from fractions import Fraction
from functools import cached_property
from typing import Self


class DecimalAmount:
    """The original number and its significant digits, indexed by decimal place."""

    def __init__(self, token: str) -> None:
        self.token = token
        coefficient, _, exponent = token.lower().partition("e")
        whole, _, fractional = coefficient.removeprefix("-").partition(".")
        significant = (whole + fractional).lstrip("0")
        self.digits = significant.rstrip("0")
        self.adjusted = 0
        if self.digits:
            try:
                shift = int(exponent or "0")
            except ValueError:
                # Parse an exponent longer than Python's integer string limit.
                shift = int(Decimal(exponent))
            self.adjusted = shift + len(significant) - len(fractional) - 1

    @property
    def negative(self) -> bool:
        return bool(self.digits) and self.token.startswith("-")

    def __lt__(self, other: Self) -> bool:
        return (bool(self.digits), self.adjusted, self.digits) < (
            bool(other.digits),
            other.adjusted,
            other.digits,
        )

    def __float__(self) -> float:
        return float(self.token)

    def places(self) -> Iterable[tuple[int, int]]:
        for offset, digit in enumerate(self.digits):
            if digit != "0":
                yield self.adjusted - offset, int(digit)


class JSONFloat(float):
    """A decoded JSON number that retains the token for exact accounting."""

    token: str
    overflowed: bool

    def __new__(cls, token: str, *, saturate: bool = False) -> Self:
        rounded = float(token)
        overflowed = math.isinf(rounded)
        if saturate and overflowed:
            rounded = math.copysign(sys.float_info.max, rounded)
        value = super().__new__(cls, rounded)
        value.token = token
        value.overflowed = overflowed
        return value

    @cached_property
    def exact(self) -> DecimalAmount:
        return DecimalAmount(self.token)


def parse_json_int(token: str, *, saturate: bool = False) -> int | JSONFloat:
    try:
        return int(token)
    except ValueError:
        # Preserve a bill whose digits exceed Python's decimal integer limit.
        return JSONFloat(token, saturate=saturate)


def exact_dollars(value: Fraction) -> float:
    """Return a float view and retain the exact token for journal accounting."""
    reported = float(value)
    numerator = Decimal(value.numerator)
    # Recorded decimal rates, markups and scaling have only 2 and 5 as denominator
    # factors. The denominator bit length bounds the number of places needed.
    precision = len(numerator.as_tuple().digits) + value.denominator.bit_length()
    exact = Context(prec=precision).divide(numerator, value.denominator)
    if exact == Decimal(str(reported)):
        return reported
    return JSONFloat(str(exact))


def _sum_places(amounts: Iterable[DecimalAmount]) -> dict[int, int]:
    """Add the occupied decimal places without allocating space for exponent gaps."""
    columns: Counter[int] = Counter()
    for amount in amounts:
        for place, digit in amount.places():
            columns[place] += digit

    digits: dict[int, int] = {}
    carry = next_place = 0
    for place, column in sorted(columns.items()):
        while carry and next_place < place:
            carry, digit = divmod(carry, 10)
            if digit:
                digits[next_place] = digit
            next_place += 1
        carry, digit = divmod(column + carry, 10)
        if digit:
            digits[place] = digit
        next_place = place + 1
    while carry:
        carry, digit = divmod(carry, 10)
        if digit:
            digits[next_place] = digit
        next_place += 1
    return digits


def exceeds_cap(amounts: Iterable[DecimalAmount], limit: float) -> bool:
    total = _sum_places(amounts)
    # The sum is in ascending place order. The first differing place or digit decides.
    return list(reversed(total.items())) > list(DecimalAmount(str(float(limit))).places())


def total_as_float(amounts: Iterable[DecimalAmount]) -> float:
    total = _sum_places(amounts)
    if not total:
        return 0.0
    highest = next(reversed(total))
    if highest < -324:
        return 0.0
    if highest > 308:
        return math.inf
    lowest = next(iter(total))
    # Binary64 rounding midpoints have no digits below 2**-1075's last decimal
    # place. Any remaining positive tail only needs to distinguish a tie.
    cutoff = -1075
    digits = "".join(
        str(total.get(place, 0)) for place in range(highest, max(lowest, cutoff) - 1, -1)
    )
    if lowest < cutoff:
        digits += "1"
    return float(f"{digits[0]}.{digits[1:]}e{highest}")
