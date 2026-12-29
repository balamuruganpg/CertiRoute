"""Finite-horizon, two-sample DKW score-distribution alert (not a risk certificate)."""

import math
from bisect import bisect_right
from decimal import Context, Decimal, localcontext

# Precision for the statistic/threshold comparison. Both are reported as floats
# only after the comparison, so rounding cannot flip a decision at the boundary.
_PRECISION = Context(prec=60)


def _check_horizon(size_a: int, size_b: int, alpha: float, windows: int) -> None:
    if size_a < 1 or size_b < 1 or not 0 < alpha < 1 or windows < 1:
        raise ValueError("Nonempty samples and a valid finite horizon are required.")


def _threshold(size_a: int, size_b: int, alpha: float, windows: int) -> Decimal:
    # Caller holds the precision context. log(4W/alpha) is taken as a difference
    # so very small positive alpha does not overflow the division.
    log_term = Decimal(4 * windows).ln() - Decimal.from_float(alpha).ln()
    return (log_term / (2 * size_a)).sqrt() + (log_term / (2 * size_b)).sqrt()


def shift_threshold(
    n_reference: int, n_current: int, *, alpha: float = 0.05, windows: int = 10
) -> float:
    """Alert threshold ``score_shift`` applies to these sample sizes, as a float."""
    _check_horizon(n_reference, n_current, alpha, windows)
    with localcontext(_PRECISION):
        return float(_threshold(n_reference, n_current, alpha, windows))


def can_alert(n_reference: int, n_current: int, *, alpha: float = 0.05, windows: int = 10) -> bool:
    """Whether any window of this size can alert: the statistic never exceeds 1."""
    _check_horizon(n_reference, n_current, alpha, windows)
    with localcontext(_PRECISION):
        return _threshold(n_reference, n_current, alpha, windows) < 1


def score_shift(
    reference: list[float], current: list[float], *, alpha: float = 0.05, windows: int = 10
) -> dict[str, float | bool]:
    """Union-bound two DKW bands and allocate alpha across predeclared windows.

    IID observations within each sample are required. Reusing a reference across
    windows is allowed by the union bound. Autocorrelated production traffic does
    not inherit this bound. A score-only detector can miss conditional label drift.
    """
    _check_horizon(len(reference), len(current), alpha, windows)
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in reference + current):
        raise ValueError("Scores must be finite and in [0,1].")
    a, b = sorted(reference), sorted(current)
    size_a, size_b = len(a), len(b)
    distance_count = max(
        abs(bisect_right(a, x) * size_b - bisect_right(b, x) * size_a) for x in set(a + b)
    )
    with localcontext(_PRECISION):
        distance = Decimal(distance_count) / (size_a * size_b)
        threshold = _threshold(size_a, size_b, alpha, windows)
        detected = distance > threshold
    return {"statistic": float(distance), "threshold": float(threshold), "detected": detected}
