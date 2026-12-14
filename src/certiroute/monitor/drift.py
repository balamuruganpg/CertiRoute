"""Finite-horizon, two-sample DKW score-distribution alert (not a risk certificate)."""

import math
from bisect import bisect_right
from decimal import Context, Decimal, localcontext


def score_shift(
    reference: list[float], current: list[float], *, alpha: float = 0.05, windows: int = 10
) -> dict[str, float | bool]:
    """Union-bound two DKW bands and allocate alpha across predeclared windows.

    IID observations within each sample are required. Reusing a reference across
    windows is allowed by the union bound. Autocorrelated production traffic does
    not inherit this bound. A score-only detector can miss conditional label drift.
    """
    if not reference or not current or not 0 < alpha < 1 or windows < 1:
        raise ValueError("Nonempty samples and a valid finite horizon are required.")
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in reference + current):
        raise ValueError("Scores must be finite and in [0,1].")
    a, b = sorted(reference), sorted(current)
    size_a, size_b = len(a), len(b)
    distance_count = max(
        abs(bisect_right(a, x) * size_b - bisect_right(b, x) * size_a) for x in set(a + b)
    )
    with localcontext(Context(prec=60)):
        distance = Decimal(distance_count) / (size_a * size_b)
        log_term = Decimal(4 * windows).ln() - Decimal.from_float(alpha).ln()
        threshold = (log_term / (2 * size_a)).sqrt() + (log_term / (2 * size_b)).sqrt()
        detected = distance > threshold
    return {"statistic": float(distance), "threshold": float(threshold), "detected": detected}
