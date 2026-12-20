"""Finite-sample CRC for bounded regret and the strict score > lambda policy."""

import sys
from collections.abc import Sequence
from fractions import Fraction
from math import isfinite

from certiroute.exact_values import exact_fraction


def _normalized_positive(value: float) -> bool:
    """True when a score is large enough to be evidence, not underflow.

    Zeros and subnormals compare greater than nothing an ordinary scorer emits.
    ``value > 0`` is true for the smallest positive float, so it is not the test.
    """
    return value >= sys.float_info.min


def certified_lambda(
    scores: Sequence[float], regrets: Sequence[float], eps: float, B: float = 1.0
) -> float:
    """Threshold used to certify cheap routing.

    Returns the ``crc_lambda`` value, with two always-strong replacements. A
    subnormal raw threshold becomes ``1``. Exact ``0`` is kept when a normalized
    score (at least ``sys.float_info.min``) has positive regret, because epsilon
    accepts that risk; otherwise exact ``0`` becomes ``1``.
    ``CalibrationArtifact.threshold`` clamps a stored subnormal to ``1`` and
    leaves a stored exact zero unchanged.

    Selection is strict ``score > threshold``. A subnormal score above a
    returned threshold of ``0`` is selected. An exact score of ``0`` does not
    clear a threshold of ``0``.
    """
    threshold = crc_lambda(scores, regrets, eps, B)
    material_failure = any(
        _normalized_positive(score) and exact_fraction(regret) > 0
        for score, regret in zip(scores, regrets, strict=True)
    )
    if 0 < threshold < sys.float_info.min or (
        threshold < sys.float_info.min and not material_failure
    ):
        return 1.0
    return threshold


def crc_lambda(
    scores: Sequence[float], regrets: Sequence[float], eps: float, B: float = 1.0
) -> float:
    """Return the smallest feasible threshold, or the zero-loss threshold 1.

    Corrected risk = (sum(regrets with score > lambda) + B)/(n+1).
    Positive regret is compared exactly, including retained rational losses.
    Equality with epsilon is feasible. When the exact empty-selection term
    ``B/(n+1)`` already exceeds epsilon, the result is 1 even if the float of
    that term does not. With no positive loss to place, the zero-regret floor
    keeps the float value of ``B/(n+1)``. Equal scores are excluded together
    at their threshold because selection is strict.
    Empty or invalid data raises ValueError.
    """
    if not isfinite(B) or B <= 0 or not isfinite(eps) or not 0 <= eps <= B:
        raise ValueError("Require finite B > 0 and epsilon in [0, B].")
    if len(scores) == 0 or len(scores) != len(regrets):
        raise ValueError("Scores and regrets must have equal, nonzero length.")
    if any(not isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Scores must be finite and in [0, 1].")
    count = len(scores) + 1
    bound = Fraction(B)
    losses = []
    for score, regret in zip(scores, regrets, strict=True):
        if not isfinite(regret):
            raise ValueError("Regrets must be finite and in [0, B].")
        loss = exact_fraction(regret)
        if not 0 <= loss <= bound:
            raise ValueError("Regrets must be finite and in [0, B].")
        if score > 0 and loss > 0:
            losses.append((score, loss))
    if eps < float(bound / count):
        return 1.0
    regret_budget = Fraction(eps) * count - bound
    # float(B/(n+1)) can sit below the true ratio, so the gate above misses an
    # epsilon that still loses to the exact empty-selection term. A positive
    # score is not a feasible cutoff in that case.
    if regret_budget < 0:
        return 1.0 if losses else 0.0
    total_regret = Fraction(0)
    for score, loss in sorted(losses, reverse=True):
        total_regret += loss
        if total_regret > regret_budget:
            # Lowering the cutoff past this score admits all losses at this score.
            return float(score)
    return 0.0
