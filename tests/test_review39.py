"""Round-39 regression: a zero threshold still selects a subnormal score."""

from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.router.policy import certification


def test_zero_threshold_selects_subnormal_scores_and_only_subnormal_stays_strong():
    denormal = 5e-324
    scores = [denormal, 0.9]
    regrets = [1.0, 1.0]
    assert crc_lambda(scores, regrets, 1.0) == 0.0
    assert certified_lambda(scores, regrets, 1.0) == 0.0
    assert denormal > 0.0
    selected = [
        (score, regret) for score, regret in zip(scores, regrets, strict=True) if score > 0.0
    ]
    assert selected == [(denormal, 1.0), (0.9, 1.0)]
    assert certification(denormal, 0.0, "fk", "pk", {}) == ("cheap", "calibrated")
    assert certification(0.0, 0.0, "fk", "pk", {}) == ("strong", "calibrated")

    only_subnormal = [denormal, denormal, denormal]
    assert crc_lambda(only_subnormal, [1, 1, 1], 0.5) == denormal
    assert certified_lambda(only_subnormal, [1, 1, 1], 0.5) == 1.0
