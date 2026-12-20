"""Regressions for fractional losses and unrounded summary decisions."""

import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean

import httpx
import pytest

from certiroute.config import GatewayConfig, load_config
from eval import shift
from eval.exact_values import ExactFloat, exact_fraction, exact_record, restore_exact_fields
from eval.repeated import (
    METRIC_FIELDS,
    ScoredRow,
    StudyConfig,
    mean_interval,
    policy_metrics,
    summarize,
)
from eval.sensitivity import (
    POLICIES,
    SensitivityConfig,
    aggregate,
    empirical_lambda,
    summarize_cell,
)
from eval.sensitivity import TestCurve as Curve


@pytest.mark.parametrize(
    "labels, expected_float",
    [([(2**-54, 1.0), (0.0, 2**-54)], 0.5), ([(0.0, 0.1), (0.2, 0.9)], 0.4)],
)
def test_fractional_regret_retains_exact_clipped_quality_differences(labels, expected_float):
    rows = [
        ScoredRow(str(i), 0.5, 0.5, cheap, strong, 1.0, 2.0)
        for i, (cheap, strong) in enumerate(labels)
    ]
    expected = mean(
        max(Fraction(0), Fraction(strong) - Fraction(cheap)) for cheap, strong in labels
    )
    for metric in (policy_metrics(rows, [1.0, 1.0]), Curve(rows, [0.5, 0.5]).at(0.0)):
        assert exact_fraction(metric["regret"]) == expected
        assert metric["regret"] == expected_float
        saved = json.loads(json.dumps(exact_record(dict(metric, threshold=0.0), *METRIC_FIELDS)))
        cell = summarize_cell([saved, saved], 0.5, SensitivityConfig(repeats=2), 1)
        assert cell["fraction_exceeding_epsilon"] == 0.0


def test_fractional_regret_clips_before_weighting():
    rows = [
        ScoredRow("a", 0.5, 0.5, 2**-54, 1.0, 1.0, 2.0),
        ScoredRow("b", 0.5, 0.5, 0.9, 0.2, 1.0, 2.0),
    ]
    loss = Fraction(1) - Fraction(2**-54)
    assert exact_fraction(policy_metrics(rows, [0.25, 1.0])["regret"]) == loss / 8
    assert exact_fraction(Curve(rows, [0.5, 0.5]).at(0.0)["regret"]) == loss / 2


def test_empirical_control_averages_retained_rational_losses():
    scores = [0.2, 0.3]
    losses = [ExactFloat(Fraction(2, 3)), ExactFloat(Fraction(1))]
    epsilon = 0.8333333333333333
    assert float(mean(exact_fraction(loss) for loss in losses)) == 0.8333333333333334
    assert empirical_lambda(scores, losses, epsilon) == 0.2
    assert empirical_lambda(scores, losses, math.nextafter(epsilon, 1.0)) == 0.0


def test_confidence_interval_widens_across_central_quantile_cutoff():
    cutoff = 1e-5
    confidences = [math.nextafter(cutoff, 0.0), cutoff, math.nextafter(cutoff, 1.0), 1.001e-5]
    intervals = [mean_interval([-1.0, 1.0], c) for c in confidences]
    for smaller, larger in zip(intervals[:-1], intervals[1:], strict=True):
        assert larger[0] <= smaller[0] < smaller[1] <= larger[1]


@pytest.mark.parametrize("replay", [False, True])
def test_constant_exact_regret_interval_rejects_rounded_epsilon(replay):
    epsilon = 2 / 3
    rows = [ScoredRow(str(i), 0.5, 0.5, 0.0, 1.0, 1.0, 2.0) for i in range(3)]
    metric = dict(policy_metrics(rows, [1.0, 1.0, 0.0]), threshold=0.5)
    assert exact_fraction(metric["regret"]) == Fraction(2, 3) > epsilon
    if replay:
        metric = json.loads(json.dumps(exact_record(metric, *METRIC_FIELDS)))
    cell = summarize_cell([metric, metric], epsilon, SensitivityConfig(repeats=2), 1)
    draw = {
        "policies": [
            dict(metric, policy=p, epsilon=epsilon) for p in ("CertiRoute", "random-score-CRC")
        ]
    }
    summaries, _ = summarize([draw, draw], [epsilon], StudyConfig(repeats=2))
    for summary in [cell, *summaries]:
        assert summary["regret_ci_bonferroni"] == [epsilon, epsilon]
        assert summary["non_rejection"] is False
    assert cell["fraction_exceeding_epsilon"] == 1.0


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("multipliers, expected", [([1, 2, 2], 1), ([0, 0, 1], 0)])
def test_irrational_interval_sign_survives_underflow_and_replay(replay, multipliers, expected):
    study = SensitivityConfig(
        training_seeds=[0], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=3
    )
    metric = policy_metrics([ScoredRow("r", 0.5, 0.5, 0.0, 1.0, 1.0, 2.0)], [1.0])
    cell = summarize_cell([dict(metric, threshold=0.5)] * 3, 0.5, study, 3)
    cells = [
        dict(cell, policy=p, training_seed=0, calibration_size=1, epsilon=0.5) for p in POLICIES
    ]
    differences = [Fraction("1e-340") * scale for scale in multipliers]
    pair = exact_record(
        {
            "calibration_size": 1,
            "epsilon": 0.5,
            "mean_savings_advantage": ExactFloat(mean(differences)),
            "paired_ci_bonferroni": mean_interval(differences),
        },
        "mean_savings_advantage",
    )
    assert pair["paired_ci_bonferroni"] == [0.0, 0.0]
    if replay:
        cells, pair = json.loads(json.dumps((cells, pair)))
    _, advantages = aggregate(cells, [pair], study, [0.5])
    assert advantages[0]["positive_pairs"] == 1
    assert advantages[0]["positive_adjusted_ci_pairs"] == expected


def test_shift_mean_within_target_uses_saved_exact_regret(tmp_path, monkeypatch):
    inputs = (
        Path("data/eval/gsm8k/paired.jsonl"),
        Path("configs/offline.gsm8k.yaml"),
        Path("configs/pricing.gsm8k.yaml"),
    )
    fields = load_config(inputs[1]).model_dump(mode="json")
    fields["calibration"].update(allowed_epsilons=[1 / 3, 2 / 3], default_epsilon=1 / 3)
    config = GatewayConfig.model_validate(fields)

    def forbidden(*args, **kwargs):
        raise AssertionError("Network access is forbidden.")

    monkeypatch.setattr(shift, "load_config", lambda _: config)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    out = tmp_path / "shift"
    result = shift.run(*inputs, out, shift.ShiftConfig(repeats=3, calibration_size=5, test_size=1))
    draws = [json.loads(line) for line in (out / "draws.jsonl").read_text().splitlines()]
    saved = json.loads((out / "results.json").read_text())
    assert saved["summaries"] == result["summaries"]
    for summary in saved["summaries"]:
        risks = [
            exact_fraction(restore_exact_fields(row, "regret")["regret"])
            for draw in draws
            for row in draw["policies"]
            if all(row[k] == summary[k] for k in ("direction", "arm", "epsilon"))
        ]
        assert len(risks) == 3
        assert summary["mean_within_target"] == (mean(risks) <= summary["epsilon"])
        if (summary["direction"], summary["arm"], summary["epsilon"]) == (
            "short-to-long",
            "source-control",
            1 / 3,
        ):
            assert risks == [Fraction(0), Fraction(0), Fraction(1)]
            assert summary["mean_regret"] == summary["epsilon"]
            assert summary["mean_within_target"] is False
