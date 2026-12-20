"""Regressions for exact event counts, confidence tails, and empirical risk."""

import json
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


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(
    "probabilities, expected_count", [([1.0, 1.0, 0.0], 2), ([2 / 3] * 3, 0), ([1, 0, 0], 0)]
)
def test_draw_exceedance_uses_exact_regret(replay, probabilities, expected_count):
    epsilon = 2 / 3
    rows = [ScoredRow(str(i), 0.5, 0.5, 0.0, 1.0, 1.0, 2.0) for i in range(3)]
    metric = dict(policy_metrics(rows, probabilities), threshold=0.5)
    assert (exact_fraction(metric["regret"]) > Fraction(epsilon)) == bool(expected_count)
    if expected_count:
        assert exact_fraction(metric["regret"]) == Fraction(2, 3)
        assert metric["regret"] == epsilon
    if replay:
        metric = json.loads(json.dumps(exact_record(metric, *METRIC_FIELDS)))

    measurements = [metric, metric]
    cell = summarize_cell(measurements, epsilon, SensitivityConfig(repeats=2), 1)
    draws = [
        {
            "policies": [
                dict(record, policy=policy, epsilon=epsilon)
                for policy in ("CertiRoute", "random-score-CRC")
            ]
        }
        for record in measurements
    ]
    summaries, _ = summarize(draws, [epsilon], StudyConfig(repeats=2))
    expected = expected_count / 2
    field = "fraction_exceeding_epsilon"
    assert cell[field] == expected
    assert all(summary[field][str(epsilon)] == expected for summary in summaries)


def test_shift_exceedance_matches_saved_exact_regret(tmp_path, monkeypatch):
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
    study = shift.ShiftConfig(repeats=2, calibration_size=5, test_size=3)
    out = tmp_path / "shift"
    result = shift.run(*inputs, out, study)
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
        assert len(risks) == 2
        expected = sum(risk > Fraction(summary["epsilon"]) for risk in risks) / len(risks)
        if (summary["direction"], summary["arm"], summary["epsilon"]) == (
            "short-to-long",
            "shifted",
            2 / 3,
        ):
            assert risks == [Fraction(1, 3), Fraction(2, 3)]
            assert expected == 0.5
        assert summary["fraction_exceeding_epsilon"] == expected


@pytest.mark.parametrize("replay", [False, True])
def test_positive_pairs_counts_underflowed_exact_savings(replay):
    study = SensitivityConfig(
        training_seeds=[0], ranking_seeds=[0], calibration_sizes=[1], test_size=2, repeats=2
    )
    rows = [
        ScoredRow("tiny", 0.9, 0.1, 1.0, 1.0, 0.0, 1e-320),
        ScoredRow("large", 0.1, 0.9, 1.0, 1.0, 1e16, 1e16),
    ]
    a = policy_metrics(rows, [1.0, 0.0])
    b = policy_metrics(rows, [0.0, 1.0])
    assert exact_fraction(a["savings_vs_strong"]) > exact_fraction(b["savings_vs_strong"])
    field = "mean_savings_advantage"
    for left, right in ((a, b), (b, a), (a, a)):
        diff = exact_fraction(left["savings_vs_strong"]) - exact_fraction(
            right["savings_vs_strong"]
        )
        assert float(diff) == 0.0
        cells = [
            dict(
                summarize_cell([dict(metric, threshold=0.5)] * 2, 0.5, study, 3),
                policy=policy,
                training_seed=0,
                calibration_size=1,
                epsilon=0.5,
            )
            for policy, metric in zip(POLICIES, (left, left, right), strict=True)
        ]
        pairs = [
            exact_record(
                {
                    "calibration_size": 1,
                    "epsilon": 0.5,
                    field: ExactFloat(diff),
                    "paired_ci_bonferroni": mean_interval([diff, diff]),
                },
                field,
            )
        ]
        if replay:
            cells, pairs = json.loads(json.dumps((cells, pairs)))
        _, advantages = aggregate(cells, pairs, study, [0.5])
        result = advantages[0]
        assert exact_fraction(restore_exact_fields(result, field)[field]) == diff
        assert result["positive_pairs"] == int(diff > 0)
        assert result["positive_adjusted_ci_pairs"] == int(diff > 0)


@pytest.mark.parametrize(
    "confidence, half_width",
    [(2.0**-55, 3.478645530839709e-17), (5e-324, 5e-324), (1e-323, 1.5e-323)],
)
def test_normal_interval_at_tiny_positive_confidence(confidence, half_width):
    study = StudyConfig(repeats=2, confidence=confidence)
    # The exact center and standard error are zero and one, respectively.
    assert mean_interval([-1.0, 1.0], study.confidence) == [-half_width, half_width]


@pytest.mark.parametrize("last_loss, expected", [(2.0**-52, 0.2), (0.0, 0.0)])
def test_empirical_control_rounds_risk_after_division(last_loss, expected):
    scores = [0.2, 0.3, 0.4]
    losses = [1.0, 1.0, last_loss]
    epsilon = 2 / 3
    threshold = empirical_lambda(scores, losses, epsilon)
    assert threshold == expected
    for candidate in (0.0, *scores, 1.0):
        risk = mean(loss * (score > candidate) for score, loss in zip(scores, losses, strict=True))
        assert (risk <= epsilon) == (candidate >= threshold)
