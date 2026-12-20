"""Regressions for confidence boundaries, quantiles, and exceedance aggregation."""

import json
import math
from fractions import Fraction
from statistics import NormalDist

import pytest

from eval.exact_values import ExactFloat, exact_fraction, exact_mean, restore_exact_fields
from eval.repeated import ScoredRow, StudyConfig, mean_interval, policy_metrics, quantile, summarize
from eval.sensitivity import POLICIES, SensitivityConfig, aggregate, summarize_cell


@pytest.mark.parametrize("comparisons", [1, 4])
def test_normal_interval_at_maximum_confidence(comparisons):
    study = StudyConfig(repeats=2, confidence=math.nextafter(1.0, 0.0))
    z = Fraction(-NormalDist().inv_cdf((1 - study.confidence) / (2 * comparisons)))
    expected = [float((1 - z) / 2), float((1 + z) / 2)]
    assert mean_interval([0.0, 1.0], study.confidence, comparisons) == expected


@pytest.mark.parametrize(
    "values",
    [[1e16, 1.0], [ExactFloat(Fraction(1, 3)), ExactFloat(1.0)]],
)
def test_quantile_median_rounds_once(values):
    assert quantile(values, 0.5) == float(exact_mean(values))


def test_quantile_interpolates_with_finite_extreme_values():
    assert quantile([-1e308, 1e308], 0.25) == -5e307


def test_regret_medians_preserve_exact_draw_values():
    rows = [ScoredRow(str(i), 0.5, 0.5, 0.0, 1.0, 1.0, 2.0) for i in range(3)]
    metrics = [policy_metrics(rows, probabilities) for probabilities in ([1, 0, 0], [1, 1, 1])]
    draws = [
        {
            "policies": [
                dict(metric, policy=policy, epsilon=0.5)
                for policy in ("CertiRoute", "random-score-CRC")
            ]
        }
        for metric in metrics
    ]
    expected = float(Fraction(2, 3))
    summaries, _ = summarize(draws, [0.5], StudyConfig(repeats=2))
    assert all(row["regret_quantiles"]["0.5"] == expected for row in summaries)
    cell = summarize_cell(
        [dict(metric, threshold=0.5) for metric in metrics],
        0.5,
        SensitivityConfig(repeats=2),
        1,
    )
    assert cell["regret_quantiles"]["0.5"] == expected


def test_sensitivity_exceedance_aggregation_rounds_once():
    study = SensitivityConfig(
        training_seeds=[0, 1], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=3
    )
    row = ScoredRow("x", 0.5, 0.5, 0.0, 1.0, 1.0, 2.0)
    cells = []
    for seed, probabilities in enumerate(([0.0, 1.0, 1.0], [1.0, 1.0, 1.0])):
        draws = [dict(threshold=0.5, **policy_metrics([row], [p])) for p in probabilities]
        cell = summarize_cell(draws, 0.5, study, 1)
        for policy in POLICIES:
            cells.append(
                dict(cell, training_seed=seed, calibration_size=1, epsilon=0.5, policy=policy)
            )
    pairs = [
        {
            "calibration_size": 1,
            "epsilon": 0.5,
            "mean_savings_advantage": 0.0,
            "paired_ci_bonferroni": [0.0, 0.0],
        }
    ]
    field = "fraction_exceeding_epsilon"
    expected = Fraction(5, 6)
    for records in (cells, json.loads(json.dumps(cells))):
        summaries, _ = aggregate(records, pairs, study, [0.5])
        for summary in summaries:
            assert summary[field] == summary["mean_regret"] == float(expected)
            saved = json.loads(json.dumps(summary))
            assert exact_fraction(restore_exact_fields(saved, field)[field]) == expected
            seed = saved["by_training_seed"][0]
            assert exact_fraction(restore_exact_fields(seed, field)[field]) == Fraction(2, 3)
