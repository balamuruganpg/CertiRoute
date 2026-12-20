"""Regressions for retained calibration losses, interval widths, and summary replay."""

import json
import math
from fractions import Fraction

import pytest

from certiroute.calibration.crc import certified_lambda, crc_lambda
from eval.exact_values import (
    ExactFloat,
    endpoint_exceeds,
    exact_fraction,
    exact_record,
    restore_exact_fields,
)
from eval.offline import write_json
from eval.repeated import (
    ScoredRow,
    StudyConfig,
    evaluate_draw,
    mean_interval,
    policy_metrics,
    summarize,
)
from eval.sensitivity import POLICIES, SensitivityConfig, aggregate, evaluate_cell, summarize_cell
from eval.sensitivity import TestCurve as Curve


def test_crc_uses_retained_fractional_regret():
    cal = ScoredRow("cal", 0.5, 0.5, 3 * 2**-55, math.nextafter(0.5, 1), 1.0, 2.0)
    test = ScoredRow("test", 0.5, 0.5, 0.0, 1.0, 1.0, 2.0)
    epsilon = 0.75
    loss = exact_fraction(cal.regret)
    assert cal.regret == 0.5
    assert loss == Fraction(1, 2) + Fraction(1, 2**55)
    assert (1 + loss) / 2 - Fraction(epsilon) == Fraction(1, 2**56)
    for method in (crc_lambda, certified_lambda):
        assert method([cal.score], [cal.regret], epsilon) == 0.5
        assert method([cal.score], [cal.regret], math.nextafter(epsilon, 1)) == 0.0

    repeated = [
        row
        for row in evaluate_draw([cal], [test], [epsilon], StudyConfig(repeats=2))
        if row.get("epsilon") is not None
    ]
    sensitivity = evaluate_cell([cal], Curve([test], [0.5]), [epsilon], [0.5], "CRC")
    assert len(repeated) == 2
    for row in repeated + sensitivity:
        assert row["threshold"] == 0.5
        assert row["regret"] == 0.0
        assert row["strong_fraction"] == 1.0


def test_crc_retains_positive_loss_rounded_to_zero():
    loss = ExactFloat(Fraction("1e-340"))
    assert loss == 0.0
    for method in (crc_lambda, certified_lambda):
        assert method([0.5], [loss], 0.5) == 0.5
        assert method([0.5], [loss], math.nextafter(0.5, 1)) == 0.0
        with pytest.raises(ValueError, match="Regrets"):
            method([0.5], [ExactFloat(-loss.exact)], 0.5)


@pytest.mark.parametrize("comparisons", [1, 4])
def test_interval_widens_at_adjacent_confidences(comparisons):
    confidence = 0.5
    intervals = []
    for _ in range(16):
        intervals.append(mean_interval([-1.0, 1.0], confidence, comparisons))
        confidence = math.nextafter(confidence, 1.0)
    for smaller, larger in zip(intervals[:-1], intervals[1:], strict=True):
        assert larger[0] <= smaller[0] < smaller[1] <= larger[1]

    if comparisons == 1:
        # These consecutive confidence values reversed the interval ordering.
        smaller = mean_interval([-1.0, 1.0], 0.5000000000000004)
        larger = mean_interval([-1.0, 1.0], 0.5000000000000006)
        assert larger[0] <= smaller[0] < smaller[1] <= larger[1]
        assert larger[1] == pytest.approx(0.6744897501960827, abs=1e-15)


@pytest.mark.parametrize("replay", [False, True])
def test_sensitivity_ranges_use_exact_seed_and_pair_extrema(replay):
    study = SensitivityConfig(
        training_seeds=[0, 1], ranking_seeds=[0], calibration_sizes=[1], test_size=2, repeats=2
    )
    cells, pairs, risks, diffs = [], [], [], []
    for seed, (qc, qs, cc) in enumerate(
        [(0.0, 0.5, 0.0), (3 * 2**-55, math.nextafter(0.5, 1), 2e-320)]
    ):
        rows = [
            ScoredRow("tiny", 0.5, 0.5, qc, qs, cc, 1e-320),
            ScoredRow("large", 0.5, 0.5, qc, qs, 1e16, 1e16),
        ]
        cheap = policy_metrics(rows, [1.0, 1.0])
        strong = policy_metrics(rows, [0.0, 0.0])
        risks.append(exact_fraction(cheap["regret"]))
        diff = exact_fraction(cheap["savings_vs_strong"]) - exact_fraction(
            strong["savings_vs_strong"]
        )
        diffs.append(diff)
        for policy, metric in zip(POLICIES, [cheap, cheap, strong], strict=True):
            cell = summarize_cell([dict(metric, threshold=0.5)] * 2, 0.5, study, 6)
            cells.append(
                dict(cell, training_seed=seed, policy=policy, calibration_size=1, epsilon=0.5)
            )
        pairs.append(
            exact_record(
                dict(
                    calibration_size=1,
                    epsilon=0.5,
                    mean_savings_advantage=ExactFloat(diff),
                    paired_ci_bonferroni=mean_interval([diff, diff]),
                ),
                "mean_savings_advantage",
            )
        )
    if replay:
        cells, pairs = json.loads(json.dumps((cells, pairs)))
    summaries, advantages = aggregate(cells, pairs, study, [0.5])
    assert [min(risks), max(risks)] == [
        Fraction(1, 2),
        Fraction(18014398509481985, 36028797018963968),
    ]
    assert [exact_fraction(v) for v in summaries[0]["seed_mean_regret_range"]] == sorted(risks)
    for values in (
        summaries[0]["seed_mean_savings_range"],
        advantages[0]["seed_pair_range"],
    ):
        assert [exact_fraction(v) for v in values] == sorted(diffs)
        assert json.dumps(values) == "[-0.0, 0.0]"
        assert exact_fraction(values[0]) < 0 < exact_fraction(values[1])


def test_repeated_summary_json_retains_interval_comparisons_and_paired_sign(tmp_path):
    study = StudyConfig(repeats=2)
    epsilon = 2 / 3
    rows = [ScoredRow(str(i), 0.5, 0.5, 0.0, 1.0, 1.0, 2.0) for i in range(3)]
    metric = policy_metrics(rows, [1.0, 1.0, 0.0])
    draw = {
        "policies": [
            dict(metric, policy=p, epsilon=epsilon) for p in ("CertiRoute", "random-score-CRC")
        ]
    }
    summary = summarize([draw, draw], [epsilon], study)[0][0]
    assert summary["non_rejection"] is False
    assert exact_fraction(metric["regret"]) == Fraction(2, 3) > epsilon
    path = tmp_path / "summary.json"
    write_json(path, summary)
    saved = restore_exact_fields(json.loads(path.read_text()), "regret_ci", "regret_ci_bonferroni")
    for field in ("regret_ci", "regret_ci_bonferroni"):
        assert saved[field] == [epsilon, epsilon]
        assert endpoint_exceeds(summary[field][0], epsilon)
        assert endpoint_exceeds(saved[field][0], epsilon)
    assert saved["non_rejection"] == (
        not endpoint_exceeds(saved["regret_ci_bonferroni"][0], epsilon)
    )

    rows = [
        ScoredRow("tiny", 0.9, 0.1, 1.0, 1.0, 0.0, 1e-320),
        ScoredRow("large", 0.1, 0.9, 1.0, 1.0, 1e16, 1e16),
    ]
    a = policy_metrics(rows, [1.0, 0.0])
    b = policy_metrics(rows, [0.0, 1.0])
    diff = exact_fraction(a["savings_vs_strong"]) - exact_fraction(b["savings_vs_strong"])
    assert diff > 0 and float(diff) == 0.0
    draw = {
        "policies": [
            dict(a, policy="CertiRoute", epsilon=epsilon),
            dict(b, policy="random-score-CRC", epsilon=epsilon),
        ]
    }
    paired = summarize([draw, draw], [epsilon], study)[1][0]
    mean_field, ci_field = "mean_savings_advantage", "paired_ci_bonferroni"
    path = tmp_path / "paired.json"
    write_json(path, paired)
    saved = restore_exact_fields(json.loads(path.read_text()), mean_field, ci_field)
    assert exact_fraction(saved[mean_field]) == diff
    assert paired[ci_field] == saved[ci_field] == [0.0, 0.0]
    assert endpoint_exceeds(paired[ci_field][0], 0.0)
    assert endpoint_exceeds(saved[ci_field][0], 0.0)
