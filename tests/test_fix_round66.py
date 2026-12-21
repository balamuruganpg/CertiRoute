"""Regressions for sensitivity reference and report arithmetic and scaled costs."""

import json
import math
import sys
from fractions import Fraction

import pytest

from eval import multibench
from eval.exact_values import (
    ExactFloat,
    exact_fraction,
    exact_record,
    restore_exact_fields,
    scaled_float,
)
from eval.fixtures import TokenCounts, TokenPrice
from eval.repeated import (
    ScoredRow,
    StudyConfig,
    evaluate_draw,
    mean_interval,
    policy_metrics,
    summarize,
)
from eval.sensitivity import (
    MEAN_METRICS,
    POLICIES,
    SensitivityConfig,
    _mean_metrics,
    aggregate,
    render_report,
    summarize_cell,
)
from eval.sensitivity import TestCurve as Curve


def test_sensitivity_plot_averages_exact_baseline_risks(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-config"))
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eval.plot_sensitivity import render

    study = SensitivityConfig(
        training_seeds=[0, 1], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=3
    )
    cells, pairs, baselines = [], [], []
    for seed, labels in enumerate(((0, 1, 1), (1, 1, 1))):
        metrics = [
            Curve([ScoredRow(str(i), 0.5, 0.5, 0, q, 1.0, 2.0)], [0.5]).at(-1.0)
            for i, q in enumerate(labels)
        ]
        baselines.append(
            exact_record(
                dict(training_seed=seed, policy="cheap-only", **_mean_metrics(metrics)),
                *MEAN_METRICS,
            )
        )
        for policy in POLICIES:
            cell = summarize_cell([dict(m, threshold=0.0) for m in metrics], 1.0, study, 6)
            cells.append(
                dict(cell, training_seed=seed, calibration_size=1, epsilon=1.0, policy=policy)
            )
        pairs.append(
            dict(
                calibration_size=1,
                epsilon=1.0,
                mean_savings_advantage=0.0,
                paired_ci_bonferroni=mean_interval([0.0] * 3),
            )
        )
    summaries, advantages = aggregate(cells, pairs, study, [1.0])
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            dict(
                kind="offline_calibration_seed_sensitivity",
                study=study.model_dump(),
                epsilons=[1.0],
                summaries=summaries,
                advantages=advantages,
                baselines=baselines,
            )
        )
    )
    saved = json.loads(path.read_text())
    assert [
        exact_fraction(restore_exact_fields(row, "mean_regret")["mean_regret"])
        for row in saved["baselines"]
    ] == [Fraction(2, 3), Fraction(1)]
    expected = float(Fraction(5, 6))
    assert saved["summaries"][0]["mean_regret"] == expected

    lines = []
    plot = Axes.plot

    def capture_line(self, *args, **kwargs):
        if kwargs.get("label") in ("Random-mix reference", "Learned + CRC"):
            lines.append((kwargs["label"], args[0], args[1]))
        return plot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_line)
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    with matplotlib.rc_context():
        render(path, tmp_path / "plots")
    assert ("Random-mix reference", [0, expected], [1, 0.5]) in lines
    assert ("Learned + CRC", [expected], [0.5]) in lines


@pytest.mark.parametrize("source", ["live", "json", "legacy"])
def test_sensitivity_report_scales_exact_advantage_and_range(source):
    study = SensitivityConfig(
        training_seeds=[0], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=2
    )
    price = TokenPrice(input_per_million=1, output_per_million=0)
    costs = [
        price.cost(TokenCounts(prompt_tokens=n, completion_tokens=0)) for n in (199993, 200000)
    ]
    row = ScoredRow("a", 0.5, 0.5, 1.0, 1.0, *costs)
    learned, random = [policy_metrics([row], [p]) for p in (1.0, 0.0)]
    diff = exact_fraction(learned["savings_vs_strong"]) - exact_fraction(
        random["savings_vs_strong"]
    )
    assert diff == Fraction(7, 200000)
    cells = [
        dict(
            summarize_cell([dict(m, threshold=0.5)] * 2, 1.0, study, 3),
            training_seed=0,
            calibration_size=1,
            epsilon=1.0,
            policy=p,
        )
        for p, m in zip(POLICIES, (learned, learned, random), strict=True)
    ]
    pairs = [
        exact_record(
            dict(
                calibration_size=1,
                epsilon=1.0,
                mean_savings_advantage=ExactFloat(diff),
                paired_ci_bonferroni=mean_interval([diff, diff]),
            ),
            "mean_savings_advantage",
        )
    ]
    summaries, advantages = aggregate(cells, pairs, study, [1.0])
    result = dict(
        study=study.model_dump(),
        summaries=summaries,
        advantages=advantages,
        cells=cells,
        inference="local check",
        risk_ci_family_size=3,
        paired_ci_family_size=1,
        limitations=[],
        pricing=dict(description=""),
        dataset_manifest=dict(models={}, prompt_template="", generation={}, token_counts=""),
    )
    if source != "live":
        result = json.loads(json.dumps(result))
    if source == "legacy":
        result["advantages"][0].pop("mean_savings_advantage_exact")
        result["advantages"][0].pop("seed_pair_range_exact")
        assert (
            "| 1 | 1.0 | 0.003 | [0.003, 0.003] | 1/1 | 1/1 |" in render_report(result).splitlines()
        )
        return
    restored = restore_exact_fields(
        result["advantages"][0], "mean_savings_advantage", "seed_pair_range"
    )
    assert exact_fraction(restored["mean_savings_advantage"]) == diff
    assert [exact_fraction(v) for v in restored["seed_pair_range"]] == [diff, diff]
    assert "| 1 | 1.0 | 0.004 | [0.004, 0.004] | 1/1 | 1/1 |" in render_report(result).splitlines()


@pytest.mark.parametrize(
    "rate, count, expected_cost, expected_bar",
    [
        (1, 9, Fraction(9, 1000000), 0.009),
        (2e-318, 1, Fraction("2e-324"), 2e-321),
        (0.5, 9, Fraction(9, 2000000), 0.0045),
    ],
    ids=["ordinary", "subnormal", "report-rounding"],
)
def test_multibench_plot_scales_exact_mean_cost(
    tmp_path, monkeypatch, rate, count, expected_cost, expected_bar
):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-config"))
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eval.plot_expansion import render

    cost = TokenPrice(input_per_million=rate, output_per_million=0).cost(
        TokenCounts(prompt_tokens=count, completion_tokens=0)
    )
    assert exact_fraction(cost) == expected_cost
    cal = ScoredRow("cal", 0.5, 0.5, 1.0, 1.0, cost, cost)
    test = ScoredRow("test", 0.5, 0.5, 1.0, 1.0, cost, cost)
    study = StudyConfig(repeats=2)
    policies = evaluate_draw([cal], [test], multibench.EPSILONS, study, per_request=True)
    draws = [dict(repeat=i, policies=policies) for i in range(2)]

    def run_task(name, *_):
        summaries, _ = summarize(draws, multibench.EPSILONS, study)
        return dict(task=name, summaries=summaries, draws=draws)

    monkeypatch.setattr(multibench, "run_task", run_task)
    out = tmp_path / "multi"
    result = multibench.run(tmp_path, out, repeats=2)
    path = out / "results.json"
    saved = json.loads(path.read_text())
    assert [task["task"] for task in saved["tasks"]] == [
        "gsm8k",
        "arc",
        "mbpp",
        "equal-task portfolio",
    ]
    bars = []
    bar = Axes.bar

    def capture_bar(self, x, height, *args, **kwargs):
        bars.append(list(height))
        return bar(self, x, height, *args, **kwargs)

    monkeypatch.setattr(Axes, "bar", capture_bar)
    monkeypatch.setattr(Figure, "savefig", lambda *args, **kwargs: None)
    with matplotlib.rc_context():
        render(path, tmp_path / "plots")
    assert bars[1::3] == [[expected_bar] * 4] * 3
    report_rows = [
        line.split(" | ")
        for line in (out / "REPORT.md").read_text().splitlines()
        if line.startswith("| ") and " | 100.00% | " in line
    ]
    assert len(report_rows) == 12
    assert all(row[4] == f"{expected_bar:.3f}" for row in report_rows)
    for task in result["tasks"] + saved["tasks"]:
        for row in task["summaries"]:
            assert row["mean_cost_usd"] == float(expected_cost)
            restored = restore_exact_fields(row, "mean_cost_usd")
            assert exact_fraction(restored["mean_cost_usd"]) == expected_cost


def test_scaled_float_keeps_existing_overflow_behavior():
    for value in (sys.float_info.max, -sys.float_info.max):
        exact = ExactFloat(Fraction(value))
        expected = math.copysign(math.inf, value)
        assert scaled_float(value, 1000) == scaled_float(exact, 1000) == expected
