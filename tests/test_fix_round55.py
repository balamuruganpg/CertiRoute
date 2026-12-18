"""Regressions for review 55 offline metric arithmetic."""

from fractions import Fraction
from math import nextafter
from pathlib import Path
from statistics import mean

import pytest

from certiroute.config import load_config
from certiroute.provenance import content_hash
from eval import multibench
from eval.benchmarks import BenchmarkRow, portfolio_metrics
from eval.fixtures import TokenCounts
from eval.repeated import ScoredRow, draw_split, policy_metrics
from eval.sensitivity import TestCurve as Curve


def test_savings_uses_unrounded_random_mix_cost() -> None:
    row = ScoredRow("a", 0.5, 0.5, 1.0, 1.0, 0.0, 5e-324)
    metrics = policy_metrics([row], [0.5])

    assert metrics["cost_usd"] == 0.0
    assert metrics["savings_vs_strong"] == 0.5


def test_savings_retains_discount_below_total_cost_precision() -> None:
    rows = [
        ScoredRow("a", 0.5, 0.5, 1.0, 1.0, 1e16, 1e16),
        ScoredRow("b", 0.5, 0.5, 1.0, 1.0, 0.0, 1.0),
    ]
    expected = float(Fraction(1, 10**16 + 1))

    direct = policy_metrics(rows, [1.0, 1.0])
    cached = Curve(rows, [0.5, 0.5]).at(0.0)
    assert direct["cost_usd"] == cached["cost_usd"] == 1e16
    assert direct["savings_vs_strong"] == cached["savings_vs_strong"] == expected


@pytest.mark.parametrize(
    ("cheap", "strong"),
    [([5e-324], [1.0]), ([0.0, 0.0, 0.0], [0.1, 0.1, 1.0])],
)
def test_cached_curve_retains_selected_quality(cheap: list[float], strong: list[float]) -> None:
    rows = [
        ScoredRow(str(i), 0.5, 0.5, qc, qs, 1.0, 2.0)
        for i, (qc, qs) in enumerate(zip(cheap, strong, strict=True))
    ]
    curve = Curve(rows, [row.score for row in rows])

    assert curve.at(0.0)["quality"] == mean(cheap)
    for threshold in (0.0, 0.5):
        assert curve.at(threshold) == policy_metrics(
            rows, [float(row.score > threshold) for row in rows]
        )


@pytest.mark.parametrize(
    ("cheap", "strong", "metric"),
    [(5e-324, 0.0, "quality"), (0.0, 5e-324, "regret")],
)
def test_weighted_quality_and_regret_retain_subnormal_terms(
    cheap: float, strong: float, metric: str
) -> None:
    rows = [ScoredRow(str(i), 0.5, 0.5, cheap, strong, 1.0, 1.0) for i in range(2)]

    assert policy_metrics(rows, [0.5, 1.0])[metric] == 5e-324


def test_cached_curve_retains_small_regret_terms() -> None:
    rows = [
        ScoredRow(str(i), 0.5, 0.5, 0.0, regret, 1.0, 2.0)
        for i, regret in enumerate((2**-53, 2**-53, 1.0))
    ]
    expected = float((1 + Fraction(1, 2**52)) / 3)

    assert Curve(rows, [0.5] * 3).at(0.0)["regret"] == expected
    assert policy_metrics(rows, [1.0] * 3)["regret"] == expected


def test_strong_fraction_averages_complement_probabilities() -> None:
    rows = [
        ScoredRow(str(i), score, 0.5, 1.0, 1.0, 1.0, 2.0) for i, score in enumerate((0.0, 0.5, 0.5))
    ]
    assert policy_metrics(rows[:2], [1.0, nextafter(1.0, 0.0)])["strong_fraction"] == 2**-54

    direct = policy_metrics(rows, [0.0, 1.0, 1.0])
    cached = Curve(rows, [row.score for row in rows]).at(0.0)
    assert direct["strong_fraction"] == cached["strong_fraction"] == 1 / 3


@pytest.mark.parametrize(
    ("costs", "strong_costs", "expected_cost", "expected_savings"),
    [
        ([0.0, 5e-324], [5e-324, 5e-324], 0.0, 0.5),
        ([1e16, 0.0], [1e16, 1.0], 5e15, float(Fraction(1, 10**16 + 1))),
    ],
)
def test_portfolio_savings_uses_exact_weighted_costs(
    costs: list[float], strong_costs: list[float], expected_cost: float, expected_savings: float
) -> None:
    metrics = portfolio_metrics(
        [
            {"quality": 1.0, "regret": 0.0, "cost_usd": cost, "strong_cost_usd": strong}
            for cost, strong in zip(costs, strong_costs, strict=True)
        ]
    )

    assert metrics["cost_usd"] == expected_cost
    assert metrics["savings_vs_strong"] == expected_savings


@pytest.mark.parametrize(
    ("rate", "counts", "policy", "probability", "expected"),
    [
        (1e308, (1_000_000, 1_000_000), "strong-only", None, 1e308),
        (5e-318, (1, 2), "random-mix-expected", 0.1, 5e-324),
    ],
)
def test_multibench_rounds_cost_after_dividing_by_test_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rate: float,
    counts: tuple[int, int],
    policy: str,
    probability: float | None,
    expected: float,
) -> None:
    config = load_config(Path("configs/offline.gsm8k.yaml"))
    seed = 42
    rows = [
        BenchmarkRow(
            id=word,
            task="arc",
            request={"messages": [{"role": "user", "content": word}]},
            q_cheap=1,
            q_strong=1,
            cheap_output="B",
            strong_output="B",
            cheap_usage=TokenCounts(prompt_tokens=0, completion_tokens=0),
            strong_usage=TokenCounts(prompt_tokens=counts[0], completion_tokens=0),
        )
        for word in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    ]
    rows.sort(key=lambda row: content_hash([seed, row.request["messages"]]))
    rows[0] = rows[0].model_copy(update={"q_cheap": 0, "cheap_output": "A"})
    _, test = draw_split(4, 2, seed, 0)
    for index, count in zip(test, counts, strict=True):
        rows[index + 2] = rows[index + 2].model_copy(
            update={"strong_usage": TokenCounts(prompt_tokens=count, completion_tokens=0)}
        )
    manifest = {"dataset_sha256": "a" * 64, "pricing": {"cheap": [rate, 0], "strong": [rate, 0]}}
    monkeypatch.setattr(multibench, "load_task", lambda *_: (rows, manifest, config))

    result = multibench.run_task("arc", tmp_path, tmp_path / "study", 2, seed)
    metrics = next(
        row
        for row in result["draws"][0]["policies"]
        if row["policy"] == policy and row.get("probability") == probability
    )

    assert metrics["cost_usd"] == expected
