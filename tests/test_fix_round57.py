"""Regressions for exact savings and repeated-study aggregation."""

import json
from fractions import Fraction
from pathlib import Path

from eval import repeated
from eval.fixtures import TokenCounts, TokenPrice
from eval.offline import split_rows
from eval.repeated import ScoredRow, StudyConfig, draw_split, policy_metrics, summarize
from eval.sensitivity import POLICIES, SensitivityConfig, aggregate, summarize_cell
from eval.sensitivity import TestCurve as Curve


def test_sensitivity_cell_retains_subnormal_draw_costs() -> None:
    price = TokenPrice(input_per_million=2e-318, output_per_million=0)
    draws = []
    for n in (1, 2):
        cost = price.cost(TokenCounts(prompt_tokens=n, completion_tokens=0))
        row = ScoredRow(str(n), 0.5, 0.5, 1, 1, 0.0, cost)
        draws.append({"threshold": 0.5, **Curve([row], [0.5]).at(0.5)})

    assert [draw["cost_usd"] for draw in draws] == [0.0, 5e-324]
    cell = summarize_cell(draws, 0.1, SensitivityConfig(repeats=2), 1)
    assert cell["mean_cost_usd"] == float(Fraction("3e-324"))


def test_sensitivity_cell_averages_exact_strong_fractions() -> None:
    rows = [ScoredRow(str(i), 0.5, 0.5, 1, 1, 1.0, 1.0) for i in range(5)]
    curve = Curve(rows, [0.0, 0.5, 1.0, 1.0, 1.0])
    draws = [{"threshold": t, **curve.at(t)} for t in (0.0, 0.5)]

    cell = summarize_cell(draws, 0.1, SensitivityConfig(repeats=2), 1)
    assert cell["mean_strong_fraction"] == float(Fraction(3, 10))


def test_sensitivity_seed_aggregation_uses_unrounded_cell_costs() -> None:
    study = SensitivityConfig(
        training_seeds=[0, 1],
        ranking_seeds=[0],
        calibration_sizes=[1],
        test_size=1,
        repeats=2,
    )
    cells = []
    for seed, costs in enumerate(((1e16, 1e16 + 2), (1e16 + 2, 1e16 + 2))):
        draws = []
        for cost in costs:
            row = ScoredRow("r", 0.5, 0.5, 1, 1, cost, cost)
            draws.append({"threshold": 0.5, **Curve([row], [0.5]).at(0.5)})
        cell = summarize_cell(draws, 0.1, study, 1)
        for policy in POLICIES:
            cells.append(
                {
                    "training_seed": seed,
                    "calibration_size": 1,
                    "epsilon": 0.1,
                    "policy": policy,
                    **cell,
                }
            )
    pairs = [
        {
            "calibration_size": 1,
            "epsilon": 0.1,
            "mean_savings_advantage": 0.0,
            "paired_ci_bonferroni": [0.0, 0.0],
        }
    ]
    summaries, _ = aggregate(cells, pairs, study, [0.1])
    expected = float(Fraction(4 * 10**16 + 6, 4))
    assert cells[0]["mean_cost_usd"] == 1e16
    assert all(row["mean_cost_usd"] == expected for row in summaries)


def paired_draw(left, right):
    return {
        "policies": [
            {"policy": "CertiRoute", "epsilon": 0.1, **left},
            {"policy": "random-score-CRC", "epsilon": 0.1, **right},
        ]
    }


def test_repeated_mean_savings_averages_exact_ratios() -> None:
    draws = []
    for cost in (1.0, 2.0):
        row = ScoredRow("r", 0.5, 0.5, 1, 1, cost, 1e16)
        draws.append(paired_draw(policy_metrics([row], [1.0]), policy_metrics([row], [0.0])))

    summaries, _ = summarize(draws, [0.1], StudyConfig(repeats=2))
    assert summaries[0]["mean_savings_vs_strong"] == float(1 - Fraction(3, 2 * 10**16))


def test_repeated_paired_savings_preserves_small_difference() -> None:
    rows = [
        ScoredRow("a", 0.5, 0.5, 1, 1, 0.0, 1e17),
        ScoredRow("b", 0.5, 0.5, 1, 1, 0.0, 1.0),
    ]
    left = policy_metrics(rows, [1.0, 1.0])
    right = policy_metrics(rows, [1.0, 0.0])
    assert left["savings_vs_strong"] == right["savings_vs_strong"] == 1.0

    _, comparisons = summarize([paired_draw(left, right)] * 2, [0.1], StudyConfig(repeats=2))
    expected = float(Fraction(1, 10**17 + 1))
    assert comparisons[0]["mean_savings_advantage"] == expected
    assert comparisons[0]["paired_ci_bonferroni"] == [expected, expected]


def test_saved_repeated_draws_preserve_exact_modeled_costs(tmp_path, monkeypatch) -> None:
    study = StudyConfig(repeats=2, calibration_size=59)
    read_fixture = repeated.read_fixture
    read_pricing = repeated.read_pricing

    def tiny_fixture(path, config):
        rows, dropped = read_fixture(path, config)
        splits = split_rows(rows, study.seed)
        pool = splits["calibration"] + splits["test"]
        test_indices = [draw_split(len(pool), 59, study.seed, i)[1][0] for i in range(2)]
        assert test_indices[0] != test_indices[1]
        two_tokens = pool[test_indices[1]].id
        for index, row in enumerate(rows):
            usage = TokenCounts(prompt_tokens=2 if row.id == two_tokens else 1, completion_tokens=0)
            rows[index] = row.model_copy(update={"cheap_usage": usage, "strong_usage": usage})
        return rows, dropped

    def tiny_pricing(path, config):
        pricing = read_pricing(path, config)
        price = TokenPrice(input_per_million=2e-318, output_per_million=0)
        return pricing.model_copy(update={"models": {model: price for model in pricing.models}})

    monkeypatch.setattr(repeated, "read_fixture", tiny_fixture)
    monkeypatch.setattr(repeated, "read_pricing", tiny_pricing)
    out = tmp_path / "study"
    result = repeated.run(
        Path("data/eval/gsm8k/paired.jsonl"),
        Path("configs/offline.gsm8k.yaml"),
        Path("configs/pricing.gsm8k.yaml"),
        out,
        study,
    )
    draws = [json.loads(line) for line in (out / "draws.jsonl").read_text().splitlines()]
    summaries, comparisons = summarize(draws, result["epsilons"], study)

    assert result["summaries"][0]["mean_cost_usd"] == float(Fraction("3e-324"))
    assert summaries == result["summaries"]
    assert comparisons == result["paired_comparisons"]
