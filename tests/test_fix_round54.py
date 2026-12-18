"""Regressions for review 54 offline evaluation arithmetic."""

import json
from pathlib import Path

import pytest

from certiroute.config import load_config
from certiroute.provenance import content_hash
from eval import multibench
from eval.benchmarks import BenchmarkRow
from eval.fixtures import TokenCounts, TokenPrice
from eval.repeated import ScoredRow, policy_metrics
from eval.sensitivity import TestCurve as Curve


@pytest.mark.parametrize(
    ("count", "rate", "expected"),
    [(1, 2**53 + 1, 9007199254.740993), (1_797_693, 1e308, 1.797693e308)],
)
def test_multibench_uses_fixture_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, rate: int | float, expected: float
) -> None:
    config = load_config(Path("configs/offline.gsm8k.yaml"))
    seed = 42
    usage = TokenCounts(prompt_tokens=count, completion_tokens=0)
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
            strong_usage=TokenCounts(prompt_tokens=1, completion_tokens=0),
        )
        for word in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    ]
    rows.sort(key=lambda row: content_hash([seed, row.request["messages"]]))
    rows[0] = rows[0].model_copy(update={"q_cheap": 0, "cheap_output": "A"})
    # The last row belongs to the scored pool and is the only large charge.
    rows[-1] = rows[-1].model_copy(update={"cheap_usage": usage})
    manifest = {"dataset_sha256": "a" * 64, "pricing": {"cheap": [rate, 0], "strong": [rate, 0]}}
    monkeypatch.setattr(multibench, "load_task", lambda *_: (rows, manifest, config))

    out = tmp_path / "study"
    multibench.run_task("arc", tmp_path, out, 2, seed)

    scored = json.loads((out / "pool-scores.json").read_text())
    cost = next(row["cheap_cost"] for row in scored if row["id"] == rows[-1].id)
    assert cost == TokenPrice(input_per_million=rate, output_per_million=0).cost(usage) == expected


def test_cached_curve_preserves_selected_cost_at_extreme_price_ratios() -> None:
    rows = [ScoredRow("fixture", 0.5, 0.5, 1.0, 1.0, 1.0, 1e16)]
    curve = Curve(rows, [row.score for row in rows])

    assert curve.at(0.0)["cost_usd"] == 1.0
    assert curve.at(0.0)["savings_vs_strong"] == 0.9999999999999999
    for threshold in (0.0, 0.5, 1.0):
        assert curve.at(threshold) == policy_metrics(
            rows, [float(row.score > threshold) for row in rows]
        )

    rows.append(ScoredRow("other", 0.25, 0.5, 1.0, 1.0, 5e-324, 1.0))
    curve = Curve(rows, [row.score for row in rows])
    for threshold in (0.0, 0.25, 0.5, 1.0):
        assert curve.at(threshold) == policy_metrics(
            rows, [float(row.score > threshold) for row in rows]
        )


def test_random_mix_preserves_subnormal_fixture_cost() -> None:
    price = TokenPrice(input_per_million=5e-318, output_per_million=0)
    cost = price.cost(TokenCounts(prompt_tokens=1, completion_tokens=0))
    row = ScoredRow("fixture", 0.5, 0.5, 1.0, 1.0, cost, cost)

    assert cost == 5e-324
    mixed = policy_metrics([row], [0.5])
    assert mixed["cost_usd"] == cost
    assert mixed["savings_vs_strong"] == 0.0

    # Two half-subnormal expected charges also sum to one positive float.
    rows = [ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 0.0, cost) for i in range(2)]
    mixed = policy_metrics(rows, [0.5, 0.5])
    assert mixed["cost_usd"] == cost
    assert mixed["savings_vs_strong"] == 0.5
