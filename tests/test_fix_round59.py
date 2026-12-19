"""Regressions for saved offline costs and normal interval endpoint rounding."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import pytest

from certiroute.config import load_config
from eval import offline
from eval.exact_values import ExactFloat, exact_fraction, restore_exact_fields
from eval.fixtures import TokenCounts, TokenPrice, read_fixture, read_pricing
from eval.repeated import mean_interval


@pytest.mark.parametrize(
    ("rate", "counts", "expected_total"),
    [(2e-318, (1, 1), 5e-324), (1_000_000, (10**16 + 1, 1), 10**16 + 2)],
)
def test_offline_saved_observations_reproduce_cost_total(
    tmp_path, monkeypatch, rate, counts, expected_total
):
    input_path = Path("data/eval/sample.jsonl")
    config_path = Path("configs/offline.yaml")
    pricing_path = Path("configs/pricing.fixture.yaml")
    config = load_config(config_path)
    rows, dropped = read_fixture(input_path, config)
    pricing = read_pricing(pricing_path, config)
    chosen = offline.split_rows(rows, 42)["test"][:2]
    counts_by_id = dict(zip((row.id for row in chosen), counts, strict=True))
    price = TokenPrice(input_per_million=rate, output_per_million=0)
    modified = []
    for row in rows:
        usage = TokenCounts(prompt_tokens=counts_by_id.get(row.id, 0), completion_tokens=0)
        modified.append(row.model_copy(update={"cheap_usage": usage, "strong_usage": usage}))
    monkeypatch.setattr(offline, "read_fixture", lambda *_: (modified, dropped))
    monkeypatch.setattr(
        offline,
        "read_pricing",
        lambda *_: pricing.model_copy(update={"models": dict.fromkeys(pricing.models, price)}),
    )

    out = tmp_path / "offline"
    offline.run(input_path, config_path, pricing_path, out)
    saved = json.loads((out / "results.json").read_text())
    for summary in saved["summaries"]:
        records = [
            restore_exact_fields(row, "cost_usd")
            for row in saved["observations"]
            if (row["policy"], row["epsilon"]) == (summary["policy"], summary["epsilon"])
        ]
        assert len(records) == summary["n"]
        assert summary["cost_usd"] == expected_total
        assert float(sum(exact_fraction(row["cost_usd"]) for row in records)) == expected_total
        for row in records:
            count = counts_by_id.get(row["id"], 0)
            assert exact_fraction(row["cost_usd"]) == Fraction(str(rate)) * count / 1_000_000


@pytest.mark.parametrize(
    ("a", "b"),
    [(Fraction(0), Fraction("2e-324")), (Fraction(10**16), Fraction(10**16 + 2))],
)
def test_normal_interval_rounds_endpoints_once(a, b):
    z = Fraction(NormalDist().inv_cdf(1 - (1 - 0.95) / 2))
    center = (a + b) / 2
    half = z * (b - a) / 2
    expected = [float(center - half), float(center + half)]
    for values in ([a, b], [ExactFloat(a), ExactFloat(b)]):
        assert [value.hex() for value in mean_interval(values)] == [
            value.hex() for value in expected
        ]


def test_normal_interval_with_irrational_standard_error():
    # Sample variance is one, so the standard error is sqrt(1/3).
    values = [Fraction(10**16 + offset) for offset in (0, 1, 2)]
    z = NormalDist().inv_cdf(1 - (1 - 0.95) / (2 * 4))
    with localcontext() as context:
        context.prec = 100
        half = Decimal(z) / Decimal(3).sqrt()
        center = Decimal(10**16 + 1)
        expected = [float(center - half), float(center + half)]
    assert mean_interval(values, comparisons=4) == expected
    assert mean_interval(values, comparisons=4, bounds=(1e16, 1e16 + 2)) == [1e16, 1e16 + 2]
