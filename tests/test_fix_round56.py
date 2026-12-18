"""Regressions for exact arithmetic across offline aggregation boundaries."""

import asyncio
import hashlib
import json
import random
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import pytest
from test_learned import learned as learned

from certiroute.config import load_config
from certiroute.provenance import content_hash
from eval import drift, multibench
from eval.benchmarks import BenchmarkRow, portfolio_metrics
from eval.fixtures import TokenCounts, TokenPrice, read_pricing
from eval.offline import compare
from eval.repeated import ScoredRow, StudyConfig, evaluate_draw, policy_metrics, summarize
from eval.sensitivity import TestCurve as Curve


def test_portfolio_preserves_discount_from_per_request_metrics() -> None:
    rows = [
        ScoredRow("a", 0.5, 0.5, 1.0, 1.0, 1e16, 1e16),
        ScoredRow("b", 0.5, 0.5, 1.0, 1.0, 0.0, 1.0),
    ]
    cheap = policy_metrics(rows, [1.0, 1.0], per_request=True)
    strong = policy_metrics(rows, [0.0, 0.0], per_request=True)
    parts = [{**cheap, "strong_cost_usd": strong["cost_usd"]}] * 3
    expected = float(Fraction(1, 10**16 + 1))

    assert cheap["cost_usd"] == strong["cost_usd"] == 5e15
    assert cheap["savings_vs_strong"] == expected
    assert portfolio_metrics(parts)["savings_vs_strong"] == expected


@pytest.mark.parametrize(
    ("rate", "counts", "expected_total", "expected_savings"),
    [
        (1_000_000, ((10**16, 10**16), (0, 1)), 1e16, float(Fraction(1, 10**16 + 1))),
        (2e-318, ((1, 1), (1, 1)), 5e-324, 0.0),
    ],
)
def test_offline_replay_uses_exact_modeled_totals(
    learned, rate, counts, expected_total, expected_savings
) -> None:
    config, config_path, splits, _, _ = learned
    rows = [
        row.model_copy(
            update={
                "cheap_usage": TokenCounts(prompt_tokens=cheap, completion_tokens=0),
                "strong_usage": TokenCounts(prompt_tokens=strong, completion_tokens=0),
            }
        )
        for row, (cheap, strong) in zip(splits["test"][:2], counts, strict=True)
    ]
    pricing = read_pricing(Path("configs/pricing.fixture.yaml"), config)
    price = TokenPrice(input_per_million=rate, output_per_million=0)
    pricing = pricing.model_copy(update={"models": {model: price for model in pricing.models}})

    summaries, _ = asyncio.run(compare(rows, config, config_path, pricing))
    cheap, strong = summaries[:2]
    assert cheap["cost_usd"] == strong["cost_usd"] == expected_total
    assert cheap["savings_vs_strong"] == expected_savings
    assert strong["savings_vs_strong"] == 0.0


def test_positive_modeled_costs_survive_fixture_rounding() -> None:
    price = TokenPrice(input_per_million=2e-318, output_per_million=0)
    cost = price.cost(TokenCounts(prompt_tokens=1, completion_tokens=0))
    rows = [ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 0.0, cost) for i in range(2)]

    assert cost == 0.0
    metrics = policy_metrics(rows, [0.0, 0.0])
    assert metrics["cost_usd"] == 5e-324
    assert metrics["savings_vs_strong"] == 0.0
    assert Curve(rows, [0.5, 0.5]).at(0.5) == metrics


def test_multibench_retains_subnormal_modeled_charges(tmp_path, monkeypatch) -> None:
    config = load_config(Path("configs/offline.gsm8k.yaml"))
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
    rows.sort(key=lambda row: content_hash([42, row.request["messages"]]))
    rows[0] = rows[0].model_copy(update={"q_cheap": 0, "cheap_output": "A"})
    manifest = {
        "dataset_sha256": "a" * 64,
        "pricing": {"cheap": [2e-318, 0], "strong": [2e-318, 0]},
    }
    monkeypatch.setattr(multibench, "load_task", lambda *_: (rows, manifest, config))

    result = multibench.run(tmp_path, tmp_path / "study", repeats=2)
    for task in result["tasks"]:
        strong = next(p for p in task["summaries"] if p["policy"] == "strong-only")
        cheap = next(p for p in task["summaries"] if p["policy"] == "cheap-only")
        assert strong["mean_cost_usd"] == 0.0  # Per request, one token rounds to zero.
        assert strong["mean_savings_vs_strong"] == 0.0
        assert cheap["mean_savings_vs_strong"] == 1.0
    saved = json.loads((tmp_path / "study" / "arc" / "pool-scores.json").read_text())
    scored = [ScoredRow.from_record(record) for record in saved]
    assert policy_metrics(scored[:2], [0.0, 0.0])["cost_usd"] == 5e-324


def test_drift_sums_individual_audit_charges(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    domains = {"long": list(range(300)), "short": list(range(300, 600))}
    rows = [ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 0.0, 1.0) for i in range(600)]
    order = domains["short"].copy()
    random.Random(int(content_hash(["monitor-v1", 42, 0, "short"]), 16)).shuffle(order)
    audit = order[100:200]
    for i in audit:
        rows[i] = ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 0.0, 0.0)
    rows[audit[0]] = ScoredRow(str(audit[0]), 0.5, 0.5, 1.0, 1.0, 1e16, 1.0)
    rows[audit[1]] = ScoredRow(str(audit[1]), 0.5, 0.5, 1.0, 1.0, 0.0, 1.0)
    (source / "pool-scores.json").write_text(json.dumps([asdict(r) for r in rows]))
    (source / "split-manifest.json").write_text(json.dumps({"domain_indices": domains}))
    hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("pool-scores.json", "split-manifest.json")
    }
    (source / "results.json").write_text(json.dumps({"hashes": hashes}))

    out = tmp_path / "drift"
    drift.run(source, out, repeats=2)
    first = json.loads((out / "long-to-short.jsonl").read_text().splitlines()[0])
    assert first["audit_incremental_cost_usd"] == 1e16
    assert first["audit_total_pair_cost_usd"] == 10000000000000002.0


def test_equal_task_strong_fraction_averages_once(tmp_path, monkeypatch) -> None:
    rows = [
        ScoredRow("0", 0.0, 0.5, 1.0, 1.0, 1e16, 1e16),
        ScoredRow("1", 1.0, 0.5, 1.0, 1.0, 0.0, 1.0),
        *[ScoredRow(str(i), 1.0, 0.5, 1.0, 1.0, 0.0, 0.0) for i in range(2, 10)],
    ]
    study = StudyConfig(repeats=2)
    policies = evaluate_draw(rows, rows, multibench.EPSILONS, study, per_request=True)
    draws = [{"repeat": i, "policies": policies} for i in range(2)]

    def run_task(name, *_):
        summaries, _ = summarize(draws, multibench.EPSILONS, study)
        return {"task": name, "summaries": summaries, "draws": draws}

    monkeypatch.setattr(multibench, "run_task", run_task)
    result = multibench.run(tmp_path, tmp_path / "study", repeats=2)
    for task in result["tasks"]:
        fixed = next(p for p in task["summaries"] if p["policy"] == "fixed-threshold")
        assert fixed["mean_strong_fraction"] == 0.1
        assert fixed["mean_savings_vs_strong"] == float(Fraction(1, 10**16 + 1))
