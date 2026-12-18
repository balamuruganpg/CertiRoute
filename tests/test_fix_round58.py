"""Regressions for exact offline draw, cell, and portfolio aggregation."""

import gzip
import hashlib
import json
import random
from fractions import Fraction
from pathlib import Path
from statistics import median

import pytest

from certiroute.config import load_config
from certiroute.provenance import content_hash
from eval import drift, sensitivity, shift
from eval.benchmarks import portfolio_metrics
from eval.exact_values import (
    ExactFloat,
    exact_fraction,
    exact_mean,
    exact_record,
    restore_exact_fields,
)
from eval.fixtures import TokenCounts, TokenPrice, read_fixture, read_pricing
from eval.offline import split_rows
from eval.repeated import ScoredRow, StudyConfig, policy_metrics, summarize, write_draws
from eval.sensitivity import SensitivityConfig, aggregate, nested_partition, summarize_cell
from eval.sensitivity import TestCurve as Curve
from eval.shift import ShiftConfig, partition_domains, question_length

INPUTS = (
    Path("data/eval/gsm8k/paired.jsonl"),
    Path("configs/offline.gsm8k.yaml"),
    Path("configs/pricing.gsm8k.yaml"),
)


@pytest.fixture(scope="module")
def offline_inputs():
    config = load_config(INPUTS[1])
    rows, dropped = read_fixture(INPUTS[0], config)
    pricing = read_pricing(INPUTS[2], config)
    return config, rows, dropped, pricing


def patch_costs(monkeypatch, module, offline_inputs, counts, rate, strong_count=None):
    _, rows, dropped, pricing = offline_inputs
    modified = []
    for row in rows:
        n = counts.get(row.id, 1)
        modified.append(
            row.model_copy(
                update={
                    "cheap_usage": TokenCounts(prompt_tokens=n, completion_tokens=0),
                    "strong_usage": TokenCounts(
                        prompt_tokens=n if strong_count is None else strong_count,
                        completion_tokens=0,
                    ),
                }
            )
        )
    price = TokenPrice(input_per_million=rate, output_per_million=0)
    monkeypatch.setattr(module, "read_fixture", lambda *_: (modified, dropped))
    monkeypatch.setattr(
        module,
        "read_pricing",
        lambda *_: pricing.model_copy(update={"models": dict.fromkeys(pricing.models, price)}),
    )


@pytest.mark.parametrize("case", ["savings", "subnormal"])
def test_shift_summary_and_saved_draw_precision(tmp_path, monkeypatch, offline_inputs, case):
    config, rows, _, _ = offline_inputs
    study = ShiftConfig(repeats=2, calibration_size=5, test_size=1)
    splits = split_rows(rows, study.seed)
    pool = splits["calibration"] + splits["test"]
    prefix = config.router.signature_prefix
    boundary = median(question_length(row.request, prefix) for row in splits["train"])
    domains = {"short": [], "long": []}
    for i, row in enumerate(pool):
        domain = "short" if question_length(row.request, prefix) <= boundary else "long"
        domains[domain].append(i)
    counts = {}
    for repeat in range(2):
        for partition in partition_domains(domains, study, repeat).values():
            row_id = pool[partition["test"][0]].id
            assert row_id not in counts
            counts[row_id] = repeat + 1
    rate, strong_count = (1_000_000, 10**16) if case == "savings" else (2e-318, None)
    patch_costs(monkeypatch, shift, offline_inputs, counts, rate, strong_count)
    # Fix the routing decision so the test exercises the actual selected charges.
    monkeypatch.setattr(shift, "crc_lambda", lambda *_: 0.0)

    result = shift.run(*INPUTS, tmp_path / "shift", study)
    draws = [json.loads(line) for line in (tmp_path / "shift/draws.jsonl").read_text().splitlines()]
    expected = float(1 - Fraction(3, 2 * 10**16)) if case == "savings" else 5e-324
    field = "savings_vs_strong" if case == "savings" else "cost_usd"
    for summary in result["summaries"]:
        assert summary["mean_" + field] == expected
        records = [
            restore_exact_fields(row, field)
            for draw in draws
            for row in draw["policies"]
            if all(row[k] == summary[k] for k in ("arm", "direction", "epsilon"))
        ]
        assert len(records) == 2
        assert exact_mean(row[field] for row in records) == expected


def write_drift_source(source, rows, domains):
    source.mkdir()
    (source / "pool-scores.json").write_text(json.dumps([row.to_record() for row in rows]))
    (source / "split-manifest.json").write_text(json.dumps({"domain_indices": domains}))
    hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest()
        for name in ("pool-scores.json", "split-manifest.json")
    }
    (source / "results.json").write_text(json.dumps({"hashes": hashes}))


@pytest.mark.parametrize("case", ["savings", "subnormal"])
def test_drift_summary_and_saved_draw_precision(tmp_path, case):
    domains = {"long": list(range(300)), "short": list(range(300, 600))}
    tiny = TokenPrice(input_per_million=1e-320, output_per_million=0)
    strong_cost = (
        10**14
        if case == "savings"
        else tiny.cost(TokenCounts(prompt_tokens=1, completion_tokens=0))
    )
    cheap_costs = {}
    for name, indices in domains.items():
        chosen = []
        for repeat in range(2):
            order = indices.copy()
            random.Random(int(content_hash(["monitor-v1", 42, repeat, name]), 16)).shuffle(order)
            chosen.append(set(order[200:300] if case == "savings" else order[100:200]))
        for repeat, count in enumerate((1, 2) if case == "savings" else (100, 300)):
            index = min(chosen[repeat] - chosen[1 - repeat])
            cheap_costs[index] = (
                count
                if case == "savings"
                else tiny.cost(TokenCounts(prompt_tokens=count, completion_tokens=0))
            )
    rows = [
        ScoredRow(str(i), 0.5, 0.5, 1, 1, cheap_costs.get(i, 0.0), strong_cost) for i in range(600)
    ]
    source = tmp_path / "source"
    write_drift_source(source, rows, domains)
    out = tmp_path / "drift"
    result = drift.run(source, out, repeats=2)
    for summary in result["summaries"]:
        draws = [
            json.loads(line)
            for line in (out / (summary["direction"] + ".jsonl")).read_text().splitlines()
        ]
        if case == "savings":
            field = "savings_vs_strong"
            expected = float(1 - Fraction(3, 2 * 10**16))
            for arm in ("before", "recalibrated", "detector_policy"):
                assert summary[arm]["mean_savings"] == expected
                assert (
                    exact_mean(restore_exact_fields(draw[arm], field)[field] for draw in draws)
                    == expected
                )
        else:
            field = "audit_total_pair_cost_usd"
            assert summary["mean_audit_pair_cost_usd"] == 5e-324
            assert exact_mean(restore_exact_fields(draw, field)[field] for draw in draws) == 5e-324


@pytest.mark.parametrize("case", ["subnormal", "cell_means"])
def test_sensitivity_saved_draws_and_cell_means(tmp_path, monkeypatch, offline_inputs, case):
    _, rows, _, _ = offline_inputs
    study = SensitivityConfig(
        training_seeds=[42] if case == "subnormal" else [42, 17],
        ranking_seeds=[0],
        calibration_sizes=[1],
        test_size=1,
        repeats=2,
    )
    counts = {}
    for seed in study.training_seeds:
        splits = split_rows(rows, seed)
        pool = splits["calibration"] + splits["test"]
        for repeat in range(2):
            _, test = nested_partition(len(pool), study, seed, repeat)
            row_id = pool[test[0]].id
            assert row_id not in counts
            counts[row_id] = (
                (repeat + 1)
                if case == "subnormal"
                else (10**16 if seed == 42 and repeat == 0 else 10**16 + 2)
            )
    patch_costs(
        monkeypatch,
        sensitivity,
        offline_inputs,
        counts,
        2e-318 if case == "subnormal" else 1_000_000,
    )
    out = tmp_path / "sensitivity"
    result = sensitivity.run(*INPUTS, out, study)
    saved = json.loads((out / "results.json").read_text())
    with gzip.open(out / "draws.jsonl.gz", "rt") as stream:
        draws = [json.loads(line) for line in stream]
    for cell in saved["cells"]:
        measurements = [
            row
            for draw in draws
            if draw["training_seed"] == cell["training_seed"]
            for values in draw["metrics"]
            for row in [dict(zip(saved["draw_columns"], values, strict=True))]
            if all(
                row[key] == cell[key]
                for key in ("policy", "ranking_seed", "calibration_size", "epsilon")
            )
        ]
        assert len(measurements) == 2
        restored = summarize_cell(
            measurements, cell["epsilon"], study, saved["risk_ci_family_size"]
        )
        assert restored == {key: cell[key] for key in restored}
    summaries, advantages = aggregate(
        saved["cells"], saved["paired_comparisons"], study, saved["epsilons"]
    )
    expected = 5e-324 if case == "subnormal" else 1e16 + 2
    assert all(row["mean_cost_usd"] == expected for row in result["summaries"])
    assert all(row["mean_cost_usd"] == expected for row in summaries)
    assert summaries == result["summaries"]
    assert advantages == result["advantages"]


@pytest.mark.parametrize("field", ["quality", "regret"])
def test_equal_draw_and_task_means_round_once(tmp_path, field):
    metrics = []
    curve_draws = []
    for n in (2, 3):
        labels = [
            (float(i < n), 1.0) if field == "quality" else (0.0, float(i < n)) for i in range(3)
        ]
        rows = [ScoredRow(str(i), 0.5, 0.5, qc, qs, 1.0, 2.0) for i, (qc, qs) in enumerate(labels)]
        metrics.append(policy_metrics(rows, [1.0] * 3, per_request=True))
        curve_draws.append({"threshold": 0.0, **Curve(rows, [0.5] * 3).at(0.0)})
    draws = [
        {"policies": [dict(m, policy=p, epsilon=0.1) for p in ("CertiRoute", "random-score-CRC")]}
        for m in metrics
    ]
    study = StudyConfig(repeats=2)
    key = "mean_" + field
    expected = float(Fraction(5, 6))
    assert summarize(draws, [0.1], study)[0][0][key] == expected
    assert summarize_cell(curve_draws, 0.1, SensitivityConfig(repeats=2), 1)[key] == expected
    assert portfolio_metrics([dict(m, strong_cost_usd=2.0) for m in metrics])[field] == expected
    path = tmp_path / "draws.jsonl"
    write_draws(path, draws)
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert summarize(saved, [0.1], study) == summarize(draws, [0.1], study)


def test_large_rational_mean_survives_json_roundtrip():
    # Aggregating savings ratios with distinct denominators can exceed the
    # integer-to-string digit limit even though the final float is finite.
    denominator = 10**5000 + 1
    expected = Fraction(denominator - 1, denominator)
    record = exact_record({"mean_savings": ExactFloat(expected)}, "mean_savings")
    restored = restore_exact_fields(json.loads(json.dumps(record)), "mean_savings")
    assert exact_fraction(restored["mean_savings"]) == expected
