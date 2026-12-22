"""Regressions for exceedance text, dashboard percents, and cost scaling."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from eval.exact_values import ExactFloat, exact_fraction, exact_record
from eval.fixtures import TokenCounts, TokenPrice
from eval.repeated import ScoredRow, mean_interval, policy_metrics
from eval.sensitivity import POLICIES, SensitivityConfig, aggregate, summarize_cell
from eval.sensitivity import render_report as render_sensitivity
from eval.shift import arm_summary
from eval.shift import render_report as render_shift

ROOT = Path(__file__).resolve().parents[1]
CRC_LINE = "| 1 | 0.5 | CRC | 0.28750 | [0.28750, 0.28750] | 0.00% | "


def _measurement(regret: float) -> dict[str, float]:
    return {
        "regret": regret,
        "quality": 1.0,
        "cost_usd": 1.0,
        "savings_vs_strong": 0.0,
        "strong_fraction": 0.0,
        "threshold": 0.5,
    }


def _exceedance_result() -> dict:
    study = SensitivityConfig(
        training_seeds=[0], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=2
    )
    measurements = [_measurement(1)] * 23 + [_measurement(0)] * 57
    cell = summarize_cell(measurements, 0.5, study, 1)
    assert cell["fraction_exceeding_epsilon_exact"] == "23/80"
    cells = [
        dict(cell, training_seed=0, calibration_size=1, epsilon=0.5, policy=policy)
        for policy in POLICIES
    ]
    pairs = [
        {
            "calibration_size": 1,
            "epsilon": 0.5,
            "mean_savings_advantage": 0.0,
            "paired_ci_bonferroni": mean_interval([0.0, 0.0]),
        }
    ]
    summaries, advantages = aggregate(cells, pairs, study, [0.5])
    return {
        "study": study.model_dump(),
        "summaries": summaries,
        "advantages": advantages,
        "cells": cells,
        "inference": "local check",
        "risk_ci_family_size": 1,
        "paired_ci_family_size": 1,
        "limitations": [],
        "pricing": {"description": ""},
        "dataset_manifest": {
            "models": {},
            "prompt_template": "",
            "generation": {},
            "token_counts": "",
        },
    }


def _crc_line(result: dict) -> str:
    return next(
        line
        for line in render_sensitivity(result).splitlines()
        if line.startswith("| 1 | 0.5 | CRC |")
    )


def test_sensitivity_exceedance_formats_retained_ratio() -> None:
    live = _exceedance_result()
    saved = json.loads(json.dumps(live))
    crc = next(row for row in saved["summaries"] if row["policy"] == "CRC")
    assert crc["fraction_exceeding_epsilon_exact"] == "23/80"
    assert _crc_line(live) == _crc_line(saved) == f"{CRC_LINE}28.8% |"
    for row in saved["summaries"]:
        row.pop("fraction_exceeding_epsilon_exact")
    assert _crc_line(saved) == f"{CRC_LINE}28.7% |"

    retained = json.loads(json.dumps(live))
    cell = next(row for row in retained["summaries"] if row["policy"] == "CRC")
    cell["fraction_exceeding_epsilon"] = float(Fraction(7, 2000))
    cell["fraction_exceeding_epsilon_exact"] = "7/2000"
    assert _crc_line(retained) == f"{CRC_LINE}0.3% |"
    cell.pop("fraction_exceeding_epsilon_exact")
    assert _crc_line(retained) == f"{CRC_LINE}0.4% |"


def _study_document(baselines: list[dict], summaries: list[dict], shift: dict) -> dict:
    manifest = {
        "dataset_sha256": "a" * 64,
        "models": {"cheap": "fixture-cheap", "strong": "fixture-strong"},
        "quality_metric": "exact_match",
        "prompt_template": "prompt",
        "selected_source_indices": [0],
    }
    pricing = {"as_of": "2020-01-01", "description": "fixture"}
    return {
        "main": {
            "kind": "offline_calibration_seed_sensitivity",
            "dataset_manifest": manifest,
            "pricing": pricing,
            "epsilons": [0.05],
            "study": {
                "training_seeds": sorted({row["training_seed"] for row in baselines}),
                "test_size": shift["test_size"],
                "calibration_sizes": [1],
                "repeats": 1,
            },
            "baselines": baselines,
            "summaries": summaries,
        },
        "shift": {
            "kind": "offline_within_gsm8k_length_shift",
            "dataset_manifest": manifest,
            "pricing": pricing,
            "summaries": shift["summaries"],
            "study": shift["study"],
        },
    }


def _write_study(tmp_path: Path, document: dict) -> dict:
    paths = {}
    for name in ("main", "shift"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(document[name]), encoding="utf-8")
        paths[name] = path
    return load_results(paths["main"], paths["shift"])


def _price_row(cheap_tokens: int, strong_tokens: int) -> ScoredRow:
    price = TokenPrice(input_per_million=1, output_per_million=0)
    costs = [
        price.cost(TokenCounts(prompt_tokens=count, completion_tokens=0))
        for count in (cheap_tokens, strong_tokens)
    ]
    return ScoredRow("row", 0.5, 0.5, 1.0, 1.0, *costs)


def test_dashboard_percent_uses_retained_ratios(tmp_path: Path) -> None:
    quality = ExactFloat(Fraction(7, 20000))
    regret = ExactFloat(Fraction(7, 200000))
    savings = ExactFloat(Fraction(7, 20000))
    exceedance = ExactFloat(Fraction(23, 80))
    fields = ("mean_quality", "mean_regret", "mean_savings_vs_strong")

    def baseline(policy: str) -> dict:
        routed = policy == "cheap-only"
        return exact_record(
            {
                "policy": policy,
                "training_seed": 0,
                "mean_quality": quality if routed else 1.0,
                "mean_regret": regret if routed else 0.0,
                "mean_cost_usd": 1.0,
                "mean_savings_vs_strong": savings if routed else 0.0,
            },
            *fields,
        )

    summary = exact_record(
        {
            "policy": "CRC",
            "calibration_size": 1,
            "epsilon": 0.05,
            "non_rejections": 1,
            "cell_count": 1,
            "fraction_exceeding_epsilon": exceedance,
            "mean_quality": quality,
            "mean_regret": regret,
            "mean_cost_usd": 1.0,
            "mean_savings_vs_strong": savings,
        },
        *fields,
        "fraction_exceeding_epsilon",
    )
    assert summary["mean_quality_exact"] == "7/20000"
    assert summary["mean_regret_exact"] == "7/200000"
    assert summary["fraction_exceeding_epsilon_exact"] == "23/80"
    observation = {**policy_metrics([_price_row(19993, 20000)], [1.0]), "threshold": 0.0}
    shift_row = arm_summary(
        [observation, observation],
        direction="short-to-long",
        arm="shifted",
        epsilon=0.05,
        confidence=0.95,
        family=1,
    )
    assert exact_fraction(shift_row["mean_savings_vs_strong"]) == Fraction(7, 20000)
    shift_result = {
        "study": {"repeats": 2, "seed": 0, "calibration_size": 1, "test_size": 1},
        "sizes": {"train": 1, "short": 1, "long": 1},
        "training_median_question_characters": 10,
        "summaries": [shift_row],
        "domain_diagnostics": {
            "short": {"mean_question_characters": 10.0, "regret": 0.0, "quality": 1.0}
        },
        "inference": "local check",
        "risk_ci_family_size": 1,
        "dataset_manifest": {
            "models": {"cheap": "cheap"},
            "prompt_template": "prompt",
            "generation": {},
            "token_counts": "estimated",
        },
        "pricing": {"description": "fixture"},
        "limitations": [],
    }
    report_line = next(
        line for line in render_shift(shift_result).splitlines() if line.startswith("| short")
    )
    assert report_line.endswith("0.04% |")
    data = _write_study(
        tmp_path,
        _study_document(
            [baseline("cheap-only"), baseline("strong-only")],
            [summary],
            {"test_size": 1, "summaries": [shift_row], "study": shift_result["study"]},
        ),
    )
    cheap = next(row for row in data["baselines"] if row["policy"] == "cheap-only")
    strong = next(row for row in data["baselines"] if row["policy"] == "strong-only")
    point = data["operating_points"][0]
    shift = data["shift"][0]
    assert cheap["quality_exact"] == point["quality_exact"] == cheap["savings_exact"] == "7/20000"
    assert cheap["regret_exact"] == point["regret_exact"] == "7/200000"
    assert point["fraction_exceeding_epsilon_exact"] == "23/80"
    assert shift["mean_savings_vs_strong_exact"] == "7/20000"
    for key in ("quality_exact", "regret_exact", "savings_exact", "mean_quality_exact"):
        assert key not in strong
    assert "mean_quality_exact" not in cheap
    assert "mean_regret_exact" not in point

    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    start = source.index("const percent =")
    end = source.index("const money")
    payload = {"cheap": cheap, "point": point, "shift": shift}
    program = source[start:end] + (
        "const payload = " + json.dumps(payload) + ";"
        "const {cheap, point, shift} = payload;"
        "const checks = ["
        '["0.04%", percent(cheap.quality, 2, cheap.quality_exact)],'
        '["0.04%", percent(point.quality, 2, point.quality_exact)],'
        '["0.004%", percent(cheap.regret, 3, cheap.regret_exact)],'
        '["0.004%", percent(point.regret, 3, point.regret_exact)],'
        '["28.8%", percent(point.fraction_exceeding_epsilon, 1,'
        " point.fraction_exceeding_epsilon_exact)],"
        '["0.04%", percent(shift.mean_savings_vs_strong, 2, shift.mean_savings_vs_strong_exact)],'
        '["0.03%", percent(cheap.quality)],'
        '["0.003%", percent(point.regret, 3)],'
        '["28.7%", percent(point.fraction_exceeding_epsilon, 1)],'
        '["0.03%", percent(shift.mean_savings_vs_strong)]'
        "];"
        "for (const [expected, actual] of checks) {"
        "  if (actual !== expected) { console.error(actual, expected); process.exit(1); }"
        "}"
    )
    completed = subprocess.run(["node", "-e", program], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    for call in (
        "percent(row.quality, 2, row.quality_exact)",
        "percent(row.regret, 3, row.regret_exact)",
        "percent(point.regret, 3, point.regret_exact)",
        "percent(point.fraction_exceeding_epsilon, 1, point.fraction_exceeding_epsilon_exact)",
        "percent(reverse.mean_savings_vs_strong, 2, reverse.mean_savings_vs_strong_exact)",
    ):
        assert call in source
    with TestClient(
        create_app(
            ROOT / "results/gsm8k-sensitivity/results.json",
            ROOT / "results/gsm8k-shift/results.json",
        )
    ) as client:
        body = client.get("/assets/app.js").text
    for call in (
        "percent(row.quality, 2, row.quality_exact)",
        "percent(point.fraction_exceeding_epsilon, 1, point.fraction_exceeding_epsilon_exact)",
        "percent(reverse.mean_savings_vs_strong, 2, reverse.mean_savings_vs_strong_exact)",
    ):
        assert call in body


def _cost_baselines(costs: tuple[Fraction, Fraction], *, exact: bool) -> list[dict]:
    rows = []
    for seed, cost in enumerate(costs):
        value: float = ExactFloat(cost) if exact else float(cost)
        cheap = {
            "policy": "cheap-only",
            "training_seed": seed,
            "mean_quality": 1.0,
            "mean_regret": 0.0,
            "mean_cost_usd": value,
            "mean_savings_vs_strong": 0.0,
        }
        rows.append(exact_record(cheap, "mean_cost_usd") if exact else cheap)
        rows.append(
            {
                "policy": "strong-only",
                "training_seed": seed,
                "mean_quality": 1.0,
                "mean_regret": 0.0,
                "mean_cost_usd": 1.0,
                "mean_savings_vs_strong": 0.0,
            }
        )
    return rows


def _operating_point() -> dict:
    return {
        "policy": "CRC",
        "calibration_size": 1,
        "epsilon": 0.05,
        "non_rejections": 1,
        "cell_count": 1,
        "fraction_exceeding_epsilon": 0.0,
        "mean_quality": 1.0,
        "mean_regret": 0.0,
        "mean_cost_usd": 1.0,
        "mean_savings_vs_strong": 0.0,
    }


@pytest.mark.parametrize(
    ("costs", "mean_cost"),
    [
        ((Fraction(1, 3), Fraction(2, 3)), Fraction(1, 2)),
        ((Fraction(1, 1_000_000), Fraction(15624, 1_000_000)), Fraction(1, 128)),
    ],
)
def test_cost_per_1000_rounds_binary64_exact_mean_once(
    tmp_path: Path, costs: tuple[Fraction, Fraction], mean_cost: Fraction
) -> None:
    expected = float(mean_cost / 9 * 1000)
    two_step = float(mean_cost) / 9 * 1000
    assert expected != two_step
    document = _study_document(
        _cost_baselines(costs, exact=True),
        [_operating_point()],
        {"test_size": 9, "summaries": [], "study": {}},
    )
    data = _write_study(tmp_path, document)
    cheap = next(row for row in data["baselines"] if row["policy"] == "cheap-only")
    strong = next(row for row in data["baselines"] if row["policy"] == "strong-only")
    assert cheap["cost_per_1000"] == expected
    assert strong["cost_per_1000"] == 1.0 / 9 * 1000
    legacy = _write_study(
        tmp_path,
        _study_document(
            _cost_baselines(costs, exact=False),
            [_operating_point()],
            {"test_size": 9, "summaries": [], "study": {}},
        ),
    )
    plain = next(row for row in legacy["baselines"] if row["policy"] == "cheap-only")
    assert plain["cost_per_1000"] == two_step
