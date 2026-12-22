"""Regressions for binary-exact dashboard percents and retained report ratios."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from eval import drift
from eval.exact_values import ExactFloat, exact_record, format_percent
from eval.repeated import ScoredRow, StudyConfig, summarize
from eval.repeated import render_report as render_repeated
from eval.shift import arm_summary
from eval.shift import render_report as render_shift

ROOT = Path(__file__).resolve().parents[1]
RETAINED_ROW = (
    "| CertiRoute | 0.5 | 0.28750 | [0.18770, 0.38730] | "
    "28.8% | 0.04% | 3.12% | 0.04% | True |"
)
LEGACY_STRONG_ROW = (
    "| CertiRoute | 0.5 | 0.28750 | [0.18770, 0.38730] | "
    "28.8% | 0.04% | 3.12% | 0.03% | True |"
)


def _summary_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _observation(regret: float, savings: float = 0.0) -> dict[str, float]:
    return {
        "regret": regret,
        "quality": 1.0,
        "cost_usd": 1.0,
        "savings_vs_strong": savings,
        "strong_fraction": 0.0,
        "threshold": 0.0,
    }


def _shift_result(summary: dict) -> dict:
    return {
        "study": {"repeats": 80, "seed": 0, "calibration_size": 1, "test_size": 1},
        "sizes": {"train": 1, "short": 1, "long": 1},
        "training_median_question_characters": 10,
        "summaries": [summary],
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


def _shift_line(result: dict) -> str:
    return next(line for line in render_shift(result).splitlines() if "| short-to-long |" in line)


def _dashboard_js(*checks: str) -> None:
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    start = source.index("const percent =")
    end = source.index("let data;")
    program = source[start:end] + "\n" + "\n".join(checks)
    completed = subprocess.run(["node", "-e", program], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_binary_exact_exceedance_stays_half_even_without_a_sidecar() -> None:
    regrets = [ExactFloat(1)] * 5 + [ExactFloat(0)] * 75
    summary = arm_summary(
        [_observation(regret) for regret in regrets],
        direction="short-to-long",
        arm="shifted",
        epsilon=0.5,
        confidence=0.95,
        family=1,
    )
    assert summary["fraction_exceeding_epsilon"] == 0.0625
    assert "fraction_exceeding_epsilon_exact" not in summary
    assert format_percent(summary["fraction_exceeding_epsilon"], 1) == "6.2%"
    saved = json.loads(json.dumps(_shift_result(summary)))
    assert "fraction_exceeding_epsilon_exact" not in saved["summaries"][0]
    assert _summary_cells(_shift_line(_shift_result(summary)))[-2] == "6.2%"
    assert _summary_cells(_shift_line(saved))[-2] == "6.2%"

    ratio = ExactFloat(Fraction(1, 32))
    savings = arm_summary(
        [_observation(0.0, ratio), _observation(0.0, ratio)],
        direction="short-to-long",
        arm="shifted",
        epsilon=0.5,
        confidence=0.95,
        family=1,
    )
    assert "mean_savings_vs_strong_exact" not in savings
    assert format_percent(savings["mean_savings_vs_strong"]) == "3.12%"
    assert _summary_cells(_shift_line(_shift_result(savings)))[-1] == "3.12%"
    assert format_percent(ExactFloat(Fraction(1, 64)), 3) == "1.562%"


def test_dashboard_percent_half_evens_binary_exact_ratios(tmp_path: Path) -> None:
    summary = exact_record(
        {
            "policy": "CRC",
            "calibration_size": 1,
            "epsilon": 0.05,
            "non_rejections": 1,
            "cell_count": 1,
            "fraction_exceeding_epsilon": ExactFloat(Fraction(5, 80)),
            "mean_quality": 1.0,
            "mean_regret": ExactFloat(Fraction(1, 64)),
            "mean_cost_usd": 1.0,
            "mean_savings_vs_strong": ExactFloat(Fraction(1, 32)),
        },
        "mean_quality",
        "mean_regret",
        "mean_cost_usd",
        "mean_savings_vs_strong",
        "fraction_exceeding_epsilon",
    )
    assert "fraction_exceeding_epsilon_exact" not in summary
    assert "mean_regret_exact" not in summary
    assert "mean_savings_vs_strong_exact" not in summary
    manifest = {
        "dataset_sha256": "a" * 64,
        "models": {"cheap": "fixture-cheap", "strong": "fixture-strong"},
        "quality_metric": "exact_match",
        "prompt_template": "prompt",
        "selected_source_indices": [0],
    }
    pricing = {"as_of": "2020-01-01", "description": "fixture"}
    baseline = {
        "training_seed": 0,
        "mean_quality": 1.0,
        "mean_regret": 0.0,
        "mean_cost_usd": 1.0,
        "mean_savings_vs_strong": 0.0,
    }
    main = {
        "kind": "offline_calibration_seed_sensitivity",
        "dataset_manifest": manifest,
        "pricing": pricing,
        "epsilons": [0.05],
        "study": {
            "training_seeds": [0],
            "test_size": 1,
            "calibration_sizes": [1],
            "repeats": 1,
        },
        "baselines": [
            {"policy": "cheap-only", **baseline},
            {"policy": "strong-only", **baseline},
        ],
        "summaries": [summary],
    }
    shift = {
        "kind": "offline_within_gsm8k_length_shift",
        "dataset_manifest": manifest,
        "pricing": pricing,
        "summaries": [],
        "study": {"repeats": 2, "calibration_size": 1, "test_size": 1},
    }
    main_path = tmp_path / "main.json"
    shift_path = tmp_path / "shift.json"
    main_path.write_text(json.dumps(main), encoding="utf-8")
    shift_path.write_text(json.dumps(shift), encoding="utf-8")
    point = load_results(main_path, shift_path)["operating_points"][0]
    assert point["fraction_exceeding_epsilon"] == 0.0625
    assert point["savings"] == 0.03125
    assert point["regret"] == 0.015625
    for key in (
        "fraction_exceeding_epsilon_exact",
        "savings_exact",
        "regret_exact",
        "quality_exact",
    ):
        assert key not in point
    assert format_percent(point["fraction_exceeding_epsilon"], 1) == "6.2%"
    assert format_percent(point["savings"]) == "3.12%"
    assert format_percent(point["regret"], 3) == "1.562%"
    _dashboard_js(
        "const point = " + json.dumps(point) + ";",
        "const checks = [",
        '["6.2%", percent(0.0625, 1)],',
        '["-6.2%", percent(-0.0625, 1)],',
        '["3.12%", percent(0.03125, 2)],',
        '["-3.12%", percent(-0.03125, 2)],',
        '["1.562%", percent(0.015625, 3)],',
        '["-1.562%", percent(-0.015625, 3)],',
        '["6.2%", percent(point.fraction_exceeding_epsilon, 1)],',
        '["3.12%", percent(point.savings, 2)],',
        '["1.562%", percent(point.regret, 3)],',
        '["0.03%", percent(0.00035)],',
        '["0.04%", percent(0.00035, 2, "7/20000")],',
        '["0.003%", percent(0.000035, 3)],',
        '["0.004%", percent(0.000035, 3, "7/200000")],',
        '["28.7%", percent(0.2875, 1)],',
        '["28.8%", percent(0.2875, 1, "23/80")]',
        "];",
        "for (const [expected, actual] of checks) {",
        "  if (actual !== expected) { console.error(actual, expected); process.exit(1); }",
        "}",
    )
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    assert "return `${fixed(100 * n, digits)}%`;" in source
    assert "(100 * n).toFixed" not in source
    with TestClient(create_app(main_path, shift_path)) as client:
        body = client.get("/assets/app.js").text
    assert "return `${fixed(100 * n, digits)}%`;" in body
    assert "(100 * n).toFixed" not in body


def _policy(regret: float, quality: float, strong: float, savings: float) -> dict:
    return {
        "policy": "CertiRoute",
        "epsilon": 0.5,
        "probability": None,
        "regret": regret,
        "quality": quality,
        "cost_usd": 1.0,
        "savings_vs_strong": savings,
        "strong_fraction": strong,
    }


def _repeated_result() -> dict:
    quality = ExactFloat(Fraction(7, 20000))
    strong = ExactFloat(Fraction(7, 20000))
    savings = ExactFloat(Fraction(1, 32))
    regrets = [ExactFloat(1)] * 23 + [ExactFloat(0)] * 57
    draws = []
    for regret in regrets:
        learned = _policy(regret, quality, strong, savings)
        baseline = dict(learned, policy="random-score-CRC")
        draws.append({"policies": [learned, baseline]})
    summaries, comparisons = summarize(draws, [0.5], StudyConfig(repeats=len(draws)))
    cert = next(row for row in summaries if row["policy"] == "CertiRoute")
    assert cert["mean_strong_fraction_exact"] == "7/20000"
    assert format_percent(cert["mean_strong_fraction"]) == "0.04%"
    return {
        "study": {"repeats": len(draws), "fixed_threshold": 0.5},
        "sizes": {"train": 1, "calibration": 1, "test": 1},
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "inference": "local check",
        "gateway_check": "local check",
        "dataset_manifest": {
            "models": {"cheap": "cheap", "strong": "strong"},
            "prompt_template": "prompt",
            "generation": {},
        },
        "pricing": {"description": "fixture", "source": "fixture"},
        "limitations": [],
    }


def _cert_line(result: dict) -> str:
    return next(
        line for line in render_repeated(result).splitlines() if line.startswith("| CertiRoute |")
    )


def test_repeated_strong_fraction_uses_retained_ratio() -> None:
    result = _repeated_result()
    assert _cert_line(result) == RETAINED_ROW
    saved = json.loads(json.dumps(result))
    assert _cert_line(saved) == RETAINED_ROW
    for row in saved["summaries"]:
        row.pop("mean_strong_fraction_exact")
    assert _cert_line(saved) == LEGACY_STRONG_ROW


def _drift_source(path: Path) -> None:
    path.mkdir()
    rows = [ScoredRow(str(i), 0.5, 0.5, 1.0, 1.0, 1.0, 2.0).to_record() for i in range(600)]
    (path / "pool-scores.json").write_text(json.dumps(rows), encoding="utf-8")
    (path / "split-manifest.json").write_text(
        json.dumps({"domain_indices": {"long": list(range(300)), "short": list(range(300, 600))}}),
        encoding="utf-8",
    )
    hashes = {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest()
        for name in ("pool-scores.json", "split-manifest.json")
    }
    (path / "results.json").write_text(json.dumps({"hashes": hashes}), encoding="utf-8")


def test_drift_regret_percent_uses_retained_mean(tmp_path: Path, monkeypatch) -> None:
    def retained_metrics(*_args, **_kwargs) -> dict[str, ExactFloat]:
        return {
            "quality": ExactFloat(1),
            "regret": ExactFloat(Fraction(7, 200000)),
            "cost_usd": ExactFloat(1),
            "savings_vs_strong": ExactFloat(0),
            "strong_fraction": ExactFloat(0),
        }

    monkeypatch.setattr(drift, "policy_metrics", retained_metrics)
    source = tmp_path / "source"
    _drift_source(source)
    out = tmp_path / "drift"
    result = drift.run(source, out, repeats=2)
    for summary in result["summaries"]:
        for arm in drift.ARMS:
            assert summary[arm]["mean_regret_exact"] == "7/200000"
            assert format_percent(summary[arm]["mean_regret"], 3) == "0.004%"
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert report == drift.render_report(result)
    assert report.count("0.004%") == 4
    assert "0.003%" not in report
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert drift.render_report(saved) == report
    for summary in saved["summaries"]:
        for arm in drift.ARMS:
            summary[arm].pop("mean_regret_exact")
    legacy = drift.render_report(saved)
    assert legacy.count("0.003%") == 4
    assert "0.004%" not in legacy
