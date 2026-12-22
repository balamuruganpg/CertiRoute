"""Regressions for retained percent text, half-even dashboard rounding, and long ratios."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from eval.exact_values import (
    ExactFloat,
    exact_fraction,
    exact_record,
    exact_text,
    format_percent,
    restore_exact_fields,
)
from eval.multibench import EPSILONS
from eval.repeated import StudyConfig, summarize
from eval.repeated import render_report as render_repeated
from eval.shift import arm_summary
from eval.shift import render_report as render_shift

ROOT = Path(__file__).resolve().parents[1]


def _observation(regret: float) -> dict[str, float]:
    return {
        "regret": regret,
        "quality": 1.0,
        "cost_usd": 1.0,
        "savings_vs_strong": 0.0,
        "strong_fraction": 0.0,
        "threshold": 0.0,
    }


def _shift_result(summary: dict, diagnostics: dict | None = None) -> dict:
    return {
        "study": {"repeats": 2, "seed": 0, "calibration_size": 1, "test_size": 1},
        "sizes": {"train": 1, "short": 1, "long": 1},
        "training_median_question_characters": 10,
        "summaries": [summary],
        "domain_diagnostics": diagnostics
        or {"short": {"mean_question_characters": 10.0, "regret": 0.0, "quality": 1.0}},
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


def _summary_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _exceedance_summary(ones: int, zeros: int) -> dict:
    regrets = [ExactFloat(1)] * ones + [ExactFloat(0)] * zeros
    return arm_summary(
        [_observation(regret) for regret in regrets],
        direction="short-to-long",
        arm="shifted",
        epsilon=0.5,
        confidence=0.95,
        family=1,
    )


def _shift_line(result: dict) -> str:
    return next(line for line in render_shift(result).splitlines() if "| short-to-long |" in line)


def test_shift_exceedance_percent_uses_retained_ratio() -> None:
    cases = ((23, 57, "23/80", "28.8%", "28.7%"), (7, 1993, "7/2000", "0.3%", "0.4%"))
    for ones, zeros, sidecar, expected, legacy in cases:
        summary = _exceedance_summary(ones, zeros)
        assert summary["fraction_exceeding_epsilon_exact"] == sidecar
        assert format_percent(summary["fraction_exceeding_epsilon"], 1) == expected
        live = _shift_line(_shift_result(summary))
        saved = json.loads(json.dumps(_shift_result(summary)))
        assert _summary_cells(live)[-2] == _summary_cells(_shift_line(saved))[-2] == expected
        saved["summaries"][0].pop("fraction_exceeding_epsilon_exact")
        assert _summary_cells(_shift_line(saved))[-2] == legacy


def test_shift_domain_quality_percent_uses_retained_ratio() -> None:
    quality = ExactFloat(Fraction(7, 20000))
    diagnostics = {
        "short": exact_record(
            {"mean_question_characters": 10.0, "regret": 0.0, "quality": quality},
            "quality",
        )
    }
    assert diagnostics["short"]["quality_exact"] == "7/20000"
    summary = _exceedance_summary(0, 2)
    result = _shift_result(summary, diagnostics)

    def domain_line(payload: dict) -> str:
        return next(
            line for line in render_shift(payload).splitlines() if line.startswith("| short |")
        )

    assert domain_line(result).endswith("0.04% |")
    assert domain_line(json.loads(json.dumps(result))).endswith("0.04% |")
    legacy = json.loads(json.dumps(result))
    legacy["domain_diagnostics"]["short"].pop("quality_exact")
    assert domain_line(legacy).endswith("0.03% |")


def _policy(policy: str, epsilon: float | None, regret: float, quality: float) -> dict:
    return {
        "policy": policy,
        "epsilon": epsilon,
        "probability": None,
        "regret": regret,
        "quality": quality,
        "cost_usd": 1.0,
        "savings_vs_strong": 0.0,
        "strong_fraction": 0.0,
    }


def _repeated_result() -> dict:
    quality = ExactFloat(Fraction(7, 20000))
    regrets = [ExactFloat(1)] * 23 + [ExactFloat(0)] * 57
    draws = []
    for regret in regrets:
        draws.append(
            {
                "policies": [
                    _policy("CertiRoute", 0.5, regret, quality),
                    _policy("random-score-CRC", 0.5, regret, quality),
                    _policy("cheap-only", None, regret, quality),
                ]
            }
        )
    summaries, comparisons = summarize(draws, [0.5], StudyConfig(repeats=len(draws)))
    cert = next(row for row in summaries if row["policy"] == "CertiRoute")
    assert cert["fraction_exceeding_epsilon_exact"]["0.5"] == "23/80"
    assert cert["mean_quality_exact"] == "7/20000"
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


def _cert_cells(result: dict) -> list[str]:
    line = next(
        line for line in render_repeated(result).splitlines() if line.startswith("| CertiRoute |")
    )
    return _summary_cells(line)


def test_repeated_percent_text_uses_retained_ratios() -> None:
    result = _repeated_result()
    assert _cert_cells(result)[4:6] == ["28.8%", "0.04%"]
    saved = json.loads(json.dumps(result))
    assert _cert_cells(saved)[4:6] == ["28.8%", "0.04%"]
    for row in saved["summaries"]:
        row.pop("fraction_exceeding_epsilon_exact", None)
        row.pop("mean_quality_exact", None)
    assert _cert_cells(saved)[4:6] == ["28.7%", "0.03%"]


def test_multibench_percent_text_uses_retained_ratios(tmp_path, monkeypatch) -> None:
    from eval import multibench

    quality = ExactFloat(Fraction(7, 20000))
    regret = ExactFloat(Fraction(7, 200000))
    policies = [
        _policy("cheap-only", None, regret, quality),
        _policy("strong-only", None, regret, quality),
    ]
    for epsilon in EPSILONS:
        policies.append(_policy("CertiRoute", epsilon, regret, quality))
        policies.append(_policy("random-score-CRC", epsilon, regret, quality))
    for row in policies:
        row["cost_usd"] = ExactFloat(1)
    draws = [{"policies": policies}, {"policies": policies}]
    summaries, _ = summarize(draws, EPSILONS, StudyConfig(repeats=2))
    cert = next(
        row for row in summaries if row["policy"] == "CertiRoute" and row["epsilon"] == 0.05
    )
    assert format_percent(cert["mean_quality"]) == "0.04%"
    assert format_percent(cert["mean_regret"], 3) == "0.004%"

    def run_task(name, *_args):
        return {"task": name, "summaries": summaries, "draws": draws}

    monkeypatch.setattr(multibench, "run_task", run_task)
    out = tmp_path / "multi"
    multibench.run(tmp_path, out, repeats=2)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "0.04% | 0.004%" in report
    assert "0.03% | 0.003%" not in report


def _manifest() -> dict:
    return {
        "dataset_sha256": "a" * 64,
        "models": {"cheap": "fixture-cheap", "strong": "fixture-strong"},
        "quality_metric": "exact_match",
        "prompt_template": "prompt",
        "selected_source_indices": [0],
    }


def _load(tmp_path: Path, baselines: list[dict], shift_rows: list[dict], test_size: int) -> dict:
    pricing = {"as_of": "2020-01-01", "description": "fixture"}
    manifest = _manifest()
    main = {
        "kind": "offline_calibration_seed_sensitivity",
        "dataset_manifest": manifest,
        "pricing": pricing,
        "epsilons": [0.05],
        "study": {
            "training_seeds": [0],
            "test_size": test_size,
            "calibration_sizes": [1],
            "repeats": 1,
        },
        "baselines": baselines,
        "summaries": [
            {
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
        ],
    }
    shift = {
        "kind": "offline_within_gsm8k_length_shift",
        "dataset_manifest": manifest,
        "pricing": pricing,
        "summaries": shift_rows,
        "study": {"repeats": 2, "calibration_size": 1, "test_size": test_size},
    }
    paths = {}
    for name, payload in (("main", main), ("shift", shift)):
        path = tmp_path / f"{name}-{test_size}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = path
    return load_results(paths["main"], paths["shift"])


def _baseline(policy: str, **fields: float) -> dict:
    row = {
        "policy": policy,
        "training_seed": 0,
        "mean_quality": 1.0,
        "mean_regret": 0.0,
        "mean_cost_usd": 1.0,
        "mean_savings_vs_strong": 0.0,
    }
    row.update(fields)
    return row


def _dashboard_js(*checks: str) -> None:
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    start = source.index("const percent =")
    end = source.index("let data;")
    program = source[start:end] + "\n" + "\n".join(checks)
    completed = subprocess.run(["node", "-e", program], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_dashboard_shift_regret_uses_exact_sidecar(tmp_path: Path) -> None:
    regret = ExactFloat(Fraction(7, 200000))
    summary = arm_summary(
        [_observation(regret), _observation(regret)],
        direction="short-to-long",
        arm="shifted",
        epsilon=0.05,
        confidence=0.95,
        family=1,
    )
    assert summary["mean_regret_exact"] == "7/200000"
    data = _load(
        tmp_path,
        [_baseline("cheap-only"), _baseline("strong-only")],
        [summary],
        1,
    )
    shift = data["shift"][0]
    assert shift["mean_regret"] == 3.5e-05
    assert shift["mean_regret_exact"] == "7/200000"
    _dashboard_js(
        "const shift = " + json.dumps(shift) + ";",
        'if (percent(shift.mean_regret, 3, shift.mean_regret_exact) !== "0.004%") process.exit(1);',
        'if (percent(shift.mean_regret, 3) !== "0.003%") process.exit(1);',
    )
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    for call in (
        "percent(before.mean_regret, 3, before.mean_regret_exact)",
        "percent(after.mean_regret, 3, after.mean_regret_exact)",
        "percent(reverse.mean_regret, 3, reverse.mean_regret_exact)",
    ):
        assert call in source


def test_dashboard_exact_percent_rounds_half_even() -> None:
    ratio = float(Fraction(113, 400))
    _dashboard_js(
        f"const ratio = {ratio!r};",
        'const checks = [["28.2%", percent(ratio, 1, "113/400")], ["28.2%", percent(ratio, 1)],',
        '["1.2%", percent(ratio, 1, "1/80")], ["0.12%", percent(ratio, 2, "1/800")]];',
        "for (const [expected, actual] of checks) {",
        "  if (actual !== expected) { console.error(actual, expected); process.exit(1); }",
        "}",
    )


def test_dashboard_cost_text_rounds_half_even(tmp_path: Path) -> None:
    cheap = exact_record(
        _baseline("cheap-only", mean_cost_usd=ExactFloat(Fraction(1, 80))),
        "mean_cost_usd",
    )
    strong = _baseline("strong-only", mean_cost_usd=1.0)
    ratio = _load(tmp_path, [cheap, strong], [], 1)
    cheap_row = next(row for row in ratio["baselines"] if row["policy"] == "cheap-only")
    strong_row = next(row for row in ratio["baselines"] if row["policy"] == "strong-only")
    assert cheap_row["cost_per_1000"] == 12.5
    assert strong_row["cost_per_1000"] == 1000

    small = exact_record(
        _baseline("cheap-only", mean_cost_usd=ExactFloat(Fraction(1, 1000))),
        "mean_cost_usd",
    )
    money_rows = _load(tmp_path, [small, strong], [], 8)
    small_row = next(row for row in money_rows["baselines"] if row["policy"] == "cheap-only")
    assert small_row["cost_per_1000"] == 0.125
    _dashboard_js(
        "const cheap = " + json.dumps(cheap_row["cost_per_1000"]) + ";",
        "const strong = " + json.dumps(strong_row["cost_per_1000"]) + ";",
        "const small = " + json.dumps(small_row["cost_per_1000"]) + ";",
        'if (`${fixed(cheap / strong * 100, 1)}%` !== "1.2%") process.exit(1);',
        'if (money(small) !== "$0.12") process.exit(1);',
        'if (`$${small.toFixed(2)}` === "$0.12") process.exit(1);',
    )
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    assert "fixed(relative * 100, 1)" in source
    assert "fixed(n, 2)" in source
    with TestClient(
        create_app(
            ROOT / "results/gsm8k-sensitivity/results.json",
            ROOT / "results/gsm8k-shift/results.json",
        )
    ) as client:
        assert "fixed(relative * 100, 1)" in client.get("/assets/app.js").text


def test_dashboard_exact_text_accepts_long_ratio(tmp_path: Path) -> None:
    huge = Fraction(10**5000, 10**5000 + 1)
    recorded = exact_record(
        {
            "mean_quality": ExactFloat(huge),
            "mean_regret": 0.0,
            "mean_cost_usd": 1.0,
            "mean_savings_vs_strong": 0.0,
        },
        "mean_quality",
    )
    sidecar = recorded["mean_quality_exact"]
    assert isinstance(sidecar, str)
    assert len(sidecar) == 10003
    assert sidecar == exact_text(ExactFloat(huge))
    restored = restore_exact_fields(json.loads(json.dumps(recorded)), "mean_quality")
    assert exact_fraction(restored["mean_quality"]) == huge
    cheap = {
        "policy": "cheap-only",
        "training_seed": 0,
        "mean_regret": 0.0,
        "mean_cost_usd": 1.0,
        "mean_savings_vs_strong": 0.0,
        **recorded,
    }
    data = _load(tmp_path, [cheap, _baseline("strong-only")], [], 1)
    loaded = next(row for row in data["baselines"] if row["policy"] == "cheap-only")
    strong = next(row for row in data["baselines"] if row["policy"] == "strong-only")
    assert loaded["quality_exact"] == sidecar
    assert "quality_exact" not in strong
