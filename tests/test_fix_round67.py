"""Regressions for exact savings display, dashboard aggregates, and empty selection."""

import asyncio
import json
import subprocess
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_learned import learned as learned

from certiroute.calibration.artifact import (
    CalibrationArtifact,
    CalibrationRow,
    DataProvenance,
    build_artifact,
)
from certiroute.config import load_config
from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from certiroute.provenance import content_hash
from eval import multibench
from eval.exact_values import (
    ExactFloat,
    exact_fraction,
    exact_record,
    format_percent,
    restore_exact_fields,
)
from eval.fixtures import TokenCounts, TokenPrice, read_pricing
from eval.offline import compare, comparison_row
from eval.plot_portfolio import recorded_savings_percent
from eval.repeated import (
    ScoredRow,
    StudyConfig,
    evaluate_draw,
    mean_interval,
    policy_metrics,
    summarize,
)
from eval.repeated import (
    render_report as render_repeated,
)
from eval.sensitivity import (
    POLICIES,
    SensitivityConfig,
    aggregate,
    summarize_cell,
)
from eval.sensitivity import (
    render_report as render_sensitivity,
)
from eval.shift import arm_summary
from eval.shift import render_report as render_shift

ROOT = Path(__file__).resolve().parents[1]


def _price_row(cheap_tokens: int, strong_tokens: int) -> ScoredRow:
    price = TokenPrice(input_per_million=1, output_per_million=0)
    costs = [
        price.cost(TokenCounts(prompt_tokens=count, completion_tokens=0))
        for count in (cheap_tokens, strong_tokens)
    ]
    return ScoredRow("row", 0.5, 0.5, 1.0, 1.0, *costs)


def _repeated_shell(summaries: list[dict], comparisons: list[dict]) -> dict:
    return {
        "study": {"repeats": 2, "fixed_threshold": 0.5},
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


def _shift_shell(summary: dict) -> dict:
    return {
        "study": {"repeats": 2, "seed": 0, "calibration_size": 1, "test_size": 1},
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


def _rehash(fields: dict) -> dict:
    """Hash the coerced JSON view the artifact digest will recompute."""
    canonical = json.loads(json.dumps(fields))
    canonical["lambda_by_epsilon"] = {
        key: float(value) for key, value in canonical["lambda_by_epsilon"].items()
    }
    body = {key: value for key, value in canonical.items() if key != "calibration_id"}
    fields["calibration_id"] = "cal_" + content_hash(body)
    return fields


@pytest.mark.parametrize("source", ["live", "json", "legacy"])
def test_repeated_advantage_scales_zero_width_interval(source: str) -> None:
    row = _price_row(199993, 200000)
    cheap, strong = (policy_metrics([row], [p]) for p in (1.0, 0.0))
    diff = exact_fraction(cheap["savings_vs_strong"]) - exact_fraction(strong["savings_vs_strong"])
    assert diff == Fraction(7, 200000)
    result = _repeated_shell(
        [],
        [
            exact_record(
                {
                    "epsilon": 1.0,
                    "mean_savings_advantage": ExactFloat(diff),
                    "paired_ci_bonferroni": mean_interval([diff, diff]),
                },
                "mean_savings_advantage",
            )
        ],
    )
    if source != "live":
        result = json.loads(json.dumps(result))
    if source == "legacy":
        result["paired_comparisons"][0].pop("mean_savings_advantage_exact")
        assert "| 1.0 | 0.003 | [0.003, 0.003] |" in render_repeated(result).splitlines()
        return
    restored = restore_exact_fields(
        result["paired_comparisons"][0], "mean_savings_advantage", "paired_ci_bonferroni"
    )
    assert exact_fraction(restored["mean_savings_advantage"]) == diff
    assert "| 1.0 | 0.004 | [0.004, 0.004] |" in render_repeated(result).splitlines()


@pytest.mark.parametrize("source", ["live", "json", "legacy"])
def test_sensitivity_summary_scales_exact_savings(source: str) -> None:
    study = SensitivityConfig(
        training_seeds=[0], ranking_seeds=[0], calibration_sizes=[1], test_size=1, repeats=2
    )
    row = _price_row(19993, 20000)
    learned = policy_metrics([row], [1.0])
    assert exact_fraction(learned["savings_vs_strong"]) == Fraction(7, 20000)
    cells = [
        dict(
            summarize_cell([dict(learned, threshold=0.5)] * 2, 1.0, study, 3),
            training_seed=0,
            calibration_size=1,
            epsilon=1.0,
            policy=policy,
        )
        for policy in POLICIES
    ]
    pairs = [
        dict(
            calibration_size=1,
            epsilon=1.0,
            mean_savings_advantage=0.0,
            paired_ci_bonferroni=mean_interval([0.0, 0.0]),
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
        for row in result["summaries"]:
            row.pop("mean_savings_vs_strong_exact")
        assert " | 0.03% | " in render_sensitivity(result)
        assert " | 0.04% | " not in render_sensitivity(result)
        return
    report = render_sensitivity(result)
    assert report.count(" | 0.04% | ") == 3
    assert " | 0.03% | " not in report


@pytest.mark.parametrize("source", ["live", "json", "legacy"])
def test_repeated_savings_columns_scale_exact_ratios(source: str) -> None:
    row = _price_row(19993, 20000)
    cheap, strong = policy_metrics([row], [1.0]), policy_metrics([row], [0.0])
    assert exact_fraction(cheap["savings_vs_strong"]) == Fraction(7, 20000)
    policies = [
        {"policy": "cheap-only", **cheap},
        {"policy": "strong-only", **strong},
        {"policy": "CertiRoute", "epsilon": 1.0, **cheap},
        {"policy": "random-score-CRC", "epsilon": 1.0, **strong},
    ]
    summaries, comparisons = summarize(
        [{"policies": policies}, {"policies": policies}], [1.0], StudyConfig(repeats=2)
    )
    result = _repeated_shell(summaries, comparisons)
    if source != "live":
        result = json.loads(json.dumps(result))
    if source == "legacy":
        for row in result["summaries"]:
            row.pop("mean_savings_vs_strong_exact", None)
        report = render_repeated(result)
        assert "0.03%" in report
        assert "0.04%" not in report
        return
    report = render_repeated(result)
    matched = [
        line
        for line in report.splitlines()
        if line.startswith("| cheap-only ") or line.startswith("| CertiRoute ")
    ]
    assert len(matched) == 2
    assert any(line.startswith("| cheap-only ") and line.endswith("0.04% |") for line in matched)
    assert any("| 0.04% |" in line for line in matched if line.startswith("| CertiRoute "))
    assert "0.03%" not in report


def test_shift_estimated_savings_scales_exact_ratio() -> None:
    row = _price_row(19993, 20000)
    observation = {**policy_metrics([row], [1.0]), "threshold": 0.0}
    summary = arm_summary(
        [observation, observation],
        direction="long-to-short",
        arm="shifted",
        epsilon=0.05,
        confidence=0.95,
        family=1,
    )
    assert exact_fraction(summary["mean_savings_vs_strong"]) == Fraction(7, 20000)
    assert f"{float(summary['mean_savings_vs_strong']):.2%}" == "0.03%"
    for source in ("live", "json"):
        result = _shift_shell(summary)
        if source == "json":
            result = json.loads(json.dumps(result))
        line = next(line for line in render_shift(result).splitlines() if line.startswith("| long"))
        assert line.endswith("0.04% |")
        assert "0.03%" not in line


def test_multibench_report_scales_exact_savings(tmp_path, monkeypatch) -> None:
    price = TokenPrice(input_per_million=1, output_per_million=0)
    cheap_cost = price.cost(TokenCounts(prompt_tokens=19993, completion_tokens=0))
    strong_cost = price.cost(TokenCounts(prompt_tokens=20000, completion_tokens=0))
    loss = ScoredRow("loss", 0.2, 0.2, 0.0, 1.0, cheap_cost, strong_cost)
    zeros = [ScoredRow(f"z{i}", 0.5, 0.5, 1.0, 1.0, cheap_cost, strong_cost) for i in range(18)]
    test = ScoredRow("test", 0.5, 0.5, 1.0, 1.0, cheap_cost, strong_cost)
    study = StudyConfig(repeats=2)
    policies = evaluate_draw([loss, *zeros], [test], multibench.EPSILONS, study, per_request=True)
    routed = next(p for p in policies if p["policy"] == "CertiRoute" and p["epsilon"] == 0.05)
    assert exact_fraction(routed["savings_vs_strong"]) == Fraction(7, 20000)
    draws = [dict(repeat=i, policies=policies) for i in range(2)]

    def run_task(name, *_args):
        summaries, _ = summarize(draws, multibench.EPSILONS, study)
        return dict(task=name, summaries=summaries, draws=draws)

    monkeypatch.setattr(multibench, "run_task", run_task)
    out = tmp_path / "multi"
    multibench.run(tmp_path, out, repeats=2)
    rows = [
        line
        for line in (out / "REPORT.md").read_text().splitlines()
        if "| cheap-only |" in line or "| CertiRoute |" in line
    ]
    assert len(rows) == 8
    assert all("19.993" in line and line.endswith("0.04% |") for line in rows)
    assert "0.03%" not in (out / "REPORT.md").read_text()


def test_offline_compare_scales_exact_savings(learned) -> None:
    config, config_path, splits, _, _ = learned
    row = splits["test"][0].model_copy(
        update={
            "cheap_usage": TokenCounts(prompt_tokens=19993, completion_tokens=0),
            "strong_usage": TokenCounts(prompt_tokens=20000, completion_tokens=0),
        }
    )
    pricing = read_pricing(Path("configs/pricing.fixture.yaml"), config)
    price = TokenPrice(input_per_million=1, output_per_million=0)
    pricing = pricing.model_copy(update={"models": {model: price for model in pricing.models}})
    summaries, _ = asyncio.run(compare([row], config, config_path, pricing))
    cheap = summaries[0]
    assert cheap["policy"] == "cheap-only"
    assert exact_fraction(cheap["savings_vs_strong"]) == Fraction(7, 20000)
    assert f"{float(cheap['savings_vs_strong']):.2%}" == "0.03%"
    assert format_percent(cheap["savings_vs_strong"]) == "0.04%"
    assert comparison_row(cheap).endswith("0.04% | 0.00% |")


def test_recorded_savings_percent_scales_exact_costs() -> None:
    cert = ExactFloat(Fraction(19993, 1_000_000))
    strong = ExactFloat(Fraction(20000, 1_000_000))
    assert recorded_savings_percent(cert, strong) == float(100 * (1 - Fraction(19993, 20000)))
    assert f"{recorded_savings_percent(cert, strong):.2f}%" == "0.04%"
    published = (0.06582315, 0.0783208)
    assert f"{recorded_savings_percent(*published):.2f}%" == "15.96%"


def test_portfolio_subtitle_scales_exact_costs(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-config"))
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    from eval.plot_portfolio import render

    cert = ExactFloat(Fraction(19993, 1_000_000))
    strong = ExactFloat(Fraction(20000, 1_000_000))
    published = (0.06582315, 0.0783208)
    captured: list[str] = []
    original = Figure.text

    def capture(self, x, y, text, *args, **kwargs):
        captured.append(text)
        return original(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(Figure, "text", capture)

    def write_tree(root: Path, cert_cost: float, strong_cost: float, exact: bool) -> None:
        def summary(cost: float, sidecar: str | None) -> dict:
            payload = {"quality": 0.8, "cost_usd": cost, "regret": 0.06}
            if sidecar is not None:
                payload["cost_usd_exact"] = sidecar
            return payload

        live = {
            "cheap-only": summary(cert_cost, "19993/1000000" if exact else None),
            "strong-only": summary(strong_cost, "20000/1000000" if exact else None),
            "CertiRoute": summary(cert_cost, "19993/1000000" if exact else None),
        }
        drift = {
            "summaries": [
                {
                    "direction": "long-to-short",
                    "before": {"mean_regret": 0.2},
                    "recalibrated": {"mean_regret": 0.04},
                },
                {
                    "direction": "short-to-long",
                    "before": {"mean_regret": 0.1},
                    "recalibrated": {"mean_regret": 0.03},
                },
            ]
        }
        for folder, payload in (
            ("live-gsm8k-v1", {"summaries": live}),
            ("multibench-v1", {}),
            ("drift-v1", drift),
        ):
            path = root / folder
            path.mkdir(parents=True)
            (path / "results.json").write_text(json.dumps(payload), encoding="utf-8")

    with matplotlib.rc_context():
        write_tree(tmp_path / "exact", float(cert), float(strong), True)
        render(tmp_path / "exact", tmp_path / "exact-out")
        assert any("0.04% recorded cost savings" in text for text in captured)
        captured.clear()
        write_tree(tmp_path / "published", published[0], published[1], False)
        render(tmp_path / "published", tmp_path / "published-out")
        assert any("15.96% recorded cost savings" in text for text in captured)


def _study_document(baselines: list[dict], summaries: list[dict]) -> dict:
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
                "training_seeds": [0, 1],
                "test_size": 1,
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
            "summaries": [],
            "study": {},
        },
    }


def test_dashboard_averages_exact_regret_and_scales_cost(tmp_path) -> None:
    cost = ExactFloat(Fraction(9, 2_000_000))
    savings = ExactFloat(Fraction(7, 20000))
    fields = ("mean_regret", "mean_cost_usd", "mean_savings_vs_strong")

    def baseline(seed: int, policy: str, regret: float, saved: float) -> dict:
        return exact_record(
            {
                "policy": policy,
                "training_seed": seed,
                "mean_quality": 1.0,
                "mean_regret": regret,
                "mean_cost_usd": cost,
                "mean_savings_vs_strong": saved,
            },
            *fields,
        )

    baselines = [
        baseline(0, "cheap-only", ExactFloat(Fraction(2, 3)), savings),
        baseline(1, "cheap-only", ExactFloat(Fraction(1)), savings),
        baseline(0, "strong-only", 0.0, 0.0),
        baseline(1, "strong-only", 0.0, 0.0),
    ]
    summaries = [
        exact_record(
            {
                "policy": "CRC",
                "calibration_size": 1,
                "epsilon": 0.05,
                "non_rejections": 1,
                "cell_count": 1,
                "fraction_exceeding_epsilon": 0.0,
                "mean_quality": 1.0,
                "mean_regret": 0.0,
                "mean_cost_usd": cost,
                "mean_savings_vs_strong": savings,
            },
            "mean_cost_usd",
            "mean_savings_vs_strong",
        )
    ]
    documents = _study_document(baselines, summaries)
    paths = {}
    for name, payload in documents.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = path
    data = load_results(paths["main"], paths["shift"])
    cheap = next(row for row in data["baselines"] if row["policy"] == "cheap-only")
    strong = next(row for row in data["baselines"] if row["policy"] == "strong-only")
    point = data["operating_points"][0]
    assert cheap["regret"] == float(Fraction(5, 6))
    assert cheap["cost_per_1000"] == point["cost_per_1000"] == 0.0045
    assert cheap["cost_per_1000"] == float(Fraction(9, 2_000_000) * 1000)
    assert cheap["savings"] == point["savings"] == float(Fraction(7, 20000))
    assert cheap["savings_exact"] == point["savings_exact"] == "7/20000"
    assert "savings_exact" not in strong
    assert data["shift"] == []
    assert data["shift_study"] == {}


def test_dashboard_percent_uses_saved_exact_text() -> None:
    app_js = ROOT / "src/certiroute/dashboard/static/app.js"
    source = app_js.read_text(encoding="utf-8")
    start = source.index("const percent =")
    end = source.index("const money")
    program = source[start:end] + (
        "const checks = ["
        '["0.04%", percent(0.00035, 2, "7/20000")],'
        '["0.03%", percent(0.00035)],'
        '["0.03%", percent(0.00035, 2)],'
        '["-0.04%", percent(0.00035, 2, "-7/20000")],'
        '["0.03%", percent(0.00035, 2, "9007199254740993/1")]'
        "];"
        "for (const [expected, actual] of checks) {"
        "  if (actual !== expected) { console.error(actual, expected); process.exit(1); }"
        "}"
    )
    completed = subprocess.run(["node", "-e", program], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "percent(point.savings, 2, point.savings_exact)" in source
    main = ROOT / "results/gsm8k-sensitivity/results.json"
    shift = ROOT / "results/gsm8k-shift/results.json"
    with TestClient(create_app(main, shift)) as client:
        body = client.get("/assets/app.js").text
    assert "percent(point.savings, 2, point.savings_exact)" in body


def _length_artifact() -> CalibrationArtifact:
    epsilon = 1 / 3
    config = load_config(Path("configs/offline.yaml"))
    config = config.model_copy(
        update={
            "router": config.router.model_copy(update={"kind": "length_v1", "length_scale": 1000}),
            "calibration": config.calibration.model_copy(
                update={"allowed_epsilons": [epsilon], "default_epsilon": epsilon}
            ),
        }
    )
    rows = [
        CalibrationRow(
            request={"messages": [{"role": "user", "content": char * 1000}]},
            q_cheap=0,
            q_strong=1,
        )
        for char in ("x", "y")
    ]
    return build_artifact(
        rows,
        config,
        DataProvenance(sources=["fixture"], sha256="a" * 64, collected_at=datetime.now(UTC)),
    )


def _validated(base: dict, n: int, epsilon: float, threshold: float) -> CalibrationArtifact:
    fields = json.loads(json.dumps(base))
    fields["n"] = n
    fields["lambda_by_epsilon"] = {str(epsilon): threshold}
    return CalibrationArtifact.model_validate(_rehash(fields))


def test_artifact_rejects_selective_threshold_when_empty_selection_is_infeasible() -> None:
    artifact = _length_artifact()
    epsilon = 1 / 3
    assert artifact.n == 2
    assert artifact.lambda_by_epsilon[str(epsilon)] == 1.0
    assert artifact.threshold(epsilon) == 1.0
    base = artifact.model_dump(mode="json")
    for stored in (1, 1.0):
        kept = _validated(base, 2, epsilon, stored)
        assert kept.threshold(epsilon) == 1.0
    with pytest.raises(ValueError, match="nontrivial threshold"):
        _validated(base, 2, epsilon, 0.0)

    infeasible = []
    for count in range(2, 402):
        true = Fraction(1, count)
        boundary = float(true)
        if not boundary < true:
            continue
        n = count - 1
        infeasible.append(n)
        with pytest.raises(ValueError, match="nontrivial threshold"):
            _validated(base, n, boundary, 0.0)
        assert _validated(base, n, boundary, 1.0).threshold(boundary) == 1.0
    assert infeasible[0] == 2
    assert 5 in infeasible
    assert len(infeasible) == 241

    above = float(Fraction(1, 5))
    assert _validated(base, 4, above, 0.5).threshold(above) == 0.5
    assert _validated(base, 3, 0.25, 0.5).threshold(0.25) == 0.5
    feasible = _validated(base, 120, 0.02, 0.0)
    assert feasible.n == 120
    assert feasible.threshold(0.02) == 0.0
