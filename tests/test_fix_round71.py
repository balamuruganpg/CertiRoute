"""Regressions for the dashboard cost-vs-strong caption and portfolio percent labels."""

import json
import subprocess
import sys
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from eval.exact_values import ExactFloat, exact_record, format_percent

ROOT = Path(__file__).resolve().parents[1]
CAPTION_EXPRESSION = "retained ? fixed(share, 1) : fixed(relative * 100, 1)"


def _baseline(policy: str, cost: float) -> dict:
    row = {
        "policy": policy,
        "training_seed": 0,
        "mean_quality": 1.0,
        "mean_regret": 0.0,
        "mean_cost_usd": cost,
        "mean_savings_vs_strong": 0.0,
    }
    return exact_record(row, "mean_cost_usd")


def _write_studies(tmp_path: Path, cheap: float, strong: float, point: float, test_size: int):
    manifest = {
        "dataset_sha256": "a" * 64,
        "models": {"cheap": "fixture-cheap", "strong": "fixture-strong"},
        "quality_metric": "exact_match",
        "prompt_template": "prompt",
        "selected_source_indices": [0],
    }
    pricing = {"as_of": "2020-01-01", "description": "fixture"}
    summary = exact_record(
        {
            "policy": "CRC",
            "calibration_size": 1,
            "epsilon": 0.05,
            "non_rejections": 1,
            "cell_count": 1,
            "fraction_exceeding_epsilon": 0.0,
            "mean_quality": 1.0,
            "mean_regret": 0.0,
            "mean_cost_usd": point,
            "mean_savings_vs_strong": 0.0,
        },
        "mean_cost_usd",
    )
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
        "baselines": [_baseline("cheap-only", cheap), _baseline("strong-only", strong)],
        "summaries": [summary],
    }
    shift = {
        "kind": "offline_within_gsm8k_length_shift",
        "dataset_manifest": manifest,
        "pricing": pricing,
        "summaries": [],
        "study": {"repeats": 1, "calibration_size": 1, "test_size": 1},
    }
    main_path = tmp_path / f"main-{test_size}.json"
    shift_path = tmp_path / f"shift-{test_size}.json"
    main_path.write_text(json.dumps(main), encoding="utf-8")
    shift_path.write_text(json.dumps(shift), encoding="utf-8")
    return main_path, shift_path


def _rows(payload: dict) -> tuple[dict, dict, dict]:
    cheap = next(row for row in payload["baselines"] if row["policy"] == "cheap-only")
    strong = next(row for row in payload["baselines"] if row["policy"] == "strong-only")
    return cheap, strong, payload["operating_points"][0]


def _captions(*rows: dict, strong_cost: float) -> list[dict[str, str]]:
    """Run the served `card` function in node and return each caption and bar width."""
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    start = source.index("const percent =")
    end = source.index("function render()")
    program = "\n".join(
        [
            "const document = { createElement() {",
            "  const nodes = {};",
            "  return { querySelector: s => (nodes[s] ??= { textContent: '', style: {} }) };",
            "} };",
            source[start:end],
            f"const rows = {json.dumps(list(rows))};",
            f"const strongCost = {json.dumps(strong_cost)};",
            "const out = rows.map(row => {",
            "  const element = card(row, 't', 'm', 'l', false, strongCost);",
            "  return { caption: element.querySelector('.cost-caption b').textContent,",
            "           width: element.querySelector('.cost-fill').style.width };",
            "});",
            "console.log(JSON.stringify(out));",
        ]
    )
    completed = subprocess.run(["node", "-e", program], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr or completed.stdout
    return json.loads(completed.stdout)


def test_dashboard_cost_caption_uses_retained_ratio(tmp_path: Path) -> None:
    cost = ExactFloat(Fraction(23, 80))
    cheap, strong, point = _rows(load_results(*_write_studies(tmp_path, cost, 1.0, cost, 1)))
    assert cheap["cost_per_1000"] == point["cost_per_1000"] == 287.5
    assert strong["cost_per_1000"] == 1000
    # The float quotient of the scaled costs is the review-71 mis-rounding.
    assert cheap["cost_per_1000"] / strong["cost_per_1000"] * 100 == 28.749999999999996
    assert cheap["cost_percent_of_strong"] == point["cost_percent_of_strong"] == 28.75
    assert strong["cost_percent_of_strong"] == 100.0
    assert format_percent(cost, 1) == "28.8%"
    captions = _captions(cheap, strong, point, strong_cost=strong["cost_per_1000"])
    assert [row["caption"] for row in captions] == ["28.8%", "100.0%", "28.8%"]
    assert [row["width"] for row in captions] == ["28.75%", "100%", "28.75%"]


def test_dashboard_cost_caption_ignores_test_size_scaling(tmp_path: Path) -> None:
    cost = ExactFloat(Fraction(1, 80))
    assert format_percent(cost, 1) == "1.2%"
    for test_size, cheap_scaled, strong_scaled in (
        (3, 4.166666666666667, 333.3333333333333),
        (1, 12.5, 1000.0),
    ):
        payload = load_results(*_write_studies(tmp_path, cost, 1.0, 1.0, test_size))
        cheap, strong, point = _rows(payload)
        assert cheap["cost_per_1000"] == cheap_scaled
        assert strong["cost_per_1000"] == strong_scaled
        assert cheap["cost_percent_of_strong"] == 1.25
        assert point["cost_percent_of_strong"] == 100.0
        captions = _captions(cheap, strong, point, strong_cost=strong["cost_per_1000"])
        assert [row["caption"] for row in captions] == ["1.2%", "100.0%", "100.0%"]
    assert 4.166666666666667 / 333.3333333333333 * 100 == 1.2500000000000002


def test_dashboard_cost_caption_without_sidecar_keeps_float_view(tmp_path: Path) -> None:
    # Without a sidecar the binary64 mean is the value, as format_percent treats it.
    cheap, strong, point = _rows(load_results(*_write_studies(tmp_path, 0.2875, 1.0, 0.2875, 1)))
    assert cheap["cost_percent_of_strong"] == point["cost_percent_of_strong"] == 28.749999999999996
    assert format_percent(0.2875, 1) == "28.7%"
    captions = _captions(cheap, strong, point, strong_cost=strong["cost_per_1000"])
    assert [row["caption"] for row in captions] == ["28.7%", "100.0%", "28.7%"]


def test_dashboard_cost_caption_zero_strong_cost_keeps_fallback(tmp_path: Path) -> None:
    paths = _write_studies(tmp_path, 1.0, 0.0, 0.0, 1)
    cheap, strong, point = _rows(load_results(*paths))
    assert cheap["cost_percent_of_strong"] is None
    assert strong["cost_percent_of_strong"] is None
    assert point["cost_percent_of_strong"] is None
    captions = _captions(cheap, strong, point, strong_cost=strong["cost_per_1000"])
    assert [row["caption"] for row in captions] == ["Infinity%", "NaN%", "NaN%"]
    with TestClient(create_app(*paths)) as client:
        response = client.get("/api/results")
        assert response.status_code == 200
        assert response.json()["baselines"][0]["cost_percent_of_strong"] is None
        assert CAPTION_EXPRESSION in client.get("/assets/app.js").text


def test_published_dashboard_cost_caption_uses_loader_percent() -> None:
    main = ROOT / "results/gsm8k-sensitivity/results.json"
    shift = ROOT / "results/gsm8k-shift/results.json"
    payload = load_results(main, shift)
    rows = [*payload["baselines"], *payload["operating_points"]]
    assert all(isinstance(row["cost_percent_of_strong"], float) for row in rows)
    source = (ROOT / "src/certiroute/dashboard/static/app.js").read_text(encoding="utf-8")
    assert CAPTION_EXPRESSION in source
    with TestClient(create_app(main, shift)) as client:
        assert CAPTION_EXPRESSION in client.get("/assets/app.js").text


class _Recorder:
    """Stand-in for matplotlib figures and axes that records text calls."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def text(self, _x: float, _y: float, value: str, *_args: Any, **_kwargs: Any) -> None:
        self.texts.append(value)

    def __getattr__(self, _name: str):
        return lambda *_args, **_kwargs: None


def _stub_matplotlib(monkeypatch) -> tuple[list[str], list[str]]:
    figure_texts: list[str] = []
    axes_texts: list[str] = []

    def subplots(_rows: int, columns: int, **_kwargs: Any):
        return _Recorder(figure_texts), [_Recorder(axes_texts) for _ in range(columns)]

    pyplot = types.ModuleType("matplotlib.pyplot")
    pyplot.rcParams = {}  # type: ignore[attr-defined]
    pyplot.subplots = subplots  # type: ignore[attr-defined]
    pyplot.close = lambda *_args: None  # type: ignore[attr-defined]
    package = types.ModuleType("matplotlib")
    package.use = lambda *_args: None  # type: ignore[attr-defined]
    package.pyplot = pyplot  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "matplotlib", package)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    return figure_texts, axes_texts


def _portfolio_tree(root: Path, exact: bool) -> None:
    def live_row(quality: Fraction, cost: Fraction, regret: Fraction) -> dict:
        row = {"quality": float(quality), "cost_usd": float(cost), "regret": float(regret)}
        if exact:
            for field, value in (("quality", quality), ("cost_usd", cost), ("regret", regret)):
                row[field + "_exact"] = str(value)
        return row

    def arm() -> dict:
        regret = Fraction(7, 200000)
        row: dict[str, Any] = {"mean_regret": float(regret)}
        if exact:
            row["mean_regret_exact"] = str(regret)
        return row

    small = Fraction(7, 20000)
    live = {
        "cheap-only": live_row(small, Fraction(19993, 1_000_000), small),
        "strong-only": live_row(Fraction(4, 5), Fraction(20000, 1_000_000), Fraction(3, 50)),
        "CertiRoute": live_row(small, Fraction(19993, 1_000_000), small),
    }
    drift = {
        "summaries": [
            {"direction": direction, "before": arm(), "recalibrated": arm()}
            for direction in ("long-to-short", "short-to-long")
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


def _render(tmp_path: Path, monkeypatch, exact: bool) -> tuple[list[str], list[str]]:
    from eval.plot_portfolio import render

    figure_texts, axes_texts = _stub_matplotlib(monkeypatch)
    root = tmp_path / ("exact" if exact else "legacy")
    _portfolio_tree(root, exact)
    render(root, tmp_path / f"{root.name}-out")
    return figure_texts, axes_texts


def test_portfolio_percent_labels_use_exact_sidecars(tmp_path: Path, monkeypatch) -> None:
    assert format_percent(ExactFloat(Fraction(7, 20000))) == "0.04%"
    assert format_percent(ExactFloat(Fraction(7, 200000)), 3) == "0.004%"
    figure_texts, axes_texts = _render(tmp_path, monkeypatch, exact=True)
    live_labels, drift_labels = axes_texts[:10], axes_texts[10:]
    # Per panel: cheap-only, strong-only, CertiRoute; then the regret target note.
    assert live_labels == [
        "0.04%",
        "80.00%",
        "0.04%",
        "$0.0200",
        "$0.0200",
        "$0.0200",
        "0.04%",
        "6.00%",
        "0.04%",
        "5% target",
    ]
    assert drift_labels == ["0.004%"] * 4
    assert "0.04% recorded cost savings; 0.04% regret exceeds the 5% target." in figure_texts
    assert not any("0.03%" in text or "0.003%" in text for text in figure_texts + axes_texts)


def test_portfolio_percent_labels_without_sidecars_keep_float_view(
    tmp_path: Path, monkeypatch
) -> None:
    figure_texts, axes_texts = _render(tmp_path, monkeypatch, exact=False)
    assert [axes_texts[i] for i in (0, 2, 6, 8)] == ["0.03%"] * 4
    assert axes_texts[10:] == ["0.003%"] * 4
    # Savings is computed from the binary64 costs, the round-67 published path.
    assert any(text.endswith("; 0.03% regret exceeds the 5% target.") for text in figure_texts)


@pytest.mark.parametrize("exact", [True, False])
def test_portfolio_render_with_matplotlib(tmp_path: Path, monkeypatch, exact: bool) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl-config"))
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from eval.plot_portfolio import render

    captured: list[str] = []
    originals = {cls: cls.text for cls in (Axes, Figure)}

    def capture(cls):
        def text(self, x, y, value, *args, **kwargs):
            captured.append(value)
            return originals[cls](self, x, y, value, *args, **kwargs)

        return text

    for cls in originals:
        monkeypatch.setattr(cls, "text", capture(cls))
    root = tmp_path / "tree"
    _portfolio_tree(root, exact)
    with matplotlib.rc_context():
        render(root, tmp_path / "out")
    expected = ("0.04%", "0.004%") if exact else ("0.03%", "0.003%")
    assert captured.count(expected[0]) == 4
    assert captured.count(expected[1]) == 4
    assert (tmp_path / "out" / "live-comparison.png").is_file()
    assert (tmp_path / "out" / "drift-recovery.png").is_file()
