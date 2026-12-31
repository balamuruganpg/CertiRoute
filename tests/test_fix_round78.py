"""Regressions for the Round 51 dashboard provenance findings (Grok reviews, 29 Dec 2026).

r4#9: non-integer `non_rejections` / `cell_count` were served. r7#7: `study.repeats`
`true`, `"1000"` or `-1` became the headline draw count. r7#8: any object with `len()`
became the example count. r7#9: boolean `pricing.as_of` and shift study sizes were
served. r8#12: a duplicated epsilon (or calibration size) collapsed in the completeness
set and was listed twice. Each now fails the load, and the API returns the documented
503. Synthetic mutations of the published snapshots only.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from certiroute.dashboard.app import create_app as create_dashboard
from certiroute.dashboard.data import load_results

ROOT = Path(__file__).resolve().parents[1] / "results"
MAIN = ROOT / "gsm8k-sensitivity/results.json"
SHIFT = ROOT / "gsm8k-shift/results.json"
MAIN_DATA: dict[str, Any] = json.loads(MAIN.read_text(encoding="utf-8"))
SHIFT_DATA: dict[str, Any] = json.loads(SHIFT.read_text(encoding="utf-8"))


def _write(tmp_path: Path, name: str, data: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _assert_503(main: Path, shift: Path) -> None:
    with pytest.raises(ValueError):
        load_results(main, shift)
    with TestClient(create_dashboard(main, shift)) as client:
        assert client.get("/api/results").status_code == 503


def _first_crc(main: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = next(r for r in main["summaries"] if r["policy"] == "CRC")
    return row


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("non_rejections", True),
        ("non_rejections", "3"),
        ("non_rejections", 1.5),
        ("non_rejections", 5.0),
        ("non_rejections", -1),
        ("non_rejections", None),
        ("cell_count", True),
        ("cell_count", "5"),
        ("cell_count", 0),
        ("cell_count", -5),
    ],
)
def test_r4_9_operating_point_counts_must_be_integers(
    field: str, value: object, tmp_path: Path
) -> None:
    main = copy.deepcopy(MAIN_DATA)
    _first_crc(main)[field] = value
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


def test_r4_9_more_non_rejections_than_cells_is_503(tmp_path: Path) -> None:
    main = copy.deepcopy(MAIN_DATA)
    row = _first_crc(main)
    row["non_rejections"] = row["cell_count"] + 1
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


@pytest.mark.parametrize("value", [True, "1000", -1, 0, 1000.0, None])
def test_r7_7_main_repeats_must_be_positive_integer(value: object, tmp_path: Path) -> None:
    main = copy.deepcopy(MAIN_DATA)
    main["study"]["repeats"] = value
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


@pytest.mark.parametrize(
    "value",
    [
        [1, 2, 3, 3],
        "1319",
        {"0": 1},
        [0, True],
        [0, 1.0],
        [0, -1],
        [],
        None,
    ],
)
def test_r7_8_selected_indices_must_be_unique_nonnegative_ints(
    value: object, tmp_path: Path
) -> None:
    main = copy.deepcopy(MAIN_DATA)
    main["dataset_manifest"]["selected_source_indices"] = value
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


@pytest.mark.parametrize("value", [True, 20240626, "2024-6-26", "20240626", "2024-02-30", ""])
def test_r7_9_pricing_as_of_must_be_iso_date(value: object, tmp_path: Path) -> None:
    main, shift = copy.deepcopy(MAIN_DATA), copy.deepcopy(SHIFT_DATA)
    main["pricing"]["as_of"] = value
    shift["pricing"]["as_of"] = value
    _assert_503(_write(tmp_path, "main.json", main), _write(tmp_path, "shift.json", shift))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("calibration_size", True),
        ("calibration_size", 0),
        ("calibration_size", "100"),
        ("test_size", True),
        ("test_size", -1),
        ("test_size", 100.0),
        ("repeats", True),
        ("repeats", 0),
        ("repeats", "1000"),
    ],
)
def test_r7_9_shift_study_sizes_must_be_positive_integers(
    field: str, value: object, tmp_path: Path
) -> None:
    shift = copy.deepcopy(SHIFT_DATA)
    shift["study"][field] = value
    _assert_503(MAIN, _write(tmp_path, "shift.json", shift))


@pytest.mark.parametrize(
    "value",
    [
        [0.01, 0.02, 0.05, 0.1, 0.1],
        [0.01, 0.02, 0.05, True],
        [0.01, 0.02, 0.05, "0.1"],
        "0.01",
    ],
)
def test_r8_12_epsilon_grid_must_be_unique_numbers(value: object, tmp_path: Path) -> None:
    main = copy.deepcopy(MAIN_DATA)
    main["epsilons"] = value
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


@pytest.mark.parametrize("value", [[50, 100, 200, 500, 500], [50, 100, 200, True], "50"])
def test_r8_12_calibration_size_grid_must_be_unique_integers(value: object, tmp_path: Path) -> None:
    main = copy.deepcopy(MAIN_DATA)
    main["study"]["calibration_sizes"] = value
    _assert_503(_write(tmp_path, "main.json", main), SHIFT)


def test_published_snapshots_still_load_with_honest_provenance() -> None:
    data = load_results(MAIN, SHIFT)
    assert data["provenance"]["examples"] == 1319
    assert data["provenance"]["draws"] == 5000
    assert data["provenance"]["pricing_as_of"] == "2024-06-26"
    assert data["epsilons"] == [0.01, 0.02, 0.05, 0.1]
    assert data["calibration_sizes"] == [50, 100, 200, 500]
    assert data["shift_study"]["repeats"] == 1000
    assert all(type(p["non_rejections"]) is int for p in data["operating_points"])
    with TestClient(create_dashboard(MAIN, SHIFT)) as client:
        assert client.get("/api/results").status_code == 200
