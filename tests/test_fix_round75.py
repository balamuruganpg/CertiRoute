"""Regressions for the Round 48 study-config MEDIUMs in the Grok reviews of 29 Dec 2026.

YAML 1.1 reads `yes` as a boolean and `010` as octal 8, and pydantic's lax mode
turns `true` into 1 and a quoted `"0.5"` into a number. A sweep declared at 264
test rows could run at 1, and the documented 0.5 fixed threshold could become
1.0. Synthetic study files only; no provider is called.
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from certiroute.config import StrictYAMLError, load_yaml
from eval import repeated, sensitivity, shift
from eval.repeated import StudyConfig
from eval.sensitivity import SensitivityConfig
from eval.shift import ShiftConfig

BOOLEAN_OR_STRING = [
    (SensitivityConfig, "test_size: yes"),
    (SensitivityConfig, "test_size: true"),
    (SensitivityConfig, "repeats: on"),
    (SensitivityConfig, "training_seeds: [yes]"),
    (SensitivityConfig, "ranking_seeds: [0, true]"),
    (SensitivityConfig, "calibration_sizes: [yes, 100]"),
    (SensitivityConfig, 'test_size: "264"'),
    (SensitivityConfig, 'confidence: "0.95"'),
    (SensitivityConfig, "test_size: 264.0"),
    (ShiftConfig, "seed: yes"),
    (ShiftConfig, "test_size: yes"),
    (ShiftConfig, "calibration_size: true"),
    (ShiftConfig, 'seed: "42"'),
    (ShiftConfig, "repeats: 1000.0"),
    (StudyConfig, "fixed_threshold: yes"),
    (StudyConfig, "fixed_threshold: true"),
    (StudyConfig, 'fixed_threshold: "0.5"'),
    (StudyConfig, "calibration_size: yes"),
    (StudyConfig, "seed: on"),
    (StudyConfig, 'random_probabilities: ["0.1", 0.5]'),
    (StudyConfig, "calibration_size: 100.0"),
]

OCTAL = [
    (SensitivityConfig, "test_size: 010"),
    (SensitivityConfig, "calibration_sizes: [010]"),
    (SensitivityConfig, "training_seeds: [0x10]"),
    (ShiftConfig, "calibration_size: 010"),
    (ShiftConfig, "test_size: 1_00"),
    (StudyConfig, "calibration_size: 010"),
    (StudyConfig, "seed: 0b10"),
    (StudyConfig, "repeats: 1:30"),
]


@pytest.mark.parametrize(("model", "text"), BOOLEAN_OR_STRING)
def test_study_rejects_booleans_and_strings(model: type, text: str) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(load_yaml(text))


@pytest.mark.parametrize(("model", "text"), OCTAL)
def test_study_yaml_rejects_non_decimal_integers(model: type, text: str) -> None:
    with pytest.raises(StrictYAMLError):
        model.model_validate(load_yaml(text))


def test_study_yaml_rejects_duplicate_keys() -> None:
    with pytest.raises(StrictYAMLError):
        StudyConfig.model_validate(load_yaml("fixed_threshold: 0.5\nfixed_threshold: 1.0\n"))


@pytest.mark.parametrize(
    ("model", "text", "field", "expected"),
    [
        (SensitivityConfig, "test_size: 264", "test_size", 264),
        (SensitivityConfig, "calibration_sizes: [10, 100]", "calibration_sizes", [10, 100]),
        (SensitivityConfig, "confidence: 0.9", "confidence", 0.9),
        (ShiftConfig, "calibration_size: 100", "calibration_size", 100),
        (ShiftConfig, "seed: 0", "seed", 0),
        (StudyConfig, "fixed_threshold: 0.5", "fixed_threshold", 0.5),
        (StudyConfig, "fixed_threshold: 1", "fixed_threshold", 1.0),
        (StudyConfig, "calibration_size: 100", "calibration_size", 100),
        (StudyConfig, "random_probabilities: [0.1, 0.9]", "random_probabilities", [0.1, 0.9]),
    ],
)
def test_study_honest_decimal_values_still_load(
    model: type, text: str, field: str, expected: object
) -> None:
    assert getattr(model.model_validate(load_yaml(text)), field) == expected


@pytest.mark.parametrize(
    ("model", "path"),
    [
        (SensitivityConfig, "configs/study.sensitivity.yaml"),
        (ShiftConfig, "configs/study.shift.yaml"),
        (StudyConfig, "configs/study.gsm8k.yaml"),
    ],
)
def test_shipped_study_files_load_unchanged(model: type, path: str) -> None:
    import yaml

    text = Path(path).read_text(encoding="utf-8")
    assert model.model_validate(load_yaml(text)) == model.model_validate(yaml.safe_load(text))


def test_constructor_defaults_unchanged() -> None:
    assert StudyConfig().fixed_threshold == 0.5
    assert ShiftConfig().test_size == 100
    assert SensitivityConfig().test_size == 264
    assert StudyConfig(repeats=3, seed=7).repeats == 3


@pytest.mark.parametrize("module", [sensitivity, shift, repeated])
@pytest.mark.parametrize(
    ("text", "error"),
    [("calibration_size: 010\n", StrictYAMLError), ("confidence: yes\n", ValidationError)],
)
def test_study_cli_loads_with_strict_yaml(
    module: object,
    text: str,
    error: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if module is sensitivity and text.startswith("calibration_size"):
        text = "calibration_sizes: [010]\n"
    study = tmp_path / "study.yaml"
    study.write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["prog", "--study", str(study), "--out", str(out)])
    with pytest.raises(error):
        module.main()  # type: ignore[attr-defined]
    assert not out.exists()


DASHBOARD_ROOT = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("value", [True, "264", 264.0, 0, -1, None])
def test_dashboard_rejects_non_integer_test_size(value: object, tmp_path: Path) -> None:
    import json

    from fastapi.testclient import TestClient

    from certiroute.dashboard.app import create_app
    from certiroute.dashboard.data import load_results

    main = json.loads((DASHBOARD_ROOT / "gsm8k-sensitivity/results.json").read_bytes())
    main["study"]["test_size"] = value
    bad = tmp_path / "results.json"
    bad.write_text(json.dumps(main), encoding="utf-8")
    shift_path = DASHBOARD_ROOT / "gsm8k-shift/results.json"
    with pytest.raises((ValueError, TypeError)):
        load_results(bad, shift_path)
    with TestClient(create_app(bad, shift_path)) as client:
        assert client.get("/api/results").status_code == 503


def test_dashboard_honest_test_size_still_loads() -> None:
    from certiroute.dashboard.data import load_results

    data = load_results(
        DASHBOARD_ROOT / "gsm8k-sensitivity/results.json",
        DASHBOARD_ROOT / "gsm8k-shift/results.json",
    )
    assert data["operating_points"]
