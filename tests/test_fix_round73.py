"""Regressions for the spend-journal and YAML-boolean findings in the Grok reviews of 29 Dec 2026.

The live budget journal must never lose a complete record to torn-tail
quarantine, and YAML 1.1 booleans (`yes`, `on`, `true`) must not become the
numbers 1.0 or 1 in the calibrated contract. Synthetic files only; no provider
is called.
"""

import json
from codecs import BOM_UTF8
from fractions import Fraction
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from certiroute.config import CalibrationConfig, ScopeConfig, load_config
from certiroute.dashboard.app import create_app
from certiroute.dashboard.data import load_results
from certiroute.exact_values import ExactFloat, exact_record, restore_exact_fields
from eval.live import Budget

RESERVE = b'{"event": "reserve", "id": "a1", "usd": 0.50}'
SETTLE = b'{"event": "settle", "id": "a1", "usd": 0.40}'


def _quarantine(path: Path) -> Path:
    return path.with_name(path.name + ".quarantine")


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b""])
def test_bom_reserve_keeps_its_hold(tmp_path: Path, ending: bytes) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(BOM_UTF8 + RESERVE + ending)
    budget = Budget(path, 2.5)
    assert budget.charged == pytest.approx(0.5)
    assert not _quarantine(path).exists()
    assert path.read_bytes().startswith(BOM_UTF8 + RESERVE)
    with pytest.raises(ValueError, match="exhausted"):
        budget.reserve(2.01, {"tier": "strong"})
    assert Budget(path, 2.5).charged == pytest.approx(0.5)


def test_bom_on_a_later_line_still_replays(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(BOM_UTF8 + RESERVE + b"\n" + BOM_UTF8 + SETTLE + b"\n")
    assert Budget(path, 2.5).charged == pytest.approx(0.4)
    assert not _quarantine(path).exists()


@pytest.mark.parametrize(
    "raw",
    [
        # Raw form feed: invalid JSON, newline-terminated, nothing parses after it.
        b'{"event": "reserve", "id": "a\x0cb", "usd": 0.50}\n'
        b'{"event": "settle", "id": "a\x0cb", "usd": 0.40}\n',
        RESERVE + b"\n" + b'{"event": "settle", "id": "a\x0c1", "usd": 0.40}\n',
        # A complete JSON line that does not parse, as the only line.
        b'{"event": "reserve", "id": "a1", "usd": 0.50,}\n',
        # Raw NEL bytes make the line invalid UTF-8.
        b'{"event": "reserve", "id": "a\x851", "usd": 0.50}\n',
        # Another encoding of the whole journal.
        json.dumps({"event": "reserve", "id": "a1", "usd": 0.5}).encode("utf-16") + b"\n",
        json.dumps({"event": "reserve", "id": "a1", "usd": 0.5}).encode("utf-16"),
        # A damaged line before a torn tail is not part of the tear.
        RESERVE + b"\nnot json\n" + b'{"event": "settle", "id": "a1", "us',
        # A blank line before a later record.
        b"\n" + RESERVE + b"\n",
    ],
)
def test_damaged_complete_lines_fail_closed(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="damaged"):
        Budget(path, 2.5)
    assert path.read_bytes() == raw
    assert not _quarantine(path).exists()


@pytest.mark.parametrize(
    "torn",
    [
        b'{"event": "settle", "id": "a1", "usd": ',
        b'{"event": "settle", "id": "a1", "usd": 0.4\x00\x00\x00',
        b"\x00" * 40,
        b"{",
        b"\n\n" + b'{"event": "settle", "id"',
    ],
)
def test_unfinished_final_append_is_still_quarantined(tmp_path: Path, torn: bytes) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(RESERVE + b"\n" + torn)
    budget = Budget(path, 2.5)
    # The reserve has no settle, so recovery closes it at the full hold.
    assert budget.charged == pytest.approx(0.5)
    record = json.loads(_quarantine(path).read_text(encoding="utf-8"))
    assert record["text"] == torn.decode("utf-8", errors="replace")
    assert path.read_bytes().startswith(RESERVE + b"\n")
    for line in path.read_bytes().splitlines():
        json.loads(line)


def test_unterminated_valid_final_line_is_replayed(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_bytes(RESERVE + b"\n\n" + SETTLE)
    with pytest.raises(ValueError, match="damaged"):
        Budget(path, 2.5)
    path.write_bytes(RESERVE + b"\n" + SETTLE)
    assert Budget(path, 2.5).charged == pytest.approx(0.4)
    assert not _quarantine(path).exists()


def test_non_ascii_or_unbraced_tail_is_not_a_tear(tmp_path: Path) -> None:
    for tail in (BOM_UTF8 + b'{"event": "settle"', b'"event": "settle"', b'{"id": "\xc3\xa9'):
        path = tmp_path / "journal.jsonl"
        raw = RESERVE + b"\n" + tail
        path.write_bytes(raw)
        with pytest.raises(ValueError, match="damaged"):
            Budget(path, 2.5)
        assert path.read_bytes() == raw


CONFIG = """models:
  cheap: {base_url: "https://cheap.test/v1", model: cheap-v1, api_key_env: TEST_CHEAP_KEY}
  strong: {base_url: "https://strong.test/v1", model: strong-v1, api_key_env: TEST_STRONG_KEY}
calibration:
  artifact: calibration.json
  allowed_epsilons: %s
  default_epsilon: %s
router: {kind: length_v1}
%s"""


def _write_config(tmp_path: Path, epsilons: str, default: str, extra: str = "") -> Path:
    path = tmp_path / "gateway.yaml"
    path.write_text(CONFIG % (epsilons, default, extra), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("epsilons", "default"),
    [
        ("[yes]", "yes"),
        ("[true]", "true"),
        ("[on]", "on"),
        ("[0.02, yes]", "0.02"),
        ("[0.02, 1.0]", "yes"),
        ("[0.02, no]", "0.02"),
    ],
)
def test_yaml_boolean_epsilons_are_rejected(tmp_path: Path, epsilons: str, default: str) -> None:
    with pytest.raises(ValidationError, match="boolean"):
        load_config(_write_config(tmp_path, epsilons, default))


@pytest.mark.parametrize("field", ["max_tokens", "max_chars"])
@pytest.mark.parametrize("value", ["yes", "true", "on", "no"])
def test_yaml_boolean_scope_integers_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    path = _write_config(tmp_path, "[0.01, 0.02]", "0.02", f"scope:\n  {field}: {value}\n")
    with pytest.raises(ValidationError, match="boolean"):
        load_config(path)


def test_numeric_values_still_load(tmp_path: Path) -> None:
    config = load_config(
        _write_config(
            tmp_path, "[0.01, 0.02, 1]", "0.02", "scope:\n  max_tokens: 256\n  max_chars: 16000\n"
        )
    )
    assert config.calibration.allowed_epsilons == [0.01, 0.02, 1.0]
    assert config.calibration.default_epsilon == 0.02
    assert config.scope.max_tokens == 256 and config.scope.max_chars == 16000
    assert config.scope.model_dump(mode="json") == {
        "max_chars": 16000,
        "temperature": 0,
        "max_tokens": 256,
        "top_p": 1,
    }
    with pytest.raises(ValidationError, match="boolean"):
        CalibrationConfig.model_validate(
            {"artifact": "a.json", "allowed_epsilons": [0.02], "default_epsilon": True}
        )
    with pytest.raises(ValidationError, match="boolean"):
        ScopeConfig.model_validate({"max_tokens": True})


MAIN = Path("results/gsm8k-sensitivity/results.json")
SHIFT = Path("results/gsm8k-shift/results.json")


def _crc_row(main: dict[str, object], size: int = 500, epsilon: float = 0.05) -> dict[str, object]:
    rows = main["summaries"]
    assert isinstance(rows, list)
    return next(
        row
        for row in rows
        if row["policy"] == "CRC" and row["calibration_size"] == size and row["epsilon"] == epsilon
    )


def _write_study(tmp_path: Path, main_text: str, shift_text: str) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    main_path, shift_path = tmp_path / "main.json", tmp_path / "shift.json"
    main_path.write_text(main_text, encoding="utf-8")
    shift_path.write_text(shift_text, encoding="utf-8")
    return main_path, shift_path


def _api_status(main_path: Path, shift_path: Path) -> int:
    with TestClient(create_app(main_path, shift_path)) as client:
        return client.get("/api/results").status_code


@pytest.mark.parametrize(
    ("where", "field", "sidecar"),
    [
        ("crc", "mean_quality_exact", "1/2"),
        ("crc", "mean_savings_vs_strong_exact", "9/10"),
        ("crc", "fraction_exceeding_epsilon_exact", "0"),
        ("baseline", "mean_quality_exact", "1/10"),
        ("baseline", "mean_quality_exact", "not-a-fraction"),
        ("shift", "mean_regret_exact", "1/2"),
        ("shift", "regret_ci_bonferroni_exact", ["1/2", None]),
        ("shift", "regret_quantiles_exact", {"0.5": "1/2"}),
        ("shift", "absent_metric_exact", "1/2"),
    ],
)
def test_dashboard_rejects_disagreeing_exact_sidecars(
    tmp_path: Path, where: str, field: str, sidecar: object
) -> None:
    main = json.loads(MAIN.read_text(encoding="utf-8"))
    shift = json.loads(SHIFT.read_text(encoding="utf-8"))
    if where == "crc":
        _crc_row(main)[field] = sidecar
    elif where == "baseline":
        for row in main["baselines"]:
            if row["policy"] == "cheap-only":
                row[field] = sidecar
    else:
        shift["summaries"][0][field] = sidecar
    paths = _write_study(tmp_path, json.dumps(main), json.dumps(shift))
    with pytest.raises(ValueError):
        load_results(*paths)
    assert _api_status(*paths) == 503


def test_dashboard_keeps_sidecars_that_match_their_float(tmp_path: Path) -> None:
    main = json.loads(MAIN.read_text(encoding="utf-8"))
    shift = json.loads(SHIFT.read_text(encoding="utf-8"))
    honest = load_results(MAIN, SHIFT)
    third = Fraction(1, 3)
    row = _crc_row(main)
    row["mean_quality"], row["mean_quality_exact"] = float(third), "1/3"
    shift["summaries"][0]["mean_regret"] = float(third)
    shift["summaries"][0]["mean_regret_exact"] = "1/3"
    loaded = load_results(*_write_study(tmp_path, json.dumps(main), json.dumps(shift)))
    point = next(
        p
        for p in loaded["operating_points"]
        if p["calibration_size"] == 500 and p["epsilon"] == 0.05
    )
    assert point["quality"] == float(third) and point["quality_exact"] == "1/3"
    assert loaded["shift"][0]["mean_regret_exact"] == "1/3"
    assert loaded["baselines"] == honest["baselines"]


def test_dashboard_rejects_duplicate_keys_and_non_finite_numbers(tmp_path: Path) -> None:
    main_text, shift_text = MAIN.read_text(encoding="utf-8"), SHIFT.read_text(encoding="utf-8")
    main = json.loads(main_text)
    first = next(row for row in main["baselines"] if row["policy"] == "cheap-only")
    token = f'"mean_quality": {json.dumps(first["mean_quality"])}'
    assert token in main_text
    mutations = [
        (main_text.replace(token, token + ', "mean_quality": 0.1', 1), shift_text),
        (main_text.replace(token, '"mean_quality": 0.1, ' + token, 1), shift_text),
        (main_text, shift_text.replace('"mean_regret": 0.00999', '"mean_regret": NaN', 1)),
        (main_text.replace(token, '"mean_quality": Infinity', 1), shift_text),
    ]
    for index, (mutated_main, mutated_shift) in enumerate(mutations):
        assert (mutated_main, mutated_shift) != (main_text, shift_text)
        paths = _write_study(tmp_path / str(index), mutated_main, mutated_shift)
        with pytest.raises(ValueError):
            load_results(*paths)
        assert _api_status(*paths) == 503
    assert _api_status(MAIN, SHIFT) == 200


def test_restore_exact_fields_requires_matching_saved_values() -> None:
    third = Fraction(1, 3)
    record = exact_record({"a": ExactFloat(third), "b": 0.5}, "a", "b")
    assert record["a_exact"] == "1/3" and "b_exact" not in record
    restored = restore_exact_fields(json.loads(json.dumps(record)), "a", "b")
    assert isinstance(restored["a"], ExactFloat) and restored["a"].exact == third
    for bad in (
        {"a": 0.5, "a_exact": "1/3"},
        {"a": True, "a_exact": "1"},
        {"a": "0.3333333333333333", "a_exact": "1/3"},
        {"a_exact": "1/3"},
        {"a": [0.5], "a_exact": ["1/3"]},
        {"a": {"k": 0.5}, "a_exact": {"k": "1/3"}},
    ):
        with pytest.raises(ValueError, match="sidecar"):
            restore_exact_fields(bad, "a")
