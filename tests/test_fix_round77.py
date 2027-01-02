"""Round 50 fixes: live-study JSON numbers, calibration provenance and validity, fit CLI errors."""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from certiroute.calibration.artifact import CalibrationRow, DataProvenance, build_artifact
from certiroute.config import GatewayConfig, load_config
from certiroute.provenance import model_identity
from eval import calibrate, fit_router, live_study
from eval.calibrate import PairedDataset

SPEC = json.loads(Path("configs/live.study.json").read_bytes())


def _payload(text: str) -> dict[str, object]:
    return {"model": "certiroute/auto", "messages": [{"role": "user", "content": text}]}


def _rows() -> list[CalibrationRow]:
    rows = [
        CalibrationRow(request=_payload(f"short-{i}"), q_strong=1, q_cheap=1) for i in range(100)
    ]
    rows += [
        CalibrationRow(request=_payload(f"hard-{i:03d}".ljust(1000, "x")), q_strong=1, q_cheap=0)
        for i in range(20)
    ]
    return rows


def _config(tmp_path: Path) -> tuple[Path, GatewayConfig]:
    path = tmp_path / "gateway.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "cheap": {
                        "base_url": "https://cheap.test/v1",
                        "model": "cheap-v1",
                        "api_key_env": "TEST_CHEAP_KEY",
                    },
                    "strong": {
                        "base_url": "https://strong.test/v1",
                        "model": "strong-v1",
                        "api_key_env": "TEST_STRONG_KEY",
                    },
                },
                "calibration": {
                    "artifact": str(tmp_path / "calibration.json"),
                    "allowed_epsilons": [0.01, 0.02],
                    "default_epsilon": 0.02,
                },
                "router": {"kind": "length_v1"},
            }
        ),
        encoding="utf-8",
    )
    return path, load_config(path)


def _provenance(collected_at: datetime) -> DataProvenance:
    return DataProvenance(
        sources=["synthetic-test-only"], sha256="a" * 64, collected_at=collected_at
    )


def _paired(tmp_path: Path, config: GatewayConfig) -> Path:
    path = tmp_path / "paired.json"
    dataset = PairedDataset(
        models=model_identity(config),
        quality_metric=config.quality_metric,
        scope=config.scope,
        sources=["synthetic-test-only"],
        collected_at=datetime.now(UTC),
        rows=_rows(),
    )
    path.write_text(dataset.model_dump_json(), encoding="utf-8")
    return path


# r3#7: study JSON booleans passed the numeric range checks.
@pytest.mark.parametrize(
    "field",
    ["budget_usd", "epsilon", "max_tokens", "interval_seconds", "pilot_budget_usd", "train"],
)
def test_live_spec_rejects_boolean_numbers(field: str) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec[field] = True
    with pytest.raises(ValueError):
        live_study.validate_spec(spec)


@pytest.mark.parametrize("tier", ["cheap", "strong"])
@pytest.mark.parametrize("kind", ["input", "output", "cached_input"])
def test_live_spec_rejects_boolean_prices(tier: str, kind: str) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec[tier][kind] = True
    with pytest.raises(ValueError, match="prices required"):
        live_study.validate_spec(spec)


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_tokens", 256.5), ("max_tokens", "256"), ("epsilon", "0.05"), ("test", 100.0)],
)
def test_live_spec_rejects_non_integer_or_quoted_values(field: str, value: object) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec[field] = value
    with pytest.raises((ValueError, TypeError)):
        live_study.validate_spec(spec)


def test_live_spec_shipped_config_still_validates() -> None:
    live_study.validate_spec(json.loads(json.dumps(SPEC)))


def _plan(tmp_path: Path, text: bytes, monkeypatch, capsys) -> tuple[int, str, str]:
    path = tmp_path / "study.json"
    path.write_bytes(text)
    monkeypatch.setattr(sys, "argv", ["live_study", "--config", str(path)])
    code = 0
    try:
        live_study.main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_live_plan_rejects_boolean_budget(tmp_path: Path, monkeypatch, capsys) -> None:
    spec = json.loads(json.dumps(SPEC))
    spec["budget_usd"] = True
    code, out, _ = _plan(tmp_path, json.dumps(spec).encode(), monkeypatch, capsys)
    assert code == 2
    assert "$1.00" not in out


@pytest.mark.parametrize(
    "text",
    [
        # Duplicate key: last-wins would make epsilon 1.0.
        json.dumps(SPEC)[:-1].encode() + b', "epsilon": 1.0}',
        json.dumps(SPEC).replace('"epsilon": 0.05', '"epsilon": NaN').encode(),
        b"\xef\xbb\xbf" + json.dumps(SPEC).encode(),
        b"[1, 2]",
        b"{",
    ],
)
def test_live_plan_rejects_ambiguous_study_json(
    tmp_path: Path, monkeypatch, capsys, text: bytes
) -> None:
    code, out, err = _plan(tmp_path, text, monkeypatch, capsys)
    assert code == 2
    assert "NOT RUN" not in out
    assert "Traceback" not in err


def test_live_plan_honest_config_still_plans(tmp_path: Path, monkeypatch, capsys) -> None:
    code, out, _ = _plan(tmp_path, json.dumps(SPEC).encode(), monkeypatch, capsys)
    assert code == 0
    assert "cumulative API ceiling $2.50" in out


# r8#10: collected_at after created_at was hashed into the artifact.
def test_artifact_rejects_future_collection(tmp_path: Path) -> None:
    _, config = _config(tmp_path)
    future = datetime.now(UTC) + timedelta(days=30)
    with pytest.raises(ValueError, match="collected after calibration"):
        build_artifact(_rows(), config, _provenance(future))


def test_artifact_accepts_past_collection(tmp_path: Path) -> None:
    _, config = _config(tmp_path)
    past = datetime.now(UTC) - timedelta(days=1)
    artifact = build_artifact(_rows(), config, _provenance(past))
    assert artifact.data.collected_at == past


# r3#9: --valid-days overflow escaped the handler as a traceback.
@pytest.mark.parametrize("days", [999_999_999, 10_000_000_000])
def test_artifact_rejects_unrepresentable_validity(tmp_path: Path, days: int) -> None:
    _, config = _config(tmp_path)
    with pytest.raises(ValueError, match="Validity window"):
        build_artifact(_rows(), config, _provenance(datetime.now(UTC)), valid_days=days)


@pytest.mark.parametrize("days", ["999999999", "10000000000"])
def test_calibrate_cli_overflow_exits_2(tmp_path: Path, monkeypatch, capsys, days: str) -> None:
    config_path, config = _config(tmp_path)
    paired = _paired(tmp_path, config)
    out = tmp_path / "artifact.json"
    argv = ["calibrate", "--config", str(config_path), "--input", str(paired)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), "--valid-days", days])
    with pytest.raises(SystemExit) as exc:
        calibrate.main()
    assert exc.value.code == 2
    assert "Calibration failed (ValueError)" in capsys.readouterr().err
    assert not out.exists()


def test_calibrate_cli_honest_validity_still_saves(tmp_path: Path, monkeypatch) -> None:
    config_path, config = _config(tmp_path)
    paired = _paired(tmp_path, config)
    out = tmp_path / "artifact.json"
    argv = ["calibrate", "--config", str(config_path), "--input", str(paired)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), "--valid-days", "30"])
    calibrate.main()
    assert out.exists()


# r3#10: eval.fit_router dumped tracebacks that eval.calibrate sanitizes.
@pytest.mark.parametrize(
    ("content", "name"),
    [
        (None, "FileNotFoundError"),
        # Round 52: the input is parsed with strict_json before the model.
        (b"{", "JSONDecodeError"),
        (b'{"rows": "secret prompt"', "JSONDecodeError"),
    ],
)
def test_fit_router_cli_errors_exit_2_without_traceback(
    tmp_path: Path, monkeypatch, capsys, content: bytes | None, name: str
) -> None:
    config_path, _ = _config(tmp_path)
    source = tmp_path / "input.json"
    if content is not None:
        source.write_bytes(content)
    out = tmp_path / "router.json"
    argv = ["fit_router", "--config", str(config_path), "--input", str(source)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    with pytest.raises(SystemExit) as exc:
        fit_router.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"Router fit failed ({name})" in err
    assert "Traceback" not in err
    assert "secret prompt" not in err
    assert str(source) not in err
    assert not out.exists()


def test_fit_router_cli_missing_config_exits_2(tmp_path: Path, monkeypatch, capsys) -> None:
    argv = ["fit_router", "--config", str(tmp_path / "missing.yaml")]
    monkeypatch.setattr(
        sys, "argv", [*argv, "--input", "x.json", "--out", str(tmp_path / "r.json")]
    )
    with pytest.raises(SystemExit) as exc:
        fit_router.main()
    assert exc.value.code == 2
    assert "Router fit failed (FileNotFoundError)" in capsys.readouterr().err


def test_fit_router_cli_mismatch_still_uses_parser_error(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path, config = _config(tmp_path)
    paired = _paired(tmp_path, config)
    data = json.loads(paired.read_text())
    data["models"] = {"cheap": "other", "strong": "other"}
    paired.write_text(json.dumps(data))
    argv = ["fit_router", "--config", str(config_path), "--input", str(paired)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path / "r.json")])
    with pytest.raises(SystemExit) as exc:
        fit_router.main()
    assert exc.value.code == 2
    assert "mismatch" in capsys.readouterr().err
