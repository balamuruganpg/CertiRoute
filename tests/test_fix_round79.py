"""Round 52 fixes: strict JSON for the hash-bound routing artifacts and their inputs.

The learned weights, calibration artifact and monitor score reference were parsed with
lax pydantic JSON. A repeated key kept its last value, and JSON booleans and quoted
numbers became numbers. Each content hash covers the validated values, so a different
byte form loaded, sometimes under the unchanged id. The paired-output and
reference-prompt inputs to the builder CLIs had the same last-wins duplicate keys.
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from certiroute.calibration.artifact import (
    CalibrationArtifact,
    CalibrationRow,
    DataProvenance,
    build_artifact,
    load_artifact,
    save_artifact,
)
from certiroute.config import GatewayConfig, Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.monitor.reference import build_reference, load_reference, save_reference
from certiroute.provenance import content_hash, model_identity
from certiroute.router.predictor import LearnedWeights, load_predictor, save_weights
from eval import calibrate, fit_router, monitor_reference
from eval.calibrate import PairedDataset
from eval.fixtures import read_fixture
from eval.offline import split_rows

GATEWAY_KEY = "gateway-" + "test-key"
ADMIN_KEY = "admin-" + "test-key"
AUTH = {"Authorization": f"Bearer {GATEWAY_KEY}"}
# length_v1 score 1 / (1 + 1500 / 1000) = 0.4, below the honest threshold 0.5.
LONG_PROMPT = "long-" + "x" * 1495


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


def _reference_prompt(index: int, length: int) -> str:
    # One unique word token: distinct exact and near-duplicate signatures.
    head = f"q{index:05d}"
    return head + "z" * (length - len(head))


def _config(tmp_path: Path, *, monitor: bool = False) -> tuple[Path, GatewayConfig]:
    fields: dict[str, object] = {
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
    if monitor:
        fields["monitor"] = {
            "reference": str(tmp_path / "reference.json"),
            "window_size": 20,
            "horizon_windows": 3,
            "alpha": 0.05,
        }
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump(fields), encoding="utf-8")
    return path, load_config(path)


def _provenance() -> DataProvenance:
    return DataProvenance(
        sources=["synthetic-test-only"], sha256="a" * 64, collected_at=datetime.now(UTC)
    )


def _calibrated(
    tmp_path: Path, *, monitor: bool = False
) -> tuple[Path, GatewayConfig, CalibrationArtifact]:
    config_path, config = _config(tmp_path, monitor=monitor)
    artifact = build_artifact(_rows(), config, _provenance())
    assert artifact.lambda_by_epsilon == {"0.01": 0.5, "0.02": 0.5}
    save_artifact(artifact, config.calibration.artifact)
    return config_path, config, artifact


def _set(fields: dict[str, object], keys: tuple[str | int, ...], value: object) -> None:
    target: object = fields
    for key in keys[:-1]:
        target = target[key]  # type: ignore[index]
    target[keys[-1]] = value  # type: ignore[index]


def _artifact_id(fields: dict[str, object]) -> str:
    return "cal_" + content_hash({k: v for k, v in fields.items() if k != "calibration_id"})


def _reference_id(fields: dict[str, object]) -> str:
    return "ref_" + content_hash({k: v for k, v in fields.items() if k != "reference_id"})


def _weights_id(fields: dict[str, object]) -> str:
    return content_hash({k: v for k, v in fields.items() if k not in {"sha256", "seed"}})


def _completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"from {model}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def _client(config_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = Settings(
        _env_file=None,
        config_file=config_path,
        api_key=SecretStr(GATEWAY_KEY),
        admin_api_key=SecretStr(ADMIN_KEY),
    )

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=_completion(model))

    return TestClient(create_app(settings, transport=httpx.MockTransport(upstream)))


def _route(client: TestClient, text: str) -> tuple[str, str]:
    response = client.post("/v1/chat/completions", json=_payload(text), headers=AUTH)
    assert response.status_code == 200
    return response.headers["x-certiroute-tier"], response.headers["x-certiroute-reason"]


def _run(module: ModuleType, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        module.main()
    return exc.value.code


# -- calibration artifact ------------------------------------------------------


# Lax pydantic read these as the honest value, so the stored id still matched.
@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("B",), True),
        (("n",), 120.0),
        (("schema_version",), 2.0),
        (("lambda_by_epsilon", "0.02"), "0.5"),
    ],
)
def test_artifact_rejects_coerced_values_under_the_same_id(
    tmp_path: Path, keys: tuple[str, ...], value: object
) -> None:
    _, config, artifact = _calibrated(tmp_path)
    path = config.calibration.artifact
    fields = json.loads(path.read_bytes())
    _set(fields, keys, value)
    assert fields["calibration_id"] == artifact.calibration_id
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError):
        load_artifact(path, config)


def test_artifact_rejects_boolean_threshold(tmp_path: Path) -> None:
    # `false` loaded as lambda 0.0: every in-scope auto request would route cheap.
    _, config, _ = _calibrated(tmp_path)
    path = config.calibration.artifact
    fields = json.loads(path.read_bytes())
    fields["lambda_by_epsilon"]["0.02"] = 0.0
    fields["calibration_id"] = _artifact_id(fields)
    fields["lambda_by_epsilon"]["0.02"] = False
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError):
        load_artifact(path, config)


def test_artifact_rehash_control_loads_a_json_number(tmp_path: Path) -> None:
    # The same rewrite with the JSON number 0.0 loads: the rejections above are
    # about the JSON type, not about the recomputed id.
    _, config, _ = _calibrated(tmp_path)
    path = config.calibration.artifact
    fields = json.loads(path.read_bytes())
    fields["lambda_by_epsilon"]["0.02"] = 0.0
    fields["calibration_id"] = _artifact_id(fields)
    path.write_text(json.dumps(fields), encoding="utf-8")
    assert load_artifact(path, config).threshold(0.02) == 0.0


def test_artifact_rejects_duplicate_threshold_key(tmp_path: Path) -> None:
    # A first-key reader sees 0.5; the gateway kept the last value, 0.0.
    _, config, _ = _calibrated(tmp_path)
    path = config.calibration.artifact
    fields = json.loads(path.read_bytes())
    fields["lambda_by_epsilon"]["0.02"] = 0.0
    fields["calibration_id"] = _artifact_id(fields)
    text = json.dumps(fields)
    assert text.count('"0.02": 0.0') == 1
    path.write_text(text.replace('"0.02": 0.0', '"0.02": 0.5, "0.02": 0.0'), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate object key"):
        load_artifact(path, config)


def test_artifact_rejects_duplicate_top_level_key(tmp_path: Path) -> None:
    _, config, artifact = _calibrated(tmp_path)
    path = config.calibration.artifact
    text = path.read_text(encoding="utf-8").rstrip()
    path.write_text(text[:-1] + f', "n": {artifact.n}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate object key"):
        load_artifact(path, config)


def test_artifact_honest_file_still_loads(tmp_path: Path) -> None:
    _, config, artifact = _calibrated(tmp_path)
    assert load_artifact(config.calibration.artifact, config) == artifact


def test_gateway_serves_strong_when_a_threshold_is_boolean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, config, _ = _calibrated(tmp_path)
    with _client(config_path, monkeypatch) as client:
        assert client.get("/readyz").status_code == 200
        assert _route(client, LONG_PROMPT) == ("strong", "calibrated")
        assert _route(client, "Hi") == ("cheap", "calibrated")
    path = config.calibration.artifact
    fields = json.loads(path.read_bytes())
    fields["lambda_by_epsilon"]["0.02"] = 0.0
    fields["calibration_id"] = _artifact_id(fields)
    fields["lambda_by_epsilon"]["0.02"] = False
    path.write_text(json.dumps(fields), encoding="utf-8")
    with _client(config_path, monkeypatch) as client:
        assert client.get("/readyz").status_code == 503
        # Before the fix, lambda 0.0 sent this prompt cheap.
        assert _route(client, LONG_PROMPT) == ("strong", "calibration_unavailable")
        assert _route(client, "Hi") == ("strong", "calibration_unavailable")


# -- monitor score reference ---------------------------------------------------


def _referenced(tmp_path: Path) -> tuple[Path, GatewayConfig, CalibrationArtifact]:
    config_path, config, artifact = _calibrated(tmp_path, monitor=True)
    requests = [_payload(_reference_prompt(i, 20 + (i * 37) % 380)) for i in range(200)]
    assert config.monitor is not None
    save_reference(
        build_reference(requests, config, artifact, _provenance()), config.monitor.reference
    )
    return config_path, config, artifact


@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("n",), 200.0),
        (("schema_version",), 1.0),
        (("schema_version",), True),  # Literal[1] matched True as well
        (("scores", 0), "quoted"),
    ],
)
def test_reference_rejects_coerced_values_under_the_same_id(
    tmp_path: Path, keys: tuple[str | int, ...], value: object
) -> None:
    _, config, artifact = _referenced(tmp_path)
    assert config.monitor is not None
    path = config.monitor.reference
    fields = json.loads(path.read_bytes())
    original_id = fields["reference_id"]
    if value == "quoted":
        value = repr(fields["scores"][0])
    _set(fields, keys, value)
    assert fields["reference_id"] == original_id
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError):
        load_reference(path, config, artifact)


def test_reference_rejects_boolean_score(tmp_path: Path) -> None:
    _, config, artifact = _referenced(tmp_path)
    assert config.monitor is not None
    path = config.monitor.reference
    fields = json.loads(path.read_bytes())
    fields["scores"][0] = 1.0
    fields["reference_id"] = _reference_id(fields)
    fields["scores"][0] = True
    path.write_text(json.dumps(fields), encoding="utf-8")
    with pytest.raises(ValueError):
        load_reference(path, config, artifact)


def test_reference_rehash_control_loads_a_json_number(tmp_path: Path) -> None:
    _, config, artifact = _referenced(tmp_path)
    assert config.monitor is not None
    path = config.monitor.reference
    fields = json.loads(path.read_bytes())
    fields["scores"][0] = 1.0
    fields["reference_id"] = _reference_id(fields)
    path.write_text(json.dumps(fields), encoding="utf-8")
    assert load_reference(path, config, artifact).scores[0] == 1.0


def test_reference_rejects_duplicate_scores_key(tmp_path: Path) -> None:
    # The id matches the last (all-zero) scores, which the monitor would have used.
    _, config, artifact = _referenced(tmp_path)
    assert config.monitor is not None
    path = config.monitor.reference
    fields = json.loads(path.read_bytes())
    honest = fields["scores"]
    fields["scores"] = [0.0] * len(honest)
    fields["reference_id"] = _reference_id(fields)
    path.write_text('{"scores": ' + json.dumps(honest) + ", " + json.dumps(fields)[1:])
    with pytest.raises(ValueError, match="Duplicate object key"):
        load_reference(path, config, artifact)


def test_gateway_monitor_unavailable_on_boolean_reference_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, config, _ = _referenced(tmp_path)
    assert config.monitor is not None
    path = config.monitor.reference
    fields = json.loads(path.read_bytes())
    fields["scores"][0] = 1.0
    fields["reference_id"] = _reference_id(fields)
    fields["scores"][0] = True
    path.write_text(json.dumps(fields), encoding="utf-8")
    with _client(config_path, monkeypatch) as client:
        ready = client.get("/readyz")
        assert ready.status_code == 503 and ready.json()["monitor"] == "monitor_unavailable"
        assert _route(client, "q00001zzzz") == ("strong", "monitor_unavailable")


# -- learned router weights ----------------------------------------------------


@pytest.fixture(scope="module")
def learned(tmp_path_factory: pytest.TempPathFactory) -> tuple[GatewayConfig, LearnedWeights]:
    tmp = tmp_path_factory.mktemp("learned")
    fields = load_config(Path("configs/offline.yaml")).model_dump(mode="json")
    fields["router"]["artifact"] = str(tmp / "router.json")
    fields["calibration"]["artifact"] = str(tmp / "calibration.json")
    config = GatewayConfig.model_validate(fields)
    rows, dropped = read_fixture(Path("data/eval/sample.jsonl"), config)
    assert not dropped
    train = [row.calibration_row() for row in split_rows(rows, 42)["train"]]
    weights = fit_router.fit_router(train, config, "a" * 64)
    save_weights(weights, config.router.artifact)
    return config, weights


def _load_weights_text(config: GatewayConfig, tmp_path: Path, text: str) -> object:
    path = tmp_path / "router.json"
    path.write_text(text, encoding="utf-8")
    router = config.router.model_copy(update={"artifact": path})
    return load_predictor(config.model_copy(update={"router": router}))


@pytest.mark.parametrize(
    ("keys", "value", "read_as"),
    [
        (("coefficients", 0), True, 1.0),
        (("coefficients", 0), "1.0", 1.0),
        (("intercept",), True, 1.0),
        (("means", 0), True, 1.0),
        (("scales", 0), True, 1.0),
        (("iterations",), True, 1),
        (("l2",), True, 1.0),
    ],
)
def test_weights_reject_booleans_and_quoted_numbers(
    learned: tuple[GatewayConfig, LearnedWeights],
    tmp_path: Path,
    keys: tuple[str | int, ...],
    value: object,
    read_as: object,
) -> None:
    config, weights = learned
    fields = json.loads(weights.model_dump_json())
    _set(fields, keys, read_as)
    fields["sha256"] = _weights_id(fields)
    _set(fields, keys, value)
    with pytest.raises(ValueError):
        _load_weights_text(config, tmp_path, json.dumps(fields))


# seed is excluded from the hash; the other two coerce to the honest value.
@pytest.mark.parametrize(
    ("key", "value"), [("seed", True), ("learning_rate", "0.1"), ("iterations", 1500.0)]
)
def test_weights_reject_coerced_values_under_the_same_hash(
    learned: tuple[GatewayConfig, LearnedWeights], tmp_path: Path, key: str, value: object
) -> None:
    config, weights = learned
    fields = json.loads(weights.model_dump_json())
    assert fields["learning_rate"] == 0.1 and fields["iterations"] == 1500
    fields[key] = value
    assert fields["sha256"] == weights.sha256
    with pytest.raises(ValueError):
        _load_weights_text(config, tmp_path, json.dumps(fields))


def test_weights_rehash_control_loads_a_json_number(
    learned: tuple[GatewayConfig, LearnedWeights], tmp_path: Path
) -> None:
    config, weights = learned
    fields = json.loads(weights.model_dump_json())
    fields["coefficients"][0] = 1.0
    fields["sha256"] = _weights_id(fields)
    predictor = _load_weights_text(config, tmp_path, json.dumps(fields))
    assert predictor.weights.coefficients[0] == 1.0  # type: ignore[attr-defined]


def test_weights_reject_duplicate_key(
    learned: tuple[GatewayConfig, LearnedWeights], tmp_path: Path
) -> None:
    config, weights = learned
    fields = json.loads(weights.model_dump_json())
    honest = fields["intercept"]
    fields["intercept"] = honest + 5
    fields["sha256"] = _weights_id(fields)
    text = '{"intercept": ' + json.dumps(honest) + ", " + json.dumps(fields)[1:]
    with pytest.raises(ValueError, match="Duplicate object key"):
        _load_weights_text(config, tmp_path, text)


def test_weights_honest_file_still_loads(learned: tuple[GatewayConfig, LearnedWeights]) -> None:
    config, weights = learned
    assert load_predictor(config).weights == weights  # type: ignore[attr-defined]


# -- paired outputs: eval.calibrate and eval.fit_router ------------------------


@pytest.mark.parametrize("value", [True, False, "1.0", "0"])
def test_calibration_row_requires_json_number_qualities(value: object) -> None:
    with pytest.raises(ValidationError):
        CalibrationRow(request=_payload("x"), q_strong=1.0, q_cheap=value)  # type: ignore[arg-type]


def test_calibration_row_still_accepts_ints_and_floats() -> None:
    row = CalibrationRow(request=_payload("x"), q_strong=1, q_cheap=0.5)
    assert row.q_strong == 1.0 and type(row.q_strong) is float and row.q_cheap == 0.5


def _paired_text(config: GatewayConfig) -> str:
    dataset = PairedDataset(
        models=model_identity(config),
        quality_metric=config.quality_metric,
        scope=config.scope,
        sources=["synthetic-test-only"],
        collected_at=datetime.now(UTC),
        rows=_rows(),
    )
    return dataset.model_dump_json()


def _duplicate_quality(text: str) -> str:
    # Each hard row records a cheap failure, then a cheap success.
    assert text.count('"q_cheap":0.0') == 20
    return text.replace('"q_cheap":0.0', '"q_cheap":0.0,"q_cheap":1.0')


@pytest.mark.parametrize(
    ("module", "message"),
    [(calibrate, "Calibration failed"), (fit_router, "Router fit failed")],
)
def test_paired_cli_rejects_duplicate_quality_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: ModuleType,
    message: str,
) -> None:
    config_path, config = _config(tmp_path)
    source = tmp_path / "paired.json"
    source.write_text(_duplicate_quality(_paired_text(config)), encoding="utf-8")
    out = tmp_path / "out.json"
    argv = [module.__name__, "--config", str(config_path), "--input", str(source)]
    assert _run(module, [*argv, "--out", str(out)], monkeypatch) == 2
    assert f"{message} (JSONDecodeError)" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("value", [True, "0.0"])
@pytest.mark.parametrize(
    ("module", "message"),
    [(calibrate, "Calibration failed"), (fit_router, "Router fit failed")],
)
def test_paired_cli_rejects_non_number_quality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: ModuleType,
    message: str,
    value: object,
) -> None:
    config_path, config = _config(tmp_path)
    fields = json.loads(_paired_text(config))
    fields["rows"][-1]["q_cheap"] = value
    source = tmp_path / "paired.json"
    source.write_text(json.dumps(fields), encoding="utf-8")
    out = tmp_path / "out.json"
    argv = [module.__name__, "--config", str(config_path), "--input", str(source)]
    assert _run(module, [*argv, "--out", str(out)], monkeypatch) == 2
    assert f"{message} (ValidationError)" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("module", [calibrate, fit_router])
def test_paired_cli_honest_input_still_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: ModuleType
) -> None:
    config_path, config = _config(tmp_path)
    source = tmp_path / "paired.json"
    source.write_text(_paired_text(config), encoding="utf-8")
    out = tmp_path / "out.json"
    argv = [module.__name__, "--config", str(config_path), "--input", str(source)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    module.main()
    assert out.exists()


# -- reference prompts: eval.monitor_reference ---------------------------------


def _prompts_file(tmp_path: Path, requests: list[object], later: list[object] | None) -> Path:
    text = json.dumps(
        {
            "sources": ["synthetic-test-only"],
            "collected_at": "2026-10-23T00:00:00Z",
            "requests": requests,
        }
    )
    if later is not None:
        text = text[:-1] + ', "requests": ' + json.dumps(later) + "}"
    path = tmp_path / "prompts.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_monitor_reference_cli_rejects_duplicate_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path, _, _ = _calibrated(tmp_path, monitor=True)
    source = _prompts_file(tmp_path, [_payload("aa")], [_payload("bbbbbbbbbb")])
    out = tmp_path / "reference.json"
    argv = ["monitor_reference", "--config", str(config_path), "--input", str(source)]
    assert _run(monitor_reference, [*argv, "--out", str(out)], monkeypatch) == 2
    assert "Reference failed (JSONDecodeError)" in capsys.readouterr().err
    assert not out.exists()


def test_monitor_reference_cli_honest_input_still_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path, config, artifact = _calibrated(tmp_path, monitor=True)
    requests: list[object] = [_payload(_reference_prompt(i, 30 + i)) for i in range(40)]
    source = _prompts_file(tmp_path, requests, None)
    out = tmp_path / "reference.json"
    argv = ["monitor_reference", "--config", str(config_path), "--input", str(source)]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    monitor_reference.main()
    assert load_reference(out, config, artifact).n == 40
