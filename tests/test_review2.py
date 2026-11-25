"""Regressions for the round-2 review."""

import json
import logging
import os
import subprocess
import sys
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    save_artifact,
)
from certiroute.config import (
    INSECURE_LOCAL_API_KEY,
    GatewayConfig,
    ScopeConfig,
    Settings,
    load_config,
)
from certiroute.gateway.app import create_app
from certiroute.provenance import overlaps, prompt_signature
from certiroute.router.predictor import LearnedWeights, save_weights
from certiroute.router.scope import in_calibrated_scope
from eval.fit_router import fit_router

AUTH = {"Authorization": "Bearer gateway-test-key"}


def _messages(text: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": text}]}


def _completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"from {model}"}}],
    }


def _length_gateway(tmp_path: Path) -> Settings:
    artifact = tmp_path / "calibration.json"
    config_path = tmp_path / "gateway.yaml"
    config_path.write_text(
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
                    "artifact": str(artifact),
                    "allowed_epsilons": [1.0],
                    "default_epsilon": 1.0,
                },
                "router": {"kind": "length_v1", "length_scale": 1000},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    rows = [CalibrationRow(request=_messages(f"row-{i}"), q_strong=1, q_cheap=1) for i in range(6)]
    provenance = DataProvenance(
        sources=["synthetic-review"], sha256="a" * 64, collected_at=datetime.now(UTC)
    )
    save_artifact(build_artifact(rows, config, provenance), artifact)
    return Settings(_env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key"))


def _learned_config(tmp_path: Path) -> GatewayConfig:
    fields = load_config(Path("configs/offline.yaml")).model_dump(mode="json")
    fields["router"]["artifact"] = str(tmp_path / "router.json")
    fields["calibration"]["artifact"] = str(tmp_path / "calibration.json")
    return GatewayConfig.model_validate(fields)


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def test_json_booleans_are_outside_calibrated_scope():
    scope = ScopeConfig()
    base = {**_messages("Hi"), "temperature": 0, "max_tokens": 256, "top_p": 1}
    assert in_calibrated_scope(base, scope)
    assert in_calibrated_scope({**base, "temperature": 0.0}, scope)
    assert in_calibrated_scope({**base, "top_p": 1.0}, scope)
    assert in_calibrated_scope({**base, "max_tokens": 256.0}, scope)
    assert in_calibrated_scope({**base, "n": 1}, scope)
    assert not in_calibrated_scope({**base, "temperature": False}, scope)
    assert not in_calibrated_scope({**base, "temperature": "0"}, scope)
    assert not in_calibrated_scope({**base, "top_p": True}, scope)
    assert not in_calibrated_scope({**base, "n": True}, scope)
    assert not in_calibrated_scope({**base, "n": 2}, scope)
    assert not in_calibrated_scope({**base, "max_tokens": False}, scope)


@pytest.mark.parametrize(
    ("field", "value"),
    [("temperature", False), ("top_p", True), ("n", True)],
)
def test_json_booleans_are_not_forwarded_as_calibrated_cheap(tmp_path, monkeypatch, field, value):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[tuple[str, object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append((body["model"], body.get(field)))
        return httpx.Response(200, json=_completion(body["model"]))

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions", json={**_messages("Hi"), field: value}, headers=AUTH
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-scope"] == "out"
    assert response.headers["x-certiroute-reason"] == "out_of_scope"
    assert response.headers["x-certiroute-tier"] == "strong"
    assert calls == [("strong-v1", value)]


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"message": "overloaded"}, "choices": []},
        {"choices": [None]},
        {"choices": [{}]},
    ],
)
def test_choices_without_a_message_fall_back_to_strong(tmp_path, monkeypatch, body):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        if sent["model"] == "cheap-v1":
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=_completion(sent["model"]))

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"
    assert "overloaded" not in response.text


@pytest.mark.parametrize(
    "raw",
    [
        b'{"choices":[{"message":{"content":NaN}}]}',
        b'{"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":Infinity}',
        b'{"choices":[{"message":{"content":"ok"}}],"usage":1e309}',
    ],
)
def test_nonfinite_upstream_json_falls_back_instead_of_500(tmp_path, monkeypatch, raw):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        if sent["model"] == "cheap-v1":
            return httpx.Response(200, content=raw, headers={"content-type": "application/json"})
        return httpx.Response(200, json=_completion(sent["model"]))

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert "Internal Server Error" not in response.text
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"


@pytest.mark.parametrize(
    "first",
    [
        b'{"error":{"message":"overloaded"}}',
        b'event: error\ndata: {"message":"overloaded"}\n\n',
    ],
)
def test_stream_error_prefix_is_not_committed(tmp_path, monkeypatch, first):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[str] = []
    strong_body = b'data: {"choices":[{"delta":{"content":"from strong"}}]}\n\ndata: [DONE]\n\n'

    def upstream(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        chunk = first if sent["model"] == "cheap-v1" else strong_body
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Bytes([chunk])
        )

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={**_messages("Hi"), "stream": True},
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.content == strong_body
    assert b"overloaded" not in response.content


@pytest.mark.parametrize(
    "value",
    ["[::1]", "localhost,127.0.0.1,[::1]", "[fe80::1%eth0]", "[2001:db8::1]", "[::1]:8080"],
)
def test_startup_survives_bracketed_no_proxy(monkeypatch, value):
    for key in (
        "NO_PROXY",
        "no_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", value)
    monkeypatch.setenv("no_proxy", value)
    settings = Settings(
        _env_file=None,
        config_file=Path("configs/gateway.yaml"),
        api_key=SecretStr("gateway-test-key"),
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").status_code == 200
    assert os.environ["NO_PROXY"] == value
    assert os.environ["no_proxy"] == value


def test_loopback_still_honors_an_explicit_no_proxy_list(tmp_path, monkeypatch):
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(size)
            body = b'{"choices":[{"message":{"role":"assistant","content":"local"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            seen.append(self.path)

        def log_message(self, fmt: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config_path = tmp_path / "gateway.yaml"
    provider = {
        "base_url": f"http://127.0.0.1:{port}/v1",
        "model": "local-v1",
        "api_key_env": "UNUSED_PROXY_TEST_KEY",
        "connect_timeout": 0.4,
        "read_timeout": 0.4,
        "total_timeout": 0.8,
    }
    config_path.write_text(
        yaml.safe_dump(
            {
                "models": {"cheap": provider, "strong": provider},
                "calibration": {
                    "artifact": str(tmp_path / "missing.json"),
                    "allowed_epsilons": [0.02],
                    "default_epsilon": 0.02,
                },
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key")
    )
    for key, proxy in (
        ("HTTP_PROXY", "http://127.0.0.1:1"),
        ("http_proxy", "http://127.0.0.1:1"),
        ("HTTPS_PROXY", "http://127.0.0.1:1"),
        ("https_proxy", "http://127.0.0.1:1"),
        ("ALL_PROXY", "http://127.0.0.1:1"),
        ("all_proxy", "http://127.0.0.1:1"),
    ):
        monkeypatch.setenv(key, proxy)
    try:
        monkeypatch.setenv("NO_PROXY", "[::1]")
        monkeypatch.setenv("no_proxy", "[::1]")
        with TestClient(create_app(settings)) as client:
            blocked = client.post("/v1/chat/completions", json=_messages("Hi"), headers=AUTH)
        assert blocked.status_code != 200
        assert seen == []

        monkeypatch.setenv("NO_PROXY", "127.0.0.1,[::1]")
        monkeypatch.setenv("no_proxy", "127.0.0.1,[::1]")
        with TestClient(create_app(settings)) as client:
            allowed = client.post("/v1/chat/completions", json=_messages("Hi"), headers=AUTH)
        assert allowed.status_code == 200
        assert allowed.json()["choices"][0]["message"]["content"] == "local"
        assert seen == ["/v1/chat/completions"]
    finally:
        server.shutdown()
        server.server_close()


def test_base_url_query_and_fragment_stay_out_of_the_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    data = yaml.safe_load(settings.config_file.read_text(encoding="utf-8"))
    data["models"]["cheap"]["base_url"] = "https://cheap.test/v1?api-version=2024-02-01"
    data["models"]["strong"]["base_url"] = "https://strong.test/v1#frag"
    settings.config_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    seen: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        body = json.loads(request.content)
        return httpx.Response(200, json=_completion(body["model"]))

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        cheap = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
        strong = client.post(
            "/v1/chat/completions",
            json=_messages("Hello"),
            headers={**AUTH, "x-certiroute-mode": "strong"},
        )
    assert cheap.status_code == 200 and strong.status_code == 200
    assert seen == [
        "https://cheap.test/v1/chat/completions?api-version=2024-02-01",
        "https://strong.test/v1/chat/completions",
    ]


def test_fingerprint_sees_zero_width_space_and_fullwidth_plus(tmp_path):
    config = _learned_config(tmp_path)
    base = "What is the sum of twelve and twenty?"
    spaced = "What   is the  sum of twelve and twenty?"
    zwsp = "What is the sum of twe\u200blve and twenty?"
    ascii_plus = "How many items is 2+2?"
    wide_plus = "How many items is 2\uff0b2?"

    def signature(text: str):
        return prompt_signature(_messages(text))

    assert overlaps(signature(base), signature(spaced))
    assert overlaps(signature(base), signature(zwsp))
    assert overlaps(signature(ascii_plus), signature(wide_plus))

    def row(text: str, *, cheap: float) -> CalibrationRow:
        return CalibrationRow(request=_messages(text), q_strong=1, q_cheap=cheap)

    with pytest.raises(ValueError, match="near-duplicate"):
        fit_router(
            [row(base, cheap=1), row("What is three times four?", cheap=0), row(zwsp, cheap=1)],
            config,
            "b" * 64,
        )
    with pytest.raises(ValueError, match="near-duplicate"):
        fit_router(
            [
                row(ascii_plus, cheap=1),
                row("Other question here", cheap=0),
                row(wide_plus, cheap=1),
            ],
            config,
            "c" * 64,
        )

    weights = fit_router(
        [row(base, cheap=1), row("What is three times four?", cheap=0)], config, "d" * 64
    )
    save_weights(weights, config.router.artifact)
    provenance = DataProvenance(
        sources=["synthetic-review"], sha256="e" * 64, collected_at=datetime.now(UTC)
    )
    with pytest.raises(ValueError, match="overlaps router training"):
        build_artifact([row(base, cheap=1)], config, provenance)
    with pytest.raises(ValueError, match="overlaps router training"):
        build_artifact([row(zwsp, cheap=1)], config, provenance)


def test_seed_changes_provenance_only_and_shares_one_model_hash(tmp_path):
    config = _learned_config(tmp_path)
    rows = [
        CalibrationRow(request=_messages("Add two and two"), q_strong=1, q_cheap=1),
        CalibrationRow(request=_messages("Explain a long proof"), q_strong=1, q_cheap=0),
    ]
    first = fit_router(rows, config, "a" * 64, seed=1, iterations=200)
    second = fit_router(rows, config, "a" * 64, seed=2, iterations=200)
    assert first.coefficients == second.coefficients
    assert first.intercept == second.intercept
    assert first.seed == 1 and second.seed == 2
    assert first.sha256 == second.sha256
    help_text = subprocess.run(
        [sys.executable, "-m", "eval.fit_router", "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=Path(__file__).resolve().parents[1],
    ).stdout
    assert "provenance" in help_text
    assert "coefficients" in help_text
    assert "hash" in help_text
    # Published weights hashed the seed. They must keep loading.
    published = LearnedWeights.model_validate_json(
        Path("results/offline-learned/router.json").read_bytes()
    )
    assert published.seed == 42


def test_published_local_key_cannot_be_configured_as_the_api_key(monkeypatch):
    monkeypatch.delenv("CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY", raising=False)
    monkeypatch.setenv("CERTIROUTE_API_KEY", INSECURE_LOCAL_API_KEY)
    with pytest.raises(ValidationError, match="published"):
        Settings(_env_file=None)
    with pytest.raises(ValidationError, match="published"):
        Settings(_env_file=None, api_key=SecretStr(INSECURE_LOCAL_API_KEY))


def test_fail_closed_auth_and_explicit_insecure_opt_in(monkeypatch, caplog):
    monkeypatch.delenv("CERTIROUTE_API_KEY", raising=False)
    monkeypatch.delenv("CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY", raising=False)
    unset = Settings(_env_file=None, config_file=Path("configs/gateway.yaml"))
    assert unset.resolved_api_key() is None

    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion("strong-v1"))

    with TestClient(create_app(unset, transport=httpx.MockTransport(upstream))) as client:
        assert client.get("/v1/models").status_code == 401
        published = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"}
        )
        assert published.status_code == 401
        assert published.json()["error"]["code"] == "api_key_not_configured"

    monkeypatch.setenv("CERTIROUTE_API_KEY", "configured-key")
    configured = Settings(_env_file=None, config_file=Path("configs/gateway.yaml"))
    with TestClient(create_app(configured, transport=httpx.MockTransport(upstream))) as client:
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get(
                "/v1/models", headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"}
            ).status_code
            == 401
        )
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer configured-key"}).status_code
            == 200
        )

    monkeypatch.delenv("CERTIROUTE_API_KEY", raising=False)
    monkeypatch.setenv("CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY", "1")
    caplog.set_level(logging.WARNING, logger="certiroute.gateway.app")
    opted = Settings(_env_file=None, config_file=Path("configs/gateway.yaml"))
    with TestClient(create_app(opted, transport=httpx.MockTransport(upstream))) as client:
        assert (
            client.get(
                "/v1/models", headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"}
            ).status_code
            == 200
        )
    assert any("INSECURE LOCAL KEY" in record.message for record in caplog.records)
