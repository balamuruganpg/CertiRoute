"""Round 53 fixes: the gateway parses the chat request body strictly.

FastAPI read the body with ``json.loads``. A repeated key kept its last value, so a
second ``model`` turned auto into the explicit cheap bypass, and a second ``stream``
or nested ``content`` changed what was forwarded. ``NaN``, ``Infinity``, ``1e999``
and lone surrogates parsed, then the upstream request could not be encoded and the
gateway answered 500. A non-boolean ``stream`` such as ``"yes"`` or ``1`` was
coerced to true and forwarded as ``stream: true``.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    save_artifact,
)
from certiroute.config import Settings, load_config
from certiroute.gateway.app import create_app

GATEWAY_KEY = "gateway-" + "test-key"
AUTH = {"Authorization": f"Bearer {GATEWAY_KEY}", "Content-Type": "application/json"}
# length_v1 score 1 / (1 + 1500 / 1000) = 0.4, below the calibrated threshold 0.5.
LONG = "x" * 1500
HI = '{"role":"user","content":"Hi"}'
DUP_MODEL = '{"model":"certiroute/auto","model":"certiroute/cheap","messages":[' + HI + "]}"
SSE = b'data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\ndata: [DONE]\n\n'


def _payload(text: str) -> dict[str, object]:
    return {"model": "certiroute/auto", "messages": [{"role": "user", "content": text}]}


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


@pytest.fixture
def gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, list[dict[str, object]]]:
    fields = {
        "models": {
            tier: {
                "base_url": f"https://{tier}.test/v1",
                "model": f"{tier}-v1",
                "api_key_env": f"TEST_{tier.upper()}_KEY",
            }
            for tier in ("cheap", "strong")
        },
        "calibration": {
            "artifact": str(tmp_path / "calibration.json"),
            "allowed_epsilons": [0.01, 0.02],
            "default_epsilon": 0.02,
        },
        "router": {"kind": "length_v1"},
    }
    config_path = tmp_path / "gateway.yaml"
    config_path.write_text(yaml.safe_dump(fields), encoding="utf-8")
    config = load_config(config_path)
    rows = [CalibrationRow(request=_payload(f"s-{i}"), q_strong=1, q_cheap=1) for i in range(100)]
    rows += [
        CalibrationRow(request=_payload(f"h-{i:03d}".ljust(1000, "x")), q_strong=1, q_cheap=0)
        for i in range(20)
    ]
    provenance = DataProvenance(
        sources=["synthetic-test-only"], sha256="a" * 64, collected_at=datetime.now(UTC)
    )
    artifact = build_artifact(rows, config, provenance)
    assert artifact.lambda_by_epsilon["0.02"] == 0.5
    save_artifact(artifact, config.calibration.artifact)
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = Settings(_env_file=None, config_file=config_path, api_key=SecretStr(GATEWAY_KEY))
    calls: list[dict[str, object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if body.get("stream") is True:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=SSE)
        return httpx.Response(200, json=_completion(str(body["model"])))

    app = create_app(settings, transport=httpx.MockTransport(upstream))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, calls


def _post(
    gateway: tuple[TestClient, list[dict[str, object]]],
    body: bytes,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    client, _ = gateway
    return client.post("/v1/chat/completions", content=body, headers=headers or AUTH)


def _assert_json_invalid(response: httpx.Response, error: str) -> None:
    assert response.status_code == 422
    (detail,) = response.json()["detail"]
    assert (detail["type"], detail["ctx"]) == ("json_invalid", {"error": error})


# -- duplicate keys (review r3#5) -----------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        DUP_MODEL,
        '{"model":"certiroute/cheap","model":"certiroute/auto","messages":[' + HI + "]}",
        '{"model":"certiroute/auto","messages":[' + HI + '],"stream":false,"stream":true}',
        '{"model":"certiroute/auto","messages":[' + HI + '],"messages":[' + HI + "]}",
        '{"messages":[{"role":"user","content":"' + LONG + '","content":"Hi"}]}',
        '{"messages":[{"role":"system","role":"user","content":"Hi"}]}',
        '{"messages":[' + HI + '],"temperature":0,"temperature":0.7}',
        '{"messages":[' + HI + '],"metadata":{"a":1,"a":2}}',
    ],
    ids=[
        "model_auto_then_cheap",
        "model_cheap_then_auto",
        "stream",
        "messages",
        "nested_content",
        "nested_role",
        "temperature",
        "extra_nested",
    ],
)
def test_duplicate_key_is_rejected_before_routing(gateway, body: str) -> None:
    response = _post(gateway, body.encode())
    _assert_json_invalid(response, "Duplicate object key")
    assert "x-certiroute-tier" not in response.headers
    assert gateway[1] == []


def test_duplicate_model_used_to_take_the_explicit_cheap_bypass(gateway) -> None:
    # Before the fix: HTTP 200, tier cheap, reason explicit_bypass.
    assert _post(gateway, DUP_MODEL.encode()).status_code == 422
    # The first value alone is a calibrated auto request; the last alone is a bypass.
    client, calls = gateway
    auto = client.post("/v1/chat/completions", json=_payload("Hi"), headers=AUTH)
    assert (auto.headers["x-certiroute-tier"], auto.headers["x-certiroute-reason"]) == (
        "cheap",
        "calibrated",
    )
    long = client.post("/v1/chat/completions", json=_payload(LONG), headers=AUTH)
    assert long.headers["x-certiroute-tier"] == "strong"
    assert [call["model"] for call in calls] == ["cheap-v1", "strong-v1"]


# -- lone surrogates (review r4#3) ----------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        r'{"messages":[{"role":"user","content":"\uD800"}]}',
        r'{"messages":[{"role":"user","content":"\uDC00"}]}',
        r'{"messages":[{"role":"user","content":"hi\uD800there"}]}',
        r'{"messages":[{"role":"user","content":"\uDE00\uD83D"}]}',
        r'{"messages":[{"role":"user","content":"Hi"}],"user":"\uD800"}',
        r'{"messages":[{"role":"user","content":"Hi"}],"\uD800":1}',
    ],
    ids=["high", "low", "embedded", "reversed_pair", "extra_value", "extra_key"],
)
def test_lone_surrogate_escape_is_rejected_not_500(gateway, body: str) -> None:
    response = _post(gateway, body.encode())
    _assert_json_invalid(response, "Unpaired UTF-16 surrogate")
    assert gateway[1] == []


@pytest.mark.parametrize(
    "body",
    [
        b'{"messages":[{"role":"user","content":"\xed\xa0\x80"}]}',
        b'{"messages":[{"role":"user","content":"Hi"}],"\xed\xb0\x80":1}',
    ],
    ids=["value", "key"],
)
def test_raw_surrogate_bytes_are_rejected_not_500(gateway, body: bytes) -> None:
    # json.loads decodes bytes with "surrogatepass"; these used to reach httpx and 500.
    response = _post(gateway, body)
    assert response.status_code == 400
    assert response.json() == {"detail": "There was an error parsing the body"}
    assert gateway[1] == []


def test_invalid_utf8_body_keeps_its_400(gateway) -> None:
    response = _post(gateway, b'{"messages":[{"role":"user","content":"\xff"}]}')
    assert response.status_code == 400
    assert gateway[1] == []


# -- non-finite numbers (review r4#4) -------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        '"temperature":NaN',
        '"max_tokens":Infinity',
        '"top_p":-Infinity',
        '"foo":NaN',
        '"foo":1e999',
        '"temperature":-1e400',
        '"metadata":{"score":[1,NaN]}',
    ],
    ids=[
        "nan",
        "infinity",
        "negative_infinity",
        "extra",
        "overflow",
        "negative_overflow",
        "nested",
    ],
)
def test_non_finite_number_is_rejected_not_500(gateway, extra: str) -> None:
    response = _post(gateway, ('{"messages":[' + HI + "]," + extra + "}").encode())
    _assert_json_invalid(response, "Non-finite number")
    assert gateway[1] == []


def test_text_nan_is_still_a_prompt(gateway) -> None:
    client, calls = gateway
    response = client.post("/v1/chat/completions", json=_payload("NaN"), headers=AUTH)
    assert response.status_code == 200
    assert response.headers["x-certiroute-reason"] == "calibrated"
    assert calls[0]["messages"] == [{"role": "user", "content": "NaN"}]


# -- stream must be a JSON boolean ----------------------------------------------


@pytest.mark.parametrize(
    "value", ['"yes"', '"true"', '"on"', '"1"', "1", "1.0", "0", '"false"', "null"]
)
def test_non_boolean_stream_is_rejected(gateway, value: str) -> None:
    # Lax bool turned "yes", "on", 1 and 1.0 into true and forwarded stream: true.
    response = _post(gateway, ('{"messages":[' + HI + '],"stream":' + value + "}").encode())
    assert response.status_code == 422
    (detail,) = response.json()["detail"]
    assert (detail["type"], detail["loc"]) == ("bool_type", ["body", "stream"])
    assert gateway[1] == []


def test_boolean_stream_values_still_work(gateway) -> None:
    client, calls = gateway
    streamed = client.post(
        "/v1/chat/completions", json={**_payload("Hi"), "stream": True}, headers=AUTH
    )
    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert b'"content":"Hi"' in streamed.content
    plain = client.post(
        "/v1/chat/completions", json={**_payload("Hi"), "stream": False}, headers=AUTH
    )
    assert plain.status_code == 200
    assert plain.json()["model"] == "cheap-v1"
    assert [call["stream"] for call in calls] == [True, False]


# -- controls: honest bodies and encodings ----------------------------------------


def test_surrogate_pair_emoji_still_routes(gateway) -> None:
    response = _post(
        gateway,
        b'{"model":"certiroute/auto","messages":[{"role":"user","content":"\\uD83D\\uDE00"}]}',
    )
    assert response.status_code == 200
    assert response.headers["x-certiroute-reason"] == "calibrated"
    assert gateway[1][0]["messages"] == [{"role": "user", "content": "\U0001f600"}]


@pytest.mark.parametrize(
    ("encoding", "prefix"),
    [("utf-8", b""), ("utf-8", b"\xef\xbb\xbf"), ("utf-16", b""), ("utf-32-le", b"")],
    ids=["utf8", "utf8_bom", "utf16", "utf32le"],
)
def test_encodings_json_loads_accepted_still_parse(gateway, encoding: str, prefix: bytes) -> None:
    body = prefix + json.dumps(_payload("Hi")).encode(encoding)
    response = _post(gateway, body)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert gateway[1][0]["messages"] == [{"role": "user", "content": "Hi"}]


@pytest.mark.parametrize(
    "content_type", ["application/json; charset=utf-8", "application/vnd.test+json"]
)
def test_json_content_type_variants_are_strict_too(gateway, content_type: str) -> None:
    body = DUP_MODEL.encode()
    headers = {"Authorization": AUTH["Authorization"], "Content-Type": content_type}
    _assert_json_invalid(_post(gateway, body, headers), "Duplicate object key")
    honest = json.dumps(_payload("Hi")).encode()
    assert _post(gateway, honest, headers).headers["x-certiroute-reason"] == "calibrated"


def test_honest_extras_are_forwarded_unchanged(gateway) -> None:
    client, calls = gateway
    body = {**_payload("Hi"), "metadata": {"a": [1, 2.5, None, True, "é"]}, "n": 1}
    response = client.post("/v1/chat/completions", json=body, headers=AUTH)
    assert response.status_code == 200
    # An unknown option leaves calibrated scope; the value itself is untouched.
    assert response.headers["x-certiroute-reason"] == "out_of_scope"
    assert calls[0]["metadata"] == {"a": [1, 2.5, None, True, "é"]}


def test_auth_still_checked_for_valid_bodies(gateway) -> None:
    client, calls = gateway
    response = client.post(
        "/v1/chat/completions",
        json=_payload("Hi"),
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    # Body parsing runs before the handler, as it already did for truncated JSON.
    duplicate = DUP_MODEL.encode()
    for body in (duplicate, b'{"model":'):
        rejected = client.post(
            "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"}
        )
        assert rejected.status_code == 422
    assert calls == []


def test_other_routes_are_unaffected(gateway) -> None:
    client, _ = gateway
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/v1/models", headers=AUTH).status_code == 200
    schema = client.get("/openapi.json").json()
    properties = schema["components"]["schemas"]["ChatRequest"]["properties"]
    assert properties["stream"]["type"] == "boolean"


# -- parser unit ------------------------------------------------------------------


def test_parse_request_body_rules() -> None:
    from certiroute.gateway.schemas import parse_request_body
    from certiroute.strict_json import JSONDecodeError

    assert parse_request_body(b'{"a":1}') == {"a": 1}
    assert parse_request_body(b"\xef\xbb\xbf" + b'{"a":1}') == {"a": 1}
    assert parse_request_body('{"a":"é"}'.encode("utf-16")) == {"a": "é"}
    for bad in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":1e999}', b'{"a":"\\ud800"}'):
        with pytest.raises(JSONDecodeError):
            parse_request_body(bad)
    # A second BOM is text, not an encoding mark.
    with pytest.raises(JSONDecodeError):
        parse_request_body(b"\xef\xbb\xbf\xef\xbb\xbf{}")
    with pytest.raises(UnicodeDecodeError):
        parse_request_body(b'{"a":"\xed\xa0\x80"}')
