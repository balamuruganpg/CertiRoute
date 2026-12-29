"""Regressions for the completion-validation findings in the Grok reviews of 29 Dec 2026.

The gateway forwards upstream SSE bytes unchanged once the collected stream passes
validation, so the validator must see every field a lenient or first-key-wins
client could read. Synthetic fixtures only; no provider is called.
"""

import json
from datetime import UTC, datetime

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute import strict_json
from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    save_artifact,
)
from certiroute.config import Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.providers.openai_compat import (
    _chunk_is_completion_start,
    accepts_nonstream_completion,
    load_completion_json,
)

AUTH = {"Authorization": "Bearer gateway-" + "test-key"}
TEXT_EVENT = b'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
DONE = b"data: [DONE]\n\n"
CLEAN = TEXT_EVENT + DONE


def _data(payload: str) -> bytes:
    return b"data: " + payload.encode() + b"\n\n" + DONE


# Each body reproduced as accepted (HTTP 200, bytes replayed) before this round.
REJECTED_STREAMS = {
    # Review 1 #2: duplicate keys; the validator saw the last value, a first-wins
    # client sees the tool call.
    "duplicate_choices": _data(
        '{"choices":[{"delta":{"content":"Hi","tool_calls":[{"id":"x"}]}}],'
        '"choices":[{"delta":{"content":"Hi"}}]}'
    ),
    "duplicate_delta": _data(
        '{"choices":[{"delta":{"tool_calls":[{"id":"x"}]},"delta":{"content":"Hi"}}]}'
    ),
    "duplicate_finish_reason": _data(
        '{"choices":[{"delta":{"content":"Hi"},"finish_reason":"tool_calls",'
        '"finish_reason":"stop"}]}'
    ),
    "case_folded_duplicate_choices": _data(
        '{"Choices":[{"delta":{"tool_calls":[{"id":"x"}]}}],"choices":[{"delta":{"content":"Hi"}}]}'
    ),
    # Review 3 #1: tool-call finish reasons in other spellings.
    "finish_Tool_Calls": _data(
        '{"choices":[{"delta":{"content":"Hi"},"finish_reason":"Tool_Calls"}]}'
    ),
    "finish_TOOL-CALLS": _data(
        '{"choices":[{"delta":{"content":"Hi"},"finish_reason":"TOOL-CALLS"}]}'
    ),
    "finish_padded_function_call": _data(
        '{"choices":[{"delta":{"content":"Hi"},"finish_reason":" function_call "}]}'
    ),
    "finish_error": _data('{"choices":[{"delta":{"content":"Hi"},"finish_reason":"error"}]}'),
    # Review 4 #1: choice-level tool-call keys in other spellings.
    "choice_Tool_Calls": _data(
        '{"choices":[{"delta":{"content":"Hi"},"Tool_Calls":[{"id":"x"}]}]}'
    ),
    "choice_tool-calls": _data(
        '{"choices":[{"delta":{"content":"Hi"},"tool-calls":[{"id":"x"}]}]}'
    ),
    "choice_functionCall": _data(
        '{"choices":[{"delta":{"content":"Hi"},"functionCall":{"name":"f"}}]}'
    ),
    "top_level_TOOL_CALLS": _data(
        '{"choices":[{"delta":{"content":"Hi"}}],"TOOL_CALLS":[{"id":"x"}]}'
    ),
    # Review 4 #2: error event names in other cases or field spellings.
    "event_Error": b"event: Error\n" + CLEAN,
    "event_ERROR_no_space": b"event:ERROR\n" + CLEAN,
    "Event_field_error": b"Event: error\n" + CLEAN,
    # Review 6 #1: error objects under other key spellings.
    "top_level_Error": _data('{"choices":[{"delta":{"content":"Hi"}}],"Error":{"message":"x"}}'),
    "top_level_errors": _data(
        '{"choices":[{"delta":{"content":"Hi"}}],"errors":[{"message":"x"}]}'
    ),
    "choice_ERROR": _data('{"choices":[{"delta":{"content":"Hi"},"ERROR":{"message":"x"}}]}'),
    # Review 7 #3: a later event field renaming an error event, in either order.
    "event_error_then_message": b"event: error\nevent: message\n" + CLEAN,
    "event_message_then_error": b"event: message\nevent: error\n" + CLEAN,
    # Review 7 #4: tool-call key spellings in SSE comments.
    "comment_Tool_Calls": b': {"Tool_Calls":[{"id":"x"}]}\n' + CLEAN,
    "comment_function_call": b": function_call follows\n" + CLEAN,
    # Review 8 #1: tool calls in id, retry and unknown fields.
    "id_tool_calls": b'id: {"tool_calls":[{"id":"x"}]}\n' + CLEAN,
    "retry_tool_calls": b"retry: tool_calls\n" + CLEAN,
    "unknown_field_function_call": b'x-extra: {"function_call":{"name":"f"}}\n' + CLEAN,
    "Data_field_tool_calls": b'Data: {"choices":[{"delta":{"tool_calls":[{"id":"x"}]}}]}\n' + CLEAN,
    # Strict decoding: values the gateway cannot re-encode or a parser may read differently.
    "lone_surrogate_content": _data('{"choices":[{"delta":{"content":"\\ud800"}}]}'),
    "nan_field": _data('{"choices":[{"delta":{"content":"Hi"}}],"x":NaN}'),
    "overflowing_number": _data('{"choices":[{"delta":{"content":"Hi"}}],"x":1e999}'),
}

ACCEPTED_STREAMS = {
    "clean": CLEAN,
    "keep_alive_id_and_message_event": b": keep-alive\nid: chatcmpl-1\nevent: message\n" + CLEAN,
    "tool_words_inside_text": _data(
        '{"choices":[{"delta":{"content":"set tool_calls or function_call"},'
        '"finish_reason":"stop"}]}'
    ),
    "null_error_field": _data('{"choices":[{"delta":{"content":"Hi"}}],"error":null}'),
    "text_finish_reasons": TEXT_EVENT
    + _data('{"choices":[{"delta":{},"finish_reason":"length"}]}'),
}


@pytest.mark.parametrize("body", REJECTED_STREAMS.values(), ids=REJECTED_STREAMS.keys())
def test_stream_rejects_fields_a_lenient_client_could_read(body: bytes) -> None:
    assert _chunk_is_completion_start(body, allow_eof_dispatch=True) is False
    assert _chunk_is_completion_start(body, first_chunk=True) is False


@pytest.mark.parametrize("body", ACCEPTED_STREAMS.values(), ids=ACCEPTED_STREAMS.keys())
def test_stream_still_accepts_plain_text_completions(body: bytes) -> None:
    assert _chunk_is_completion_start(body, allow_eof_dispatch=True) is True


@pytest.mark.parametrize(
    "later",
    [
        b"event: Error\n" + TEXT_EVENT,
        b'id: {"Tool_Calls":[1]}\n' + TEXT_EVENT,
        _data('{"choices":[{"delta":{"content":"a"},"delta":{"content":"b"}}]}')[: -len(DONE)],
    ],
    ids=["error_event", "id_tool_call", "duplicate_key"],
)
def test_full_stream_check_rejects_a_bad_later_event(later: bytes) -> None:
    body = TEXT_EVENT + later + DONE
    # The first-chunk check stops at the first text event; the collected body is
    # validated as a whole before the gateway forwards any byte.
    assert _chunk_is_completion_start(body, first_chunk=True) is True
    assert _chunk_is_completion_start(body, allow_eof_dispatch=True) is False


def _completion(**choice: object) -> dict[str, object]:
    return {
        "choices": [
            {"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop", **choice}
        ]
    }


@pytest.mark.parametrize(
    "data",
    [
        _completion(finish_reason="Tool_Calls"),
        _completion(finish_reason="FUNCTION-CALL"),
        _completion(finish_reason="error"),
        _completion(Tool_Calls=[{"id": "x"}]),
        _completion(ERROR={"message": "x"}),
        {**_completion(), "Error": {"message": "x"}},
        {**_completion(), "errors": [{"message": "x"}]},
        {**_completion(), "tool-use": [{"id": "x"}]},
    ],
    ids=[
        "finish_Tool_Calls",
        "finish_FUNCTION-CALL",
        "finish_error",
        "choice_Tool_Calls",
        "choice_ERROR",
        "top_Error",
        "top_errors",
        "top_tool-use",
    ],
)
def test_nonstream_rejects_tool_and_error_spellings(data: dict[str, object]) -> None:
    assert accepts_nonstream_completion(data) is False


def test_nonstream_controls_stay_accepted() -> None:
    assert accepts_nonstream_completion(_completion()) is True
    assert accepts_nonstream_completion({**_completion(), "error": None}) is True
    text = _completion()
    text["choices"][0]["message"]["content"] = "tool_calls is a word here"  # type: ignore[index]
    assert accepts_nonstream_completion(text) is True


@pytest.mark.parametrize(
    "text",
    [
        '{"choices":[],"choices":[]}',
        '{"a_b":1,"A-B":2}',
        '{"x":NaN}',
        '{"x":-Infinity}',
        '{"x":1e999}',
        '{"x":"\\ud800"}',
        '{"\\udc00":1}',
        "﻿{}",
    ],
    ids=[
        "duplicate",
        "folded_duplicate",
        "nan",
        "infinity",
        "overflow",
        "value_surrogate",
        "key_surrogate",
        "bom",
    ],
)
def test_completion_json_rejects_ambiguous_documents(text: str) -> None:
    with pytest.raises(json.JSONDecodeError):
        load_completion_json(text)
    with pytest.raises(ValueError):
        load_completion_json(text.encode("utf-8", "surrogatepass"))


def test_strict_json_folds_keys_only_when_asked() -> None:
    assert strict_json.loads('{"a_b":1,"A-B":2}') == {"a_b": 1, "A-B": 2}
    with pytest.raises(json.JSONDecodeError, match="Duplicate"):
        strict_json.loads('{"a":1,"a":2}')
    with pytest.raises(json.JSONDecodeError, match="Invalid UTF-8"):
        strict_json.loads(b'{"a":"\xff"}')
    assert strict_json.folded_key("Tool_Calls​") == "toolcalls"
    assert load_completion_json('{"x":[1,2.5,"\\ud83d\\ude00"]}') == {"x": [1, 2.5, "\U0001f600"]}


# -- gateway end to end ---------------------------------------------------------


def _payload(text: str = "Hi", **kwargs: object) -> dict[str, object]:
    return {"model": "certiroute/auto", "messages": [{"role": "user", "content": text}], **kwargs}


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    config_path = tmp_path / "gateway.yaml"
    artifact_path = tmp_path / "calibration.json"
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
                    "artifact": str(artifact_path),
                    "allowed_epsilons": [0.01, 0.02],
                    "default_epsilon": 0.02,
                },
                "router": {"kind": "length_v1"},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    rows = [
        CalibrationRow(request=_payload(f"short-{i}"), q_strong=1, q_cheap=1) for i in range(100)
    ]
    rows += [
        CalibrationRow(request=_payload(f"hard-{i:03d}".ljust(1000, "x")), q_strong=1, q_cheap=0)
        for i in range(20)
    ]
    provenance = DataProvenance(
        sources=["synthetic-test-only"], sha256="a" * 64, collected_at=datetime.now(UTC)
    )
    save_artifact(build_artifact(rows, config, provenance), artifact_path)
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    return Settings(_env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key"))


def _sse(body: bytes) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


@pytest.mark.parametrize(
    "bad",
    [
        REJECTED_STREAMS["duplicate_delta"],
        REJECTED_STREAMS["event_error_then_message"],
        REJECTED_STREAMS["id_tool_calls"],
        TEXT_EVENT + b"event: Error\n" + TEXT_EVENT + DONE,
    ],
    ids=["duplicate_delta", "renamed_error_event", "id_tool_call", "later_error_event"],
)
def test_gateway_falls_back_and_never_replays_a_rejected_cheap_stream(settings, bad) -> None:
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "cheap-v1":
            return _sse(bad)
        return _sse(b'data: {"choices":[{"delta":{"content":"from strong"}}]}\n\n' + DONE)

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/chat/completions", json=_payload(stream=True), headers=AUTH)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert "from strong" in response.text
    for marker in ("tool_calls", "Tool_Calls", "event: error", "event: Error"):
        assert marker not in response.text
    assert calls == ["cheap-v1", "strong-v1"]


def test_gateway_rejects_a_bad_explicit_strong_stream_before_any_byte(settings) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return _sse(REJECTED_STREAMS["comment_Tool_Calls"])

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={**_payload(stream=True), "model": "certiroute/strong"},
            headers=AUTH,
        )
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"
    assert "Tool_Calls" not in response.text


@pytest.mark.parametrize(
    "body",
    [
        b'{"choices":[{"message":{"role":"assistant","content":"Hi","tool_calls":[{"id":"x"}]},'
        b'"finish_reason":"stop"}],"choices":[{"message":{"role":"assistant","content":"Hi"},'
        b'"finish_reason":"stop"}]}',
        b'{"choices":[{"message":{"role":"assistant","content":"\\ud800"},"finish_reason":"stop"}]}',
    ],
    ids=["duplicate_choices", "lone_surrogate"],
)
def test_gateway_falls_back_on_an_ambiguous_cheap_completion(settings, body) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        if model == "cheap-v1":
            return httpx.Response(200, headers={"content-type": "application/json"}, content=body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ]
            },
        )

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
