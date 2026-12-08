"""Regressions for the round-40 provider review."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute.config import ProviderConfig, Settings
from certiroute.gateway.app import create_app
from certiroute.providers.base import ProviderError
from certiroute.providers.openai_compat import OpenAICompatProvider

AUTH = {"Authorization": "Bearer gateway-test-key"}
MARKER = "UPSTREAM_SECRET_MARKER"
CHEAP_FRAME = b'data: {"choices":[{"delta":{"content":"CHEAP_TOKEN"}}]}\n\ndata: [DONE]\n\n'
STRONG_FRAME = b'data: {"choices":[{"delta":{"content":"STRONG_TOKEN"}}]}\n\ndata: [DONE]\n\n'
HI_FRAME = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
PARTIAL = b'data: {"choices":[{"delta":{"content":"hel"'


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


class _CloseFails(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def __aiter__(self):
        yield self._body

    async def aclose(self) -> None:
        raise httpx.CloseError(f"{MARKER} close failed")


def _completion(content: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _settings(tmp_path: Path) -> Settings:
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
                    "artifact": str(tmp_path / "calibration.json"),
                    "allowed_epsilons": [1.0],
                    "default_epsilon": 1.0,
                },
                "router": {"kind": "length_v1", "length_scale": 1000},
            }
        ),
        encoding="utf-8",
    )
    return Settings(_env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key"))


def _post(settings: Settings, upstream, *, stream: bool, user: str | None = None):
    body: dict[str, object] = {
        "model": "certiroute/auto",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": stream,
    }
    if user is not None:
        body["user"] = user
    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        return client.post(
            "/v1/chat/completions",
            json=body,
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )


def _provider_config() -> ProviderConfig:
    return ProviderConfig(
        base_url="https://cheap.test/v1",
        model="cheap-v1",
        api_key_env="TEST_CHEAP_KEY",
    )


def _chat_direct(handler) -> None:
    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = OpenAICompatProvider(_provider_config(), client, "cheap-secret")
            await provider.chat(
                {
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": False,
                    "user": "alice",
                }
            )

    asyncio.run(run())


def test_close_error_does_not_replace_the_mapped_upstream_status():
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            500,
            headers={"content-type": "text/plain"},
            stream=_CloseFails(f"{MARKER}-body".encode()),
        )

    with pytest.raises(ProviderError) as caught:
        _chat_direct(handler)
    error = caught.value
    assert str(error) == "Upstream returned HTTP 500."
    assert error.status_code == 502
    assert MARKER not in str(error)
    assert not isinstance(error.__cause__, httpx.CloseError)
    assert not isinstance(error.__context__, httpx.CloseError)


def test_successful_close_still_maps_upstream_http_500():
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(500, content=f"{MARKER}-body".encode())

    with pytest.raises(ProviderError) as caught:
        _chat_direct(handler)
    error = caught.value
    assert str(error) == "Upstream returned HTTP 500."
    assert error.status_code == 502
    assert MARKER not in str(error)


def test_close_error_on_cheap_still_falls_back_without_the_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "cheap-v1":
            return httpx.Response(
                500,
                headers={"content-type": "text/plain"},
                stream=_CloseFails(f"{MARKER}-body".encode()),
            )
        return httpx.Response(200, json=_completion("STRONG_TOKEN"))

    response = _post(_settings(tmp_path), upstream, stream=False, user="alice")
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.json()["choices"][0]["message"]["content"] == "STRONG_TOKEN"
    assert MARKER not in response.text
    assert "Internal Server Error" not in response.text
    assert calls == ["cheap-v1", "strong-v1"]


def _text_frame(content: str, *, ensure_ascii: bool) -> bytes:
    payload = {"choices": [{"delta": {"content": content}}]}
    return f"data: {json.dumps(payload, ensure_ascii=ensure_ascii)}\n\n".encode()


@pytest.mark.parametrize(
    "separator",
    [
        pytest.param("\u2028", id="u2028"),
        pytest.param("\u2029", id="u2029"),
        pytest.param("\u0085", id="u0085"),
    ],
)
def test_unicode_separators_inside_sse_json_stay_on_cheap(tmp_path, monkeypatch, separator):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    frame = _text_frame(f"hello{separator}world", ensure_ascii=False)
    assert separator.encode("utf-8") in frame
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        body = frame if model == "cheap-v1" else STRONG_FRAME
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Chunks([body])
        )

    response = _post(_settings(tmp_path), upstream, stream=True)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert calls == ["cheap-v1"]
    assert response.content == frame


def test_escaped_line_separator_stays_on_cheap(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    frame = _text_frame("hello\u2028world", ensure_ascii=True)
    assert b"\\u2028" in frame
    assert "\u2028".encode() not in frame
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        body = frame if model == "cheap-v1" else STRONG_FRAME
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Chunks([body])
        )

    response = _post(_settings(tmp_path), upstream, stream=True)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert calls == ["cheap-v1"]
    assert response.content == frame


@pytest.mark.parametrize(
    ("content_type", "stays_cheap"),
    [
        ("text/event-stream", True),
        ("text/event-stream; charset=utf-8", True),
        ("Text/Event-Stream", True),
        ("TEXT/EVENT-STREAM", True),
        ("Text/Event-Stream; charset=UTF-8", True),
        (None, False),
        ("text/plain", False),
    ],
)
def test_sse_content_type_comparison_is_case_insensitive(
    tmp_path, monkeypatch, content_type, stays_cheap
):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "cheap-v1":
            headers = {} if content_type is None else {"content-type": content_type}
            return httpx.Response(200, headers=headers, stream=_Chunks([CHEAP_FRAME]))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Chunks([STRONG_FRAME])
        )

    response = _post(_settings(tmp_path), upstream, stream=True)
    assert response.status_code == 200
    if stays_cheap:
        assert response.headers["x-certiroute-tier"] == "cheap"
        assert calls == ["cheap-v1"]
        assert response.content == CHEAP_FRAME
    else:
        assert response.headers["x-certiroute-tier"] == "strong"
        assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
        assert calls == ["cheap-v1", "strong-v1"]
        assert response.content == STRONG_FRAME


@pytest.mark.parametrize(
    ("chunks", "stays_cheap"),
    [
        pytest.param([HI_FRAME + b"data: [DONE]\n"], True, id="single-lf-done"),
        pytest.param([HI_FRAME + b"data: [DONE]\n\n"], True, id="blank-line-done"),
        pytest.param(
            [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n'],
            True,
            id="single-lf-text-event",
        ),
        pytest.param(
            [b'data: {"choices":[{"delta":{"content":"Hi"}}]}\r\n\r\ndata: [DONE]\r\n'],
            True,
            id="single-crlf-done",
        ),
        pytest.param([HI_FRAME, b"data: [DONE]\n"], True, id="done-arrives-later"),
        pytest.param([PARTIAL], False, id="mid-event-first-chunk"),
        pytest.param([HI_FRAME, PARTIAL], False, id="mid-event-after-complete-frame"),
        pytest.param([HI_FRAME + b"data: [DONE]"], False, id="done-without-terminator"),
    ],
)
def test_finished_sse_event_at_eof_stays_cheap_until_the_line_is_cut(
    tmp_path, monkeypatch, chunks, stays_cheap
):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        body = chunks if model == "cheap-v1" else [STRONG_FRAME]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_Chunks(body)
        )

    response = _post(_settings(tmp_path), upstream, stream=True)
    assert response.status_code == 200
    if stays_cheap:
        assert response.headers["x-certiroute-tier"] == "cheap"
        assert calls == ["cheap-v1"]
        assert response.content == b"".join(chunks)
    else:
        assert response.headers["x-certiroute-tier"] == "strong"
        assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
        assert calls == ["cheap-v1", "strong-v1"]
        assert response.content == STRONG_FRAME


@pytest.mark.parametrize(
    ("env_value", "dotenv_value", "expected"),
    [
        pytest.param("from-env", "from-dotenv", "Bearer from-env", id="env-beats-dotenv"),
        pytest.param("", "from-dotenv", None, id="empty-env-omits"),
        pytest.param("   ", None, None, id="whitespace-env-omits"),
        pytest.param(None, "from-dotenv", "Bearer from-dotenv", id="dotenv-when-env-unset"),
        pytest.param(None, None, None, id="both-unset"),
        pytest.param("  from-env  ", None, "Bearer from-env", id="padded-key-is-stripped"),
    ],
)
def test_whitespace_only_provider_key_omits_authorization(
    tmp_path, monkeypatch, env_value, dotenv_value, expected
):
    monkeypatch.chdir(tmp_path)
    if dotenv_value is not None:
        (tmp_path / ".env").write_text(f"TEST_CHEAP_KEY={dotenv_value}\n", encoding="utf-8")
    if env_value is None:
        monkeypatch.delenv("TEST_CHEAP_KEY", raising=False)
    else:
        monkeypatch.setenv("TEST_CHEAP_KEY", env_value)
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    calls: list[str] = []
    seen: list[str | None] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "cheap-v1":
            seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_completion("from cheap"))

    response = _post(_settings(tmp_path), upstream, stream=False)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert calls == ["cheap-v1"]
    assert seen == [expected]
