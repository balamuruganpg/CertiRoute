"""Pooled OpenAI-compatible JSON and SSE forwarding with bounded timeouts."""

import asyncio
import json
import math
from collections.abc import AsyncIterator
from json import JSONDecodeError
from typing import cast

import httpx

from certiroute.config import ProviderConfig
from certiroute.providers.base import ChatResponse, ProviderError, ProviderStream


def _chat_completions_url(base_url: object) -> str:
    """Join /chat/completions onto the path, keeping a query and dropping a fragment."""
    url = httpx.URL(str(base_url))
    path = url.path.rstrip("/") + "/chat/completions"
    return str(url.copy_with(path=path, fragment=None))


def _reject_nonfinite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise JSONDecodeError("Non-finite number", text, 0)
    return value


def _reject_nonfinite_token(text: str) -> float:
    raise JSONDecodeError("Non-finite number", text, 0)


def load_response_json(text: str | bytes | bytearray) -> object:
    """Parse response JSON with finite numbers only."""
    return json.loads(
        text,
        parse_float=_reject_nonfinite_float,
        parse_constant=_reject_nonfinite_token,
    )


def _message_text(choice: object) -> bool:
    if not isinstance(choice, dict) or choice.get("error") is not None:
        return False
    message = choice.get("message")
    return isinstance(message, dict) and isinstance(message.get("content"), str)


def _is_completion(data: object) -> bool:
    """A non-stream completion is text content and not an error object beside it."""
    if not isinstance(data, dict) or ("error" in data and data["error"] is not None):
        return False
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    return all(_message_text(choice) for choice in choices)


def _is_html(content_type: str | None) -> bool:
    if not content_type:
        return False
    return content_type.split(";", 1)[0].strip().lower() == "text/html"


def accepts_nonstream_completion(payload: object, content_type: str | None = None) -> bool:
    """True for a text chat completion. HTML and non-text content are rejected."""
    return not _is_html(content_type) and _is_completion(payload)


def _is_stream_payload(payload: object, *, started: bool = False) -> bool:
    """Accept text messages and text or assistant-role deltas without errors."""
    if not isinstance(payload, dict) or ("error" in payload and payload["error"] is not None):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("error") is not None:
            return False
        if "delta" in choice:
            delta = choice["delta"]
            if not isinstance(delta, dict) or delta.keys() - {"role", "content"}:
                return False
            if not delta and not (
                started and choice.get("finish_reason") in ("stop", "length", "content_filter")
            ):
                return False
            if "role" in delta and delta["role"] != "assistant":
                return False
            if "content" in delta and not isinstance(delta["content"], str):
                return False
        elif not _message_text(choice):
            return False
    return True


def _chunk_is_completion_start(chunk: bytes) -> bool:
    """True when the first chunk is a complete chat stream start.

    Anything else — a comment, a partial token, ``[DONE]``, an error event,
    HTML, or bytes that are not UTF-8 — is a failure. The caller raises before
    committing downstream bytes, including when a valid document is split.
    """
    try:
        text = chunk.decode("utf-8")
    except UnicodeDecodeError:
        return False
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped:
        return False
    if stripped[0] in "{[":
        try:
            payload = load_response_json(stripped)
        except JSONDecodeError:
            return False
        return _is_stream_payload(payload)

    data_lines: list[str] = []
    event_name = ""
    saw_payload = False
    open_event = False

    def finish() -> bool:
        nonlocal data_lines, event_name, saw_payload, open_event
        open_event = False
        if event_name.strip() == "error":
            return False
        payload_text = "\n".join(data_lines)
        data_lines = []
        event_name = ""
        if payload_text in ("", "[DONE]"):
            return True
        try:
            payload = load_response_json(payload_text)
        except JSONDecodeError:
            return False
        if not _is_stream_payload(payload, started=saw_payload):
            return False
        saw_payload = True
        return True

    for line in stripped.splitlines():
        if line == "":
            if not finish():
                return False
            continue
        open_event = True
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    # A chunk that ends mid-event has not shown a complete frame.
    if open_event:
        return False
    return saw_payload


class OpenAICompatProvider:
    def __init__(
        self, config: ProviderConfig, client: httpx.AsyncClient, api_key: str | None = None
    ) -> None:
        self.config = config
        self.client = client
        self.api_key = api_key

    async def chat(self, request: dict[str, object]) -> ChatResponse:
        payload = {**request, "model": self.config.model}
        headers = {"Accept": "text/event-stream" if request.get("stream") else "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        upstream_request = self.client.build_request(
            "POST",
            _chat_completions_url(self.config.base_url),
            json=payload,
            headers=headers,
            timeout=httpx.Timeout(self.config.read_timeout, connect=self.config.connect_timeout),
        )
        deadline = asyncio.get_running_loop().time() + self.config.total_timeout
        response: httpx.Response | None = None
        try:
            async with asyncio.timeout_at(deadline):
                response = await self.client.send(upstream_request, stream=True)
                if not 200 <= response.status_code < 300:
                    status = response.status_code
                    raise ProviderError(
                        f"Upstream returned HTTP {status}.",
                        status_code=status if status in (400, 422, 429) else 502,
                    )
                if request.get("stream"):
                    if not response.headers.get("content-type", "").startswith("text/event-stream"):
                        raise ProviderError("Upstream did not return an SSE stream.")
                    iterator = response.aiter_bytes()
                    # Fail upward before committing downstream headers/bytes.
                    first = await anext(iterator, None)
                    if first is None:
                        raise ProviderError("Upstream returned an empty stream.")
                    if not _chunk_is_completion_start(first):
                        raise ProviderError("Upstream returned an invalid chat completion.")
                    return ProviderStream(
                        self._stream(response, iterator, first, deadline), response.aclose
                    )
                await response.aread()
                try:
                    data = load_response_json(response.content)
                except (JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ProviderError("Upstream returned an invalid chat completion.") from exc
                if not accepts_nonstream_completion(data, response.headers.get("content-type")):
                    raise ProviderError("Upstream returned an invalid chat completion.")
                await response.aclose()
                return cast(dict[str, object], data)
        except BaseException as exc:
            if response is not None:
                await response.aclose()
            if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
                raise ProviderError("Upstream timed out.", 504) from exc
            if isinstance(exc, (httpx.HTTPError, JSONDecodeError, UnicodeDecodeError)):
                raise ProviderError("Upstream connection or response failed.") from exc
            raise

    async def _stream(
        self,
        response: httpx.Response,
        iterator: AsyncIterator[bytes],
        first: bytes,
        deadline: float,
    ) -> AsyncIterator[bytes]:
        try:
            async with asyncio.timeout_at(deadline):
                yield first
                async for chunk in iterator:
                    yield chunk
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ProviderError("Upstream stream timed out.", 504) from exc
        except httpx.HTTPError as exc:
            raise ProviderError("Upstream stream disconnected.") from exc
        finally:
            await response.aclose()
