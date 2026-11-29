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


def _sse_data_payloads(text: str) -> list[str]:
    """Join ``data:`` lines the way an SSE client assembles one event.

    A usage object split across two ``data:`` lines is one JSON value. A blank
    line ends the event, so the next ``data:`` line is a separate value.
    """
    payloads: list[str] = []
    data_lines: list[str] = []

    def finish() -> None:
        nonlocal data_lines
        if data_lines:
            payloads.append("\n".join(data_lines))
        data_lines = []

    for line in text.splitlines():
        if line == "":
            finish()
            continue
        if line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if separator and field == "data":
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
    finish()
    return payloads


def iter_json_documents(text: str) -> list[object]:
    """Complete JSON values in a body that is not one JSON document.

    SSE events are included with their ``data:`` lines joined. Concatenated
    objects are included. A truncated value is skipped; this does not guess a
    number that was cut off.
    """
    decoder = json.JSONDecoder(
        parse_float=_reject_nonfinite_float,
        parse_constant=_reject_nonfinite_token,
    )
    found: list[object] = []

    def absorb(fragment: str) -> None:
        index = 0
        length = len(fragment)
        while index < length:
            if fragment[index] not in "{[":
                index += 1
                continue
            try:
                value, end = decoder.raw_decode(fragment, index)
            except JSONDecodeError:
                index += 1
                continue
            found.append(value)
            index = end

    def take(fragment: str) -> None:
        if not fragment or fragment == "[DONE]":
            return
        try:
            found.append(decoder.decode(fragment))
        except JSONDecodeError:
            absorb(fragment)

    stripped = text.strip()
    if stripped:
        take(stripped)
    for line in text.splitlines():
        data = line.strip()
        if not data.startswith("data:"):
            continue
        take(data[5:].strip())
    for payload in _sse_data_payloads(text):
        take(payload)
    return found


_TOOL_FINISH_REASONS = frozenset({"tool_calls", "function_call"})
_TOOL_KEYS = frozenset({"tool_calls", "function_call"})
_TEXT_FINISH_REASONS = frozenset({"stop", "length", "content_filter"})
_MESSAGE_KEYS = frozenset({"role", "content"})


def _contains_tool_call(value: object) -> bool:
    """True when a tool-call field sits anywhere a client would parse as JSON.

    String values are not walked, so the word ``tool_calls`` inside assistant
    text is still a text completion. A choice-level field beside a clean
    message or delta is not.
    """
    if isinstance(value, dict):
        if _TOOL_KEYS.intersection(value):
            return True
        return any(_contains_tool_call(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_tool_call(item) for item in value)
    return False


def _comment_carries_tool_call(line: str) -> bool:
    """True when an SSE comment line itself parses as a tool-call payload."""
    comment = line[1:].lstrip()
    if not comment or comment[0] not in "{[":
        return False
    try:
        payload = load_response_json(comment)
    except JSONDecodeError:
        return False
    return _contains_tool_call(payload)


def _message_text(choice: object) -> bool:
    """True for an assistant text message. Tool calls are not text completions."""
    if not isinstance(choice, dict) or choice.get("error") is not None:
        return False
    if choice.get("finish_reason") in _TOOL_FINISH_REASONS:
        return False
    message = choice.get("message")
    if not isinstance(message, dict) or message.keys() - _MESSAGE_KEYS:
        return False
    if "role" in message and message["role"] != "assistant":
        return False
    return isinstance(message.get("content"), str)


def _is_completion(data: object) -> bool:
    """A non-stream completion is text content and not an error object beside it."""
    if not isinstance(data, dict) or ("error" in data and data["error"] is not None):
        return False
    if _contains_tool_call(data):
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
    if _contains_tool_call(payload):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("error") is not None:
            return False
        if choice.get("finish_reason") in _TOOL_FINISH_REASONS:
            return False
        if "delta" in choice:
            delta = choice["delta"]
            if not isinstance(delta, dict) or delta.keys() - {"role", "content"}:
                return False
            if not delta and not (started and choice.get("finish_reason") in _TEXT_FINISH_REASONS):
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
            if _comment_carries_tool_call(line):
                return False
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
            # The first frame stays inside this deadline. The rest of the body is
            # collected under its own timeout below: a nested timeout with the same
            # deadline can leave the outer context expiring after the inner one
            # has already turned the cancellation into a stream error.
            streamed: tuple[AsyncIterator[bytes], bytes] | None = None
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
                    streamed = (iterator, first)
                else:
                    await response.aread()
                    try:
                        data = load_response_json(response.content)
                    except (JSONDecodeError, UnicodeDecodeError) as exc:
                        raise ProviderError(
                            "Upstream returned an invalid chat completion."
                        ) from exc
                    if not accepts_nonstream_completion(data, response.headers.get("content-type")):
                        raise ProviderError("Upstream returned an invalid chat completion.")
                    await response.aclose()
                    return cast(dict[str, object], data)
            assert response is not None and streamed is not None
            iterator, first = streamed
            chunks, failure = await self._collect_stream(iterator, first, deadline)
            return ProviderStream(self._replay(response, chunks, failure), response.aclose)
        except BaseException as exc:
            if response is not None:
                await response.aclose()
            if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
                raise ProviderError("Upstream timed out.", 504) from exc
            if isinstance(exc, (httpx.HTTPError, JSONDecodeError, UnicodeDecodeError)):
                raise ProviderError("Upstream connection or response failed.") from exc
            raise

    async def _collect_stream(
        self, iterator: AsyncIterator[bytes], first: bytes, deadline: float
    ) -> tuple[list[bytes], ProviderError | None]:
        """Read the rest of the stream before any client byte is committed.

        A later tool call still falls back. A disconnect after a buffer that is
        still a complete text stream is replayed and then raised, which is the
        committed-stream error the gateway turns into an SSE error event.
        ``TimeoutError`` is produced by ``Timeout.__aexit__`` after the deadline
        cancels the read, so the handler has to sit outside that block.
        """
        chunks = [first]
        failure: ProviderError | None = None
        try:
            async with asyncio.timeout_at(deadline):
                async for chunk in iterator:
                    chunks.append(chunk)
        except (httpx.TimeoutException, TimeoutError) as exc:
            failure = ProviderError("Upstream stream timed out.", 504)
            failure.__cause__ = exc
        except httpx.HTTPError as exc:
            failure = ProviderError("Upstream stream disconnected.")
            failure.__cause__ = exc
        if not _chunk_is_completion_start(b"".join(chunks)):
            if failure is not None:
                raise failure
            raise ProviderError("Upstream returned an invalid chat completion.")
        return chunks, failure

    async def _replay(
        self,
        response: httpx.Response,
        chunks: list[bytes],
        failure: ProviderError | None,
    ) -> AsyncIterator[bytes]:
        try:
            for chunk in chunks:
                yield chunk
            if failure is not None:
                raise failure
        finally:
            await response.aclose()
