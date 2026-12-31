"""Pooled OpenAI-compatible JSON and SSE forwarding with bounded timeouts."""

import asyncio
import json
import math
from codecs import BOM_UTF8, utf_8_decode
from collections.abc import AsyncIterator, Callable, Iterator
from functools import partial
from json import JSONDecodeError
from typing import cast

import httpx

from certiroute import strict_json
from certiroute.config import ProviderConfig
from certiroute.providers.base import ChatResponse, ProviderError, ProviderStream
from certiroute.strict_json import folded_key


def _chat_completions_url(base_url: object) -> str:
    """Join /chat/completions onto the path, keeping a query and dropping a fragment."""
    url = httpx.URL(str(base_url))
    path = url.path.rstrip("/") + "/chat/completions"
    return str(url.copy_with(path=path, fragment=None))


def _reject_nonfinite_float(text: str, parse_float: Callable[[str], float]) -> float:
    value = parse_float(text)
    if not math.isfinite(value):
        raise JSONDecodeError("Non-finite number", text, 0)
    return value


def _reject_nonfinite_token(text: str) -> float:
    raise JSONDecodeError("Non-finite number", text, 0)


def load_response_json(
    text: str | bytes | bytearray,
    *,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int | float] = int,
) -> object:
    """Parse response JSON with finite numbers only."""
    return json.loads(
        text,
        parse_float=partial(_reject_nonfinite_float, parse_float=parse_float),
        parse_int=parse_int,
        parse_constant=_reject_nonfinite_token,
    )


def load_completion_json(text: str | bytes | bytearray) -> object:
    """Parse a completion the way the validator must see it, or raise ``JSONDecodeError``.

    Duplicate keys are rejected, including keys that differ only in case,
    spacing or punctuation: the gateway forwards upstream SSE bytes, so a client
    that keeps the first key or matches keys case-insensitively must not read a
    field the validator never saw. Non-finite numbers and unpaired surrogates,
    which the gateway cannot re-encode, are rejected too.
    """
    return strict_json.loads(text, fold_keys=True)


def iter_sse_data_payloads(body: bytes | bytearray, *, allow_eof: bool = False) -> Iterator[bytes]:
    """Frame complete SSE data events before decoding their UTF-8 payloads.

    A blank line ends an event. ``allow_eof`` also accepts one line-terminated
    event at the end of a finished body, which is the stream adapter's clean-EOF
    rule. A final line with no CR or LF stays open.
    """
    data_lines: list[bytes] = []
    ended_on_break = False
    for line in bytes(body).removeprefix(BOM_UTF8).splitlines(keepends=True):
        if line.endswith(b"\r\n"):
            content, ended_on_break = line[:-2], True
        elif line.endswith(b"\n") or line.endswith(b"\r"):
            content, ended_on_break = line[:-1], True
        else:
            content, ended_on_break = line, False
        if not content and data_lines:
            yield b"\n".join(data_lines)
            data_lines.clear()
        field, _, value = content.partition(b":")
        if field == b"data":
            data_lines.append(value.removeprefix(b" "))
    if allow_eof and ended_on_break and data_lines:
        yield b"\n".join(data_lines)


def iter_json_documents(
    text: str,
    *,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int | float] = int,
) -> list[object]:
    """Complete JSON values in a body that is not one JSON document.

    Concatenated objects are included. A truncated value is skipped; this
    does not guess a number that was cut off.
    """
    return [
        value
        for _, _, value in iter_json_document_spans(
            text, parse_float=parse_float, parse_int=parse_int
        )
    ]


def iter_json_document_spans(
    text: str,
    *,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int | float] = int,
) -> Iterator[tuple[int, int, object]]:
    """Yield complete JSON values with their start and end offsets."""
    decoder = json.JSONDecoder(
        parse_float=partial(_reject_nonfinite_float, parse_float=parse_float),
        parse_int=parse_int,
        parse_constant=_reject_nonfinite_token,
    )
    index = len(text) - len(text.lstrip())
    text = text.rstrip()
    if index >= len(text) or text[index:] == "[DONE]":
        return
    try:
        value, end = decoder.raw_decode(text, index)
    except JSONDecodeError:
        pass
    else:
        if end == len(text):
            yield index, end, value
            return

    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except JSONDecodeError:
            index += 1
            continue
        yield index, end, value
        index = end


def iter_json_objects(document: object, *, nested: bool) -> Iterator[dict[str, object]]:
    """Visit each object before its descendants, starting with later siblings."""
    pending: list[object] = list(document) if isinstance(document, list) else [document]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            yield item
            if nested:
                pending.extend(item.values())
        elif nested and isinstance(item, list):
            pending.extend(item)


# Matched against folded keys and values (case, spacing and punctuation removed),
# so ``Tool_Calls``, ``TOOL-CALLS``, ``tool_call`` and ``Function_Call`` count.
_TOOL_MARKERS = ("toolcall", "functioncall", "tooluse")
_ERROR_KEYS = frozenset({"error", "errors"})
_NON_TEXT_FINISH_MARKERS = ("tool", "function", "error")
_TEXT_FINISH_REASONS = frozenset({"stop", "length", "content_filter"})
_MESSAGE_KEYS = frozenset({"role", "content"})


def _names_tool_call(text: str) -> bool:
    folded = folded_key(text)
    return any(marker in folded for marker in _TOOL_MARKERS)


def _contains_tool_call(value: object) -> bool:
    """True when a tool-call field sits anywhere a client would parse as JSON.

    String values are not walked, so the word ``tool_calls`` inside assistant
    text is still a text completion. A choice-level field beside a clean
    message or delta is not. Key spelling variants count, since some clients
    match keys case-insensitively or by a normalized name.
    """
    if isinstance(value, dict):
        if any(_names_tool_call(key) for key in value):
            return True
        return any(_contains_tool_call(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_tool_call(item) for item in value)
    return False


def _carries_error(value: object) -> bool:
    """A non-null ``error`` field in any spelling (``Error``, ``ERROR``, ``errors``)."""
    return isinstance(value, dict) and any(
        folded_key(key) in _ERROR_KEYS and item is not None for key, item in value.items()
    )


def _metadata_carries_tool_call(line: str) -> bool:
    """True when an SSE comment or non-data field names a tool call.

    Comments, ``id``, ``event``, ``retry`` and unknown fields never carry
    completion text, so any tool-call name there fails closed: a lenient client
    may parse those values as JSON.
    """
    return _names_tool_call(line)


def _valid_finish_reason(reason: object) -> bool:
    """Null or a text finish. Tool, function and error finishes fail in any spelling."""
    if reason is None:
        return True
    if not isinstance(reason, str):
        return False
    folded = folded_key(reason)
    return not any(marker in folded for marker in _NON_TEXT_FINISH_MARKERS)


def _message_text(choice: object) -> bool:
    """True for an assistant text message. Tool calls are not text completions."""
    if not isinstance(choice, dict) or _carries_error(choice):
        return False
    if not _valid_finish_reason(choice.get("finish_reason")):
        return False
    message = choice.get("message")
    if not isinstance(message, dict) or message.keys() - _MESSAGE_KEYS:
        return False
    if "role" in message and message["role"] != "assistant":
        return False
    return isinstance(message.get("content"), str)


def _is_completion(data: object) -> bool:
    """A non-stream completion is text content and not an error object beside it."""
    if not isinstance(data, dict) or _carries_error(data):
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


def _is_event_stream(content_type: str | None) -> bool:
    if not content_type:
        return False
    return content_type.split(";", 1)[0].strip().lower() == "text/event-stream"


def accepts_nonstream_completion(payload: object, content_type: str | None = None) -> bool:
    """True for a text chat completion. HTML and non-text content are rejected."""
    return not _is_html(content_type) and _is_completion(payload)


def _is_stream_payload(payload: object, *, started: bool = False) -> bool:
    """Accept text messages and text or assistant-role deltas without errors."""
    if not isinstance(payload, dict) or _carries_error(payload):
        return False
    if _contains_tool_call(payload):
        return False
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, dict) or _carries_error(choice):
            return False
        finish_reason = choice.get("finish_reason")
        if not _valid_finish_reason(finish_reason):
            return False
        if "delta" in choice:
            delta = choice["delta"]
            if not isinstance(delta, dict) or delta.keys() - {"role", "content"}:
                return False
            if not delta and not (started and finish_reason in _TEXT_FINISH_REASONS):
                return False
            if "role" in delta and delta["role"] != "assistant":
                return False
            if "content" in delta and not isinstance(delta["content"], str):
                return False
        elif not _message_text(choice):
            return False
    return True


def _sse_lines(text: str) -> tuple[list[str], bool]:
    """Split on CR, LF, and CRLF only.

    The boolean is true when *text* ends on a line break. A trailing break does
    not add another empty line; a blank line between breaks is kept. U+2028,
    U+2029, and U+0085 stay inside the line.
    """
    lines: list[str] = []
    start = 0
    index = 0
    ends_with_break = False
    length = len(text)
    while index < length:
        char = text[index]
        if char != "\n" and char != "\r":
            index += 1
            continue
        lines.append(text[start:index])
        ends_with_break = True
        index += 1
        if char == "\r" and index < length and text[index] == "\n":
            index += 1
        start = index
    if start < length:
        lines.append(text[start:])
        ends_with_break = False
    return lines, ends_with_break


def _chunk_is_completion_start(
    chunk: bytes, *, first_chunk: bool = False, allow_eof_dispatch: bool = False
) -> bool:
    """Validate SSE fields and require a blank line to dispatch the first text event.

    In first-chunk mode, stop at the first dispatched text event. A later event
    may cross a chunk boundary, including inside a UTF-8 character.
    At clean EOF, a line-terminated event can also provide the first text.
    """
    try:
        text, _ = utf_8_decode(chunk.removeprefix(BOM_UTF8), "strict", not first_chunk)
    except UnicodeDecodeError:
        return False
    if text.lstrip(" \t\r\n").startswith(("{", "[")):
        return False

    data_lines: list[str] = []
    error_event = False
    saw_payload = False
    open_event = False

    def finish() -> bool:
        nonlocal data_lines, error_event, saw_payload, open_event
        open_event = False
        if error_event:
            return False
        payload_text = "\n".join(data_lines)
        data_lines = []
        if payload_text in ("", "[DONE]"):
            return True
        try:
            payload = load_completion_json(payload_text)
        except JSONDecodeError:
            return False
        if not _is_stream_payload(payload, started=saw_payload):
            return False
        saw_payload = True
        return True

    lines, ended_on_break = _sse_lines(text)
    for line in lines:
        if line == "":
            if not finish():
                return False
            if first_chunk and saw_payload:
                return True
            continue
        open_event = True
        field, _, value = line.partition(":")
        if field == "data":
            data_lines.append(value.removeprefix(" "))
            continue
        if _metadata_carries_tool_call(line):
            return False
        # Any event field naming an error marks the event, whatever its case and
        # whether another event field follows: clients differ on which one wins.
        if folded_key(field) == "event" and "error" in folded_key(value):
            error_event = True
    framed_start = saw_payload
    if open_event and not (ended_on_break and finish()):
        return False
    return saw_payload if allow_eof_dispatch else framed_start


def _retry_after(response: httpx.Response) -> str | None:
    # Keep only one plain delta-seconds value so a client can back off; dates,
    # repeated headers and any other upstream text are dropped, never echoed.
    values = response.headers.get_list("retry-after")
    if len(values) != 1:
        return None
    value = values[0].strip(" \t")
    if not (value.isascii() and value.isdigit() and len(value) <= 10):
        return None
    return str(int(value))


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
        api_key = (self.api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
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
                        retry_after=_retry_after(response) if status == 429 else None,
                    )
                if request.get("stream"):
                    if not _is_event_stream(response.headers.get("content-type")):
                        raise ProviderError("Upstream did not return an SSE stream.")
                    iterator = response.aiter_bytes()
                    # Fail upward before committing downstream headers/bytes.
                    first = await anext(iterator, None)
                    if first is None:
                        raise ProviderError("Upstream returned an empty stream.")
                    if not _chunk_is_completion_start(first, first_chunk=True) and (
                        not _chunk_is_completion_start(first, allow_eof_dispatch=True)
                        or await anext(iterator, None) is not None
                    ):
                        raise ProviderError("Upstream returned an invalid chat completion.")
                    streamed = (iterator, first)
                else:
                    await response.aread()
                    try:
                        data = load_completion_json(response.content)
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
                try:
                    await response.aclose()
                except BaseException:
                    # Cleanup only. A close failure must not replace the upstream error.
                    pass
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
        if not _chunk_is_completion_start(b"".join(chunks), allow_eof_dispatch=failure is None):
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
