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


def _is_completion(data: object) -> bool:
    if not isinstance(data, dict):
        return False
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    return all(
        isinstance(choice, dict) and isinstance(choice.get("message"), dict) for choice in choices
    )


def _payload_is_error(payload: object) -> bool:
    if not isinstance(payload, dict) or "error" not in payload or payload["error"] is None:
        return False
    choices = payload.get("choices")
    if isinstance(choices, list) and any(
        isinstance(item, dict) and ("message" in item or "delta" in item) for item in choices
    ):
        return False
    return True


def _json_text_is_error(text: str) -> bool:
    try:
        payload = json.loads(text)
    except JSONDecodeError:
        return False
    return _payload_is_error(payload)


def _chunk_is_upstream_error(chunk: bytes) -> bool:
    """True when the first SSE bytes are a JSON error document or an error event."""
    try:
        text = chunk.decode("utf-8")
    except UnicodeDecodeError:
        return False
    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped:
        return False
    if stripped.startswith("{"):
        return _json_text_is_error(stripped)
    data_lines: list[str] = []
    for line in stripped.splitlines():
        if not line or line.startswith(":"):
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event" and value.strip() == "error":
            return True
        if field == "data":
            data_lines.append(value)
    if not data_lines:
        return False
    return _json_text_is_error("\n".join(data_lines))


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
                    if _chunk_is_upstream_error(first):
                        raise ProviderError("Upstream returned an invalid chat completion.")
                    return ProviderStream(
                        self._stream(response, iterator, first, deadline), response.aclose
                    )
                await response.aread()
                try:
                    data = json.loads(
                        response.content,
                        parse_float=_reject_nonfinite_float,
                        parse_constant=_reject_nonfinite_token,
                    )
                except (JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ProviderError("Upstream returned an invalid chat completion.") from exc
                if not _is_completion(data):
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
