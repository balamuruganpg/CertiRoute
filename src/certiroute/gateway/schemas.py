"""Minimal request envelope, not yet the complete OpenAI wire contract."""

import json
from collections.abc import Callable, Coroutine
from typing import Any, Literal

from fastapi import Request, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from certiroute import strict_json


class ChatRequest(BaseModel):
    # Preserve additional parameters for the future adapter and scope guard.
    model_config = ConfigDict(extra="allow")

    model: Literal["certiroute/auto", "certiroute/strong", "certiroute/cheap"] = "certiroute/auto"
    messages: list[dict[str, object]] = Field(min_length=1)
    # Lax bool read "yes", "on", 1 and 1.0 as true and forwarded `stream: true`.
    stream: StrictBool = False


def parse_request_body(body: bytes) -> object:
    """Decode a JSON request body strictly.

    The encoding is detected as in ``json.loads`` (UTF-8 with or without a byte
    order mark, UTF-16, UTF-32). Bytes that do not decode raise
    ``UnicodeDecodeError``, including the UTF-8 form of a lone surrogate, which
    ``json.loads`` lets through. ``strict_json.loads`` then rejects duplicate
    keys, ``NaN``, ``Infinity``, an overflowing exponent and ``\\uD800`` escapes.
    """
    return strict_json.loads(body.decode(json.detect_encoding(body)))


class StrictJSONRequest(Request):
    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            self._json = parse_request_body(await self.body())
        return self._json


class StrictJSONRoute(APIRoute):
    """Parse JSON bodies with ``parse_request_body``.

    FastAPI turns its ``JSONDecodeError`` into the usual 422 ``json_invalid``
    and any other parse error into 400, so a duplicate key cannot change the
    routing mode or stream flag, and a body the upstream request cannot encode
    is rejected instead of failing with a 500.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def strict_handler(request: Request) -> Response:
            return await handler(StrictJSONRequest(request.scope, request.receive))

        return strict_handler
