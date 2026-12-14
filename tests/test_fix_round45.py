"""Regressions for the two HTTP 429 SSE metering findings in review 45."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from certiroute.providers.openai_compat import iter_sse_data_payloads
from eval.live import Budget, MeteredTransport

PRICES = {
    "tier": "cheap",
    "model": "cheap-v1",
    "input": 0.075,
    "cached_input": 0.0375,
    "output": 0.30,
}
USAGE = b'{"usage":{"prompt_tokens":100,"completion_tokens":50}}'
LOW_USAGE = b'{"usage":{"prompt_tokens":40,"completion_tokens":0}}'
NESTED = json.dumps(
    {"error": {"message": "limited", "usage": {"prompt_tokens": 100, "completion_tokens": 50}}}
).encode()
PRICED = 0.0000225
LOW_PRICED = 0.000003
HOLD = 0.0000926475
STORED_USAGE = {"prompt_tokens": 100, "completion_tokens": 50}
REQUEST = {
    "model": "cheap-v1",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 16,
}


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, payload: bytes, *, reset: bool = False) -> None:
        self.payload = payload
        self.reset = reset

    async def __aiter__(self):
        yield self.payload
        if self.reset:
            raise httpx.ReadError("fixture reset")


def _event(payload: bytes, *, blank: bool = True) -> bytes:
    return b"data: " + payload + (b"\n\n" if blank else b"\n")


def _settle(
    path: Path,
    body: bytes,
    *,
    content_type: str | None = "text/event-stream",
    reset: bool = False,
) -> dict[str, object]:
    headers = {} if content_type is None else {"Content-Type": content_type}
    response = httpx.Response(429, headers=headers, stream=_Chunks(body, reset=reset))
    budget = Budget(path, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response), budget, {"cheap.test": PRICES}
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post("https://cheap.test/v1/chat/completions", json=REQUEST)

    if reset:
        with pytest.raises(httpx.ReadError):
            asyncio.run(run())
    else:
        assert asyncio.run(run()).status_code == 429
    attempt = meter.calls[0]
    assert Budget(path, 1).charged == attempt["cost_usd"]
    return attempt


def _assert_priced(
    attempt: dict[str, object],
    *,
    cost: float = PRICED,
    usage: dict[str, int] | None = None,
) -> None:
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == cost
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"] == (STORED_USAGE if usage is None else usage)


@pytest.mark.parametrize("ending", [b"\n", b"\r", b"\r\n"], ids=["lf", "cr", "crlf"])
def test_clean_eof_line_terminated_sse_usage_is_priced(tmp_path: Path, ending: bytes) -> None:
    body = b"data: " + USAGE + ending
    assert list(iter_sse_data_payloads(body)) == []
    assert list(iter_sse_data_payloads(body, allow_eof=True)) == [USAGE]
    attempt = _settle(tmp_path / "budget.jsonl", body)
    assert attempt["status"] == 429
    _assert_priced(attempt)


def test_blank_line_framed_sse_usage_is_priced(tmp_path: Path) -> None:
    body = _event(USAGE)
    assert list(iter_sse_data_payloads(body)) == [USAGE]
    attempt = _settle(tmp_path / "budget.jsonl", body)
    assert attempt["status"] == 429
    _assert_priced(attempt)


@pytest.mark.parametrize("ending", [b"\n", b"\r", b"\r\n"], ids=["lf", "cr", "crlf"])
def test_read_reset_of_line_terminated_sse_keeps_the_hold(tmp_path: Path, ending: bytes) -> None:
    attempt = _settle(tmp_path / "budget.jsonl", b"data: " + USAGE + ending, reset=True)
    assert attempt["status"] == "transport_error"
    assert attempt["http_status"] == 429
    assert attempt["cost_known"] is False
    assert attempt["cost_usd"] == HOLD
    assert attempt["usage"] is None
    assert "cost_basis" not in attempt


def test_sse_usage_without_a_line_break_stays_a_known_zero(tmp_path: Path) -> None:
    body = b"data: " + USAGE
    assert list(iter_sse_data_payloads(body, allow_eof=True)) == []
    attempt = _settle(tmp_path / "budget.jsonl", body)
    assert attempt["status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == 0.0
    assert attempt["usage"] is None
    assert attempt["cost_basis"] == "rate_limit_without_usage"


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
def test_sse_429_usage_nested_in_error_is_priced(tmp_path: Path, reset: bool) -> None:
    attempt = _settle(tmp_path / "budget.jsonl", _event(NESTED), reset=reset)
    if reset:
        assert attempt["status"] == "transport_error"
        assert attempt["http_status"] == 429
    else:
        assert attempt["status"] == 429
    _assert_priced(attempt)


def test_line_terminated_nested_sse_usage_is_priced(tmp_path: Path) -> None:
    attempt = _settle(tmp_path / "budget.jsonl", _event(NESTED, blank=False))
    assert attempt["status"] == 429
    _assert_priced(attempt)


@pytest.mark.parametrize("content_type", ["application/json", None], ids=["json", "untyped"])
def test_raw_json_429_wrapper_usage_is_priced(tmp_path: Path, content_type: str | None) -> None:
    attempt = _settle(tmp_path / "budget.jsonl", NESTED, content_type=content_type)
    assert attempt["status"] == 429
    _assert_priced(attempt)


@pytest.mark.parametrize(
    "body,prompt,completion,cost",
    [
        (_event(LOW_USAGE) + _event(USAGE), 100, 50, PRICED),
        (_event(USAGE) + _event(LOW_USAGE), 40, 0, LOW_PRICED),
        (_event(USAGE) + _event(LOW_USAGE, blank=False), 40, 0, LOW_PRICED),
        (_event(USAGE) + b'data: {"usage":{}}\n\n', 100, 50, PRICED),
        (b'data: {"usage":{}}\n\n' + _event(USAGE), 100, 50, PRICED),
    ],
    ids=[
        "newer-higher",
        "newer-lower",
        "newer-line-terminated",
        "newer-placeholder",
        "older-placeholder",
    ],
)
def test_sse_429_keeps_newest_billable_usage(
    tmp_path: Path, body: bytes, prompt: int, completion: int, cost: float
) -> None:
    attempt = _settle(tmp_path / "budget.jsonl", body)
    assert attempt["status"] == 429
    _assert_priced(
        attempt,
        cost=cost,
        usage={"prompt_tokens": prompt, "completion_tokens": completion},
    )
