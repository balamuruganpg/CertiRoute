"""Regressions for the overflow charge and padded [DONE] findings in review 46."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from certiroute.providers.openai_compat import _chunk_is_completion_start, iter_sse_data_payloads
from eval.live import Budget, MeteredTransport

OVERFLOW_PRICES = {
    "tier": "cheap",
    "model": "cheap-v1",
    "input": 0.075,
    "cached_input": 0.0375,
    "output": 2000000,
}
OVERFLOW_REQUEST = {
    "model": "cheap-v1",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 1,
}
OVERFLOW_HOLD = 2.2000873675

SSE_PRICES = {
    "tier": "cheap",
    "model": "cheap-v1",
    "input": 0.075,
    "cached_input": 0.0375,
    "output": 0.30,
}
SSE_REQUEST = {
    "model": "cheap-v1",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 16,
}
USAGE = b'{"usage":{"prompt_tokens":100,"completion_tokens":50}}'
LOW_USAGE = b'{"usage":{"prompt_tokens":40,"completion_tokens":0}}'
PRICED = 0.0000225
LOW_PRICED = 0.000003
TEXT_FRAME = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, payload: bytes, *, reset: bool = False) -> None:
        self.payload = payload
        self.reset = reset

    async def __aiter__(self):
        yield self.payload
        if self.reset:
            raise httpx.ReadError("fixture reset")


def _event(payload: bytes) -> bytes:
    return b"data: " + payload + b"\n\n"


def _overflow_attempt(path: Path, status: int, tokens: int) -> tuple[Budget, dict[str, object]]:
    body = json.dumps({"usage": {"prompt_tokens": 0, "completion_tokens": tokens}}).encode()
    response = httpx.Response(status, headers={"Content-Type": "application/json"}, content=body)
    budget = Budget(path, 2.5)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        budget,
        {"cheap.test": OVERFLOW_PRICES},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                "https://cheap.test/v1/chat/completions", json=OVERFLOW_REQUEST
            )

    with pytest.raises(ValueError, match="exceeded its reservation"):
        asyncio.run(run())
    return budget, meter.calls[0]


def _assert_halt(
    path: Path, budget: Budget, attempt: dict[str, object], tokens: int, cost: float
) -> None:
    assert attempt["reserved_usd"] == OVERFLOW_HOLD
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == cost
    assert attempt["cost_usd"] > attempt["reserved_usd"]
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"] == {"prompt_tokens": 0, "completion_tokens": tokens}
    settle = json.loads(path.read_text().splitlines()[-1])
    assert settle["event"] == "settle"
    assert settle["usd"] == cost
    assert settle["reservation_exceeded"] is True
    assert settle["cost_basis"] == "uncached_input_upper_bound"
    assert settle["usage"]["completion_tokens"] == tokens
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.01, {})
    reopened = Budget(path, 2.5)
    assert reopened.halted
    with pytest.raises(ValueError, match="halted"):
        reopened.reserve(0.01, {})


@pytest.mark.parametrize("status", [429, 200])
def test_overflowing_whole_token_charge_halts_above_its_hold(tmp_path: Path, status: int) -> None:
    path = tmp_path / "budget.jsonl"
    budget, attempt = _overflow_attempt(path, status, 10**308)
    assert attempt["status"] == status
    _assert_halt(path, budget, attempt, 10**308, sys.float_info.max)
    assert attempt["cost_basis"] != "rate_limit_without_usage"


@pytest.mark.parametrize("status", [429, 200])
def test_finite_10_307_token_charge_halts_at_exact_dollars(tmp_path: Path, status: int) -> None:
    path = tmp_path / "budget.jsonl"
    budget, attempt = _overflow_attempt(path, status, 10**307)
    assert attempt["status"] == status
    _assert_halt(path, budget, attempt, 10**307, 2e307)


def _sse_attempt(path: Path, body: bytes, *, reset: bool) -> tuple[Budget, dict[str, object]]:
    response = httpx.Response(
        429,
        headers={"Content-Type": "text/event-stream"},
        stream=_Chunks(body, reset=reset),
    )
    budget = Budget(path, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        budget,
        {"cheap.test": SSE_PRICES},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post("https://cheap.test/v1/chat/completions", json=SSE_REQUEST)

    if reset:
        with pytest.raises(httpx.ReadError):
            asyncio.run(run())
    else:
        assert asyncio.run(run()).status_code == 429
    return budget, meter.calls[0]


@pytest.mark.parametrize(
    "sentinel,payload",
    [
        (b"data: [DONE] \n\n", b"[DONE] "),
        (b"data:  [DONE]\n\n", b" [DONE]"),
        (b"data:\t[DONE]\n\n", b"\t[DONE]"),
    ],
    ids=["trailing-space", "two-spaces", "tab"],
)
def test_padded_done_does_not_complete_a_reset_429(
    tmp_path: Path, sentinel: bytes, payload: bytes
) -> None:
    assert _chunk_is_completion_start(TEXT_FRAME + sentinel, allow_eof_dispatch=True) is False
    body = _event(USAGE) + sentinel
    assert list(iter_sse_data_payloads(body)) == [USAGE, payload]
    budget, attempt = _sse_attempt(tmp_path / "budget.jsonl", body, reset=True)
    assert attempt["status"] == "transport_error"
    assert attempt["http_status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == PRICED
    assert attempt["usage"] == {"prompt_tokens": 100, "completion_tokens": 50}
    assert "complete_rate_limit" not in attempt
    assert not budget.halted


def test_exact_done_completes_a_reset_429(tmp_path: Path) -> None:
    sentinel = b"data: [DONE]\n\n"
    assert _chunk_is_completion_start(TEXT_FRAME + sentinel, allow_eof_dispatch=True) is True
    body = _event(USAGE) + sentinel
    assert list(iter_sse_data_payloads(body)) == [USAGE, b"[DONE]"]
    _budget, attempt = _sse_attempt(tmp_path / "budget.jsonl", body, reset=True)
    assert attempt["status"] == "transport_error"
    assert attempt["http_status"] == 429
    assert attempt["complete_rate_limit"] is True
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == PRICED
    assert attempt["usage"] == {"prompt_tokens": 100, "completion_tokens": 50}


@pytest.mark.parametrize(
    "body,usage,cost",
    [
        (
            _event(USAGE) + _event(LOW_USAGE),
            {"prompt_tokens": 40, "completion_tokens": 0},
            LOW_PRICED,
        ),
        (
            _event(LOW_USAGE) + _event(USAGE),
            {"prompt_tokens": 100, "completion_tokens": 50},
            PRICED,
        ),
    ],
    ids=["newer-lower", "newer-higher"],
)
def test_two_billable_sse_events_settle_the_newest(
    tmp_path: Path, body: bytes, usage: dict[str, int], cost: float
) -> None:
    _budget, attempt = _sse_attempt(tmp_path / "budget.jsonl", body, reset=False)
    assert attempt["status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == cost
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"] == usage
