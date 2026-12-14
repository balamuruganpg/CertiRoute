"""Regressions for overflowing charges and underflowing reserves in review 48."""

import asyncio
import json
import sys
from fractions import Fraction
from pathlib import Path

import httpx
import pytest

from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.providers.openai_compat import _chunk_is_completion_start, iter_sse_data_payloads
from certiroute.router.policy import certification
from eval.live import (
    Budget,
    MeteredTransport,
    _provider_reported_charge,
    _settle_token_usage,
    _usage_placeholder,
)

OVERFLOW_PRICES = {
    "input": 0.075,
    "cached_input": 0.0375,
    "output": 2000000,
}
OVERFLOW_HOLD = 2.2000873675
UNIT_PRICES = {"input": 1, "output": 1}
UNIT_HOLD = 0.001166
MESSAGES = [{"role": "user", "content": "Hi"}]

SSE_PRICES = {"input": 0.075, "cached_input": 0.0375, "output": 0.30}
USAGE = b'{"usage":{"prompt_tokens":100,"completion_tokens":50}}'
LOW_USAGE = b'{"usage":{"prompt_tokens":40,"completion_tokens":0}}'
PRICED = 0.0000225
LOW_PRICED = 0.000003
TEXT_FRAME = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'


def _event(payload: bytes) -> bytes:
    return b"data: " + payload + b"\n\n"


def _post(
    path: Path,
    response: httpx.Response,
    prices: dict[str, float],
    *,
    host: str = "cheap.test",
    model: str = "cheap-v1",
    limit: float = 2.5,
    max_tokens: int = 1,
) -> tuple[Budget, MeteredTransport]:
    budget = Budget(path, limit)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        budget,
        {host: {"tier": "cheap", "model": model, **prices}},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                f"https://{host}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": MESSAGES,
                    "max_tokens": max_tokens,
                },
            )

    try:
        asyncio.run(run())
    except ValueError as exc:
        if "exceeded its reservation" not in str(exc):
            raise
    return budget, meter


def _usage_response(
    status: int, usage: dict[str, object], *, sse: bool = False, typed: bool = True
) -> httpx.Response:
    payload = json.dumps({"usage": usage}).encode()
    if sse:
        return httpx.Response(
            status,
            headers={"Content-Type": "text/event-stream"},
            content=_event(payload),
        )
    headers = {"Content-Type": "application/json"} if typed else {}
    return httpx.Response(status, headers=headers, content=payload)


def _assert_float_max_halt(
    path: Path, budget: Budget, attempt: dict[str, object], *, basis: str
) -> None:
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == sys.float_info.max
    assert attempt["cost_usd"] > attempt["reserved_usd"]
    assert attempt["cost_basis"] == basis
    assert attempt["cost_basis"] != "rate_limit_without_usage"
    settle = json.loads(path.read_text().splitlines()[-1])
    assert settle["event"] == "settle"
    assert settle["usd"] == sys.float_info.max
    assert settle["reservation_exceeded"] is True
    assert settle["cost_basis"] == basis
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.01, {})
    raw = path.read_bytes()
    reopened = Budget(path, budget.limit)
    assert reopened.halted
    assert reopened.charged == sys.float_info.max
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="halted"):
        reopened.reserve(0.01, {})


def _cache_usage(completion: int, cached: object) -> dict[str, object]:
    return {
        "prompt_tokens": 10,
        "completion_tokens": completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("cached", [11, 10.5], ids=["above-prompt", "fractional"])
def test_unusable_cache_count_still_halts_on_overflowing_completion(
    tmp_path: Path, status: int, cached: object
) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(status, _cache_usage(10**309, cached))
    budget, meter = _post(path, response, OVERFLOW_PRICES)
    attempt = meter.calls[0]
    assert attempt["status"] == status
    assert attempt["reserved_usd"] == OVERFLOW_HOLD
    _assert_float_max_halt(path, budget, attempt, basis="uncached_input_upper_bound")
    usage = attempt["usage"]
    assert isinstance(usage, dict)
    assert usage["prompt_tokens"] == 10
    assert usage["completion_tokens"] == 10**309
    assert "cached_tokens" not in usage.get("prompt_tokens_details", {})


def test_sse_429_with_cache_above_prompt_halts_on_overflow(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(429, _cache_usage(10**309, 11), sse=True)
    budget, meter = _post(path, response, OVERFLOW_PRICES)
    attempt = meter.calls[0]
    assert attempt["status"] == 429
    _assert_float_max_halt(path, budget, attempt, basis="uncached_input_upper_bound")


@pytest.mark.parametrize("trailer", [b"\ndata:\n\n", b"\nrate limit: no retry\n"])
def test_untyped_429_recovers_overflowing_usage_before_trailer(
    tmp_path: Path, trailer: bytes
) -> None:
    path = tmp_path / "budget.jsonl"
    payload = json.dumps({"usage": _cache_usage(10**309, 11)}).encode()
    response = httpx.Response(429, content=payload + trailer)
    budget, meter = _post(path, response, OVERFLOW_PRICES)
    _assert_float_max_halt(path, budget, meter.calls[0], basis="uncached_input_upper_bound")


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("cached", [10, None], ids=["equal-prompt", "null"])
def test_usable_cache_overflow_still_halts(tmp_path: Path, status: int, cached: object) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(status, _cache_usage(10**309, cached))
    budget, meter = _post(path, response, OVERFLOW_PRICES)
    attempt = meter.calls[0]
    basis = (
        "actual_usage_times_recorded_cache_prices"
        if cached == 10
        else "uncached_input_upper_bound"
    )
    _assert_float_max_halt(path, budget, attempt, basis=basis)
    usage = attempt["usage"]
    assert isinstance(usage, dict)
    assert usage["completion_tokens"] == 10**309
    if cached == 10:
        assert usage["prompt_tokens_details"]["cached_tokens"] == 10
    else:
        assert "cached_tokens" not in usage.get("prompt_tokens_details", {})


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("cached", [11, 10.5], ids=["above-prompt", "fractional"])
def test_finite_completion_with_unusable_cache_stays_unpriced(
    tmp_path: Path, status: int, cached: object
) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(status, _cache_usage(10, cached))
    budget, meter = _post(path, response, OVERFLOW_PRICES)
    attempt = meter.calls[0]
    assert attempt["status"] == status
    assert attempt["usage"] is None
    assert not budget.halted
    if status == 429:
        assert attempt["cost_known"] is True
        assert attempt["cost_usd"] == 0.0
        assert attempt["cost_basis"] == "rate_limit_without_usage"
    else:
        assert attempt["cost_known"] is False
        assert attempt["cost_usd"] == attempt["reserved_usd"] == OVERFLOW_HOLD
    raw = path.read_bytes()
    reopened = Budget(path, 2.5)
    assert not reopened.halted
    assert path.read_bytes() == raw
    reopened.reserve(0.01, {})


def test_unusable_cache_prices_only_when_every_split_overflows() -> None:
    huge = _cache_usage(10**309, 11)
    priced = _settle_token_usage(huge, OVERFLOW_PRICES)
    assert priced is not None
    cost, basis, stored = priced
    assert (cost, basis) == (sys.float_info.max, "uncached_input_upper_bound")
    assert stored["completion_tokens"] == 10**309
    assert "cached_tokens" not in stored.get("prompt_tokens_details", {})
    fractional = _settle_token_usage(_cache_usage(10**309, 10.5), OVERFLOW_PRICES)
    assert fractional is not None and fractional[0] == sys.float_info.max
    assert _settle_token_usage(_cache_usage(10, 11), OVERFLOW_PRICES) is None
    assert _settle_token_usage(_cache_usage(10, 10.5), OVERFLOW_PRICES) is None

    hidden = {
        "prompt_tokens": 10**309,
        "completion_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 10**309 + 1},
    }
    free_cache = {"input": 2000000, "cached_input": 0, "output": 1}
    assert _settle_token_usage(hidden, free_cache) is None
    both = {"input": 2000000, "cached_input": 2000000, "output": 1}
    covered = _settle_token_usage(hidden, both)
    assert covered is not None and covered[0] == sys.float_info.max


def test_provider_cost_past_the_float_range_is_a_charge() -> None:
    assert _provider_reported_charge({"cost": 10**309}) is True
    assert _provider_reported_charge({"cost": 10**308}) is True
    assert _provider_reported_charge({"cost": 0}) is True
    assert _provider_reported_charge({"cost": -(10**309)}) is False
    assert _provider_reported_charge({"cost": float("inf")}) is False
    assert _provider_reported_charge({"cost": True}) is False
    assert _usage_placeholder({"cost": 10**309}) is False
    finite_bad_cache = {
        "prompt_tokens": 10,
        "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 11},
    }
    assert _usage_placeholder(finite_bad_cache) is True


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("typed", [True, False], ids=["json", "untyped"])
def test_openrouter_cost_past_float_range_halts(
    tmp_path: Path, status: int, typed: bool
) -> None:
    path = tmp_path / "budget.jsonl"
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 10**309}
    response = _usage_response(status, usage, typed=typed)
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )
    attempt = meter.calls[0]
    assert attempt["status"] == status
    assert attempt["reserved_usd"] == UNIT_HOLD
    _assert_float_max_halt(path, budget, attempt, basis="provider_reported")
    assert attempt["cost_basis"] != "uncached_input_upper_bound"


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("typed", [True, False], ids=["json", "untyped"])
def test_openrouter_cost_past_float_range_without_tokens_halts(
    tmp_path: Path, status: int, typed: bool
) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(status, {"cost": 10**309}, typed=typed)
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )
    attempt = meter.calls[0]
    assert attempt["reserved_usd"] == UNIT_HOLD
    assert attempt["cost_usd"] != UNIT_HOLD
    _assert_float_max_halt(path, budget, attempt, basis="provider_reported")
    usage = attempt["usage"]
    assert isinstance(usage, dict)
    assert usage["cost"] == 10**309


def test_openrouter_finite_10_308_cost_still_overrides_and_halts(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 10**308}
    response = _usage_response(200, usage)
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )
    attempt = meter.calls[0]
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == float(10**308)
    assert attempt["cost_usd"] < sys.float_info.max
    assert attempt["cost_basis"] == "provider_reported"
    assert budget.halted
    raw = path.read_bytes()
    reopened = Budget(path, 1)
    assert reopened.halted
    assert reopened.charged == float(10**308)
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="halted"):
        reopened.reserve(0.01, {})


def test_openrouter_small_reported_cost_stays_exact_and_open(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(
        200, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.000003}
    )
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )
    attempt = meter.calls[0]
    assert attempt["status"] == 200
    assert attempt["cost_usd"] == 0.000003
    assert attempt["cost_basis"] == "provider_reported"
    assert attempt["reserved_usd"] == UNIT_HOLD
    assert not budget.halted
    budget.reserve(0.01, {})


def test_negative_openrouter_cost_past_float_range_keeps_the_token_price(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(
        200, {"prompt_tokens": 1, "completion_tokens": 1, "cost": -(10**309)}
    )
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )
    attempt = meter.calls[0]
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == 2e-6
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert not budget.halted


def test_non_openrouter_huge_cost_keeps_the_token_price(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    response = _usage_response(
        200, {"prompt_tokens": 1, "completion_tokens": 1, "cost": 10**309}
    )
    budget, meter = _post(path, response, UNIT_PRICES, limit=1)
    attempt = meter.calls[0]
    assert attempt["cost_usd"] == 2e-6
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert not budget.halted
    assert budget.charged == 2e-6


def _settled_journal(reserve: str) -> bytes:
    return (
        f'{{"event":"reserve","id":"a","usd":{reserve}}}\n'
        '{"event":"settle","id":"a","usd":1.25,"reservation_exceeded":true}\n'
    ).encode()


@pytest.mark.parametrize("token", ["1e-324", "1e-400"])
def test_positive_underflow_reserve_keeps_the_later_settlement(
    tmp_path: Path, token: str
) -> None:
    path = tmp_path / "budget.jsonl"
    raw = _settled_journal(token)
    path.write_bytes(raw)
    budget = Budget(path, 2.5)
    assert budget.entries == {"a": 1.25}
    assert budget.charged == 1.25
    assert budget.halted
    assert path.read_bytes() == raw
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.01, {})
    reopened = Budget(path, 2.5)
    assert reopened.halted
    assert reopened.charged == 1.25
    assert reopened.entries == {"a": 1.25}


def test_replay_detects_overage_when_both_amounts_underflow(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    path.write_text(
        '{"event":"reserve","id":"a","usd":1e-400}\n'
        '{"event":"settle","id":"a","usd":2e-400}\n'
    )
    budget = Budget(path, 2.5)
    assert budget.entries == {"a": 0.0}
    assert budget.settled == {"a"}
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.01, {})


@pytest.mark.parametrize("token", ["5e-324", "1e-323", "1e-320"])
def test_smallest_positive_float_reserve_still_replays_halted(
    tmp_path: Path, token: str
) -> None:
    path = tmp_path / "budget.jsonl"
    raw = _settled_journal(token)
    path.write_bytes(raw)
    budget = Budget(path, 2.5)
    assert budget.charged == 1.25
    assert budget.halted
    assert path.read_bytes() == raw
    reopened = Budget(path, 2.5)
    assert reopened.halted
    assert reopened.charged == 1.25


@pytest.mark.parametrize("token", ["0", "0.0", "-1e-400"])
def test_zero_and_negative_underflow_reserves_still_drop_the_settlement(
    tmp_path: Path, token: str
) -> None:
    path = tmp_path / "budget.jsonl"
    raw = _settled_journal(token)
    path.write_bytes(raw)
    budget = Budget(path, 2.5)
    assert budget.entries == {}
    assert budget.charged == 0
    assert not budget.halted
    assert path.read_bytes() == raw
    budget.reserve(0.01, {})


def test_positive_underflow_reserve_is_closed_without_dropping_the_token(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    original = b'{"event":"reserve","id":"a","usd":1e-324}\n'
    path.write_bytes(original)
    budget = Budget(path, 2.5)
    assert "a" in budget.entries
    assert budget.charged == 0
    assert not budget.halted
    recovered = path.read_bytes()
    assert recovered.startswith(original)
    settlement = recovered[len(original) :].splitlines()[0]
    assert b"1E-324" in settlement
    parsed = json.loads(settlement)
    assert parsed["event"] == "settle"
    assert parsed["id"] == "a"
    assert parsed["reservation_exceeded"] is False
    assert parsed["recovered"] == "unsettled_reservation"
    again = Budget(path, 2.5)
    assert again.charged == 0
    assert not again.halted
    assert "a" in again.entries
    assert path.read_bytes() == recovered


def _sse_attempt(path: Path, body: bytes, *, status: int, reset: bool) -> dict[str, object]:
    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield body
            if reset:
                raise httpx.ReadError("fixture reset")

    response = httpx.Response(
        status, headers={"Content-Type": "text/event-stream"}, stream=Chunks()
    )
    budget = Budget(path, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        budget,
        {"cheap.test": {"tier": "cheap", "model": "cheap-v1", **SSE_PRICES}},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                "https://cheap.test/v1/chat/completions",
                json={"model": "cheap-v1", "messages": MESSAGES, "max_tokens": 16},
            )

    if reset:
        with pytest.raises(httpx.ReadError):
            asyncio.run(run())
    else:
        assert asyncio.run(run()).status_code == status
    assert not budget.halted
    return meter.calls[0]


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize(
    ("body", "usage", "cost"),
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
def test_newest_billable_sse_event_still_settles(
    tmp_path: Path, status: int, body: bytes, usage: dict[str, int], cost: float
) -> None:
    attempt = _sse_attempt(tmp_path / "budget.jsonl", body, status=status, reset=False)
    assert attempt["status"] == status
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == cost
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"] == usage


@pytest.mark.parametrize(
    "sentinel",
    [b"data: [DONE]\n\n", b"data: [DONE]\r\n\r\n", b"data: [DONE]\r\r"],
    ids=["lf", "crlf", "cr"],
)
def test_exact_done_still_completes_a_reset_429(tmp_path: Path, sentinel: bytes) -> None:
    assert _chunk_is_completion_start(TEXT_FRAME + sentinel, allow_eof_dispatch=True) is True
    body = _event(USAGE) + sentinel
    assert list(iter_sse_data_payloads(body)) == [USAGE, b"[DONE]"]
    attempt = _sse_attempt(tmp_path / "budget.jsonl", body, status=429, reset=True)
    assert attempt["status"] == "transport_error"
    assert attempt["http_status"] == 429
    assert attempt["complete_rate_limit"] is True
    assert attempt["cost_usd"] == PRICED


@pytest.mark.parametrize(
    ("sentinel", "payload"),
    [
        (b"data: [DONE] \n\n", b"[DONE] "),
        (b"data:  [DONE]\n\n", b" [DONE]"),
        (b"data:\t[DONE]\n\n", b"\t[DONE]"),
    ],
    ids=["trailing-space", "two-spaces", "tab"],
)
def test_padded_done_still_does_not_complete_a_reset_429(
    tmp_path: Path, sentinel: bytes, payload: bytes
) -> None:
    assert _chunk_is_completion_start(TEXT_FRAME + sentinel, allow_eof_dispatch=True) is False
    body = _event(USAGE) + sentinel
    assert list(iter_sse_data_payloads(body)) == [USAGE, payload]
    attempt = _sse_attempt(tmp_path / "budget.jsonl", body, status=429, reset=True)
    assert attempt["status"] == "transport_error"
    assert "complete_rate_limit" not in attempt
    assert attempt["cost_usd"] == PRICED


def test_exact_empty_risk_above_epsilon_stays_the_strong_sentinel() -> None:
    scores, regrets, epsilon = [0.5, 0.5], [1.0, 1.0], 1 / 3
    assert Fraction(epsilon) * 3 - 1 < 0
    assert crc_lambda(scores, regrets, epsilon) == 1.0
    threshold = certified_lambda(scores, regrets, epsilon)
    assert threshold == 1.0
    assert certification(0.6, threshold, "feat", "prompt", {}) == ("strong", "calibrated")
    assert certification(1.0, threshold, "feat", "prompt", {}) == ("strong", "calibrated")
    assert crc_lambda([0.2, 0.8, 0.8], [1, 1, 1], 0.5) == 0.8
    assert certified_lambda([0.2, 0.8, 0.8], [1, 1, 1], 0.5) == 0.8
    assert certification(0.9, 0.8, "feat", "prompt", {}) == ("cheap", "calibrated")
