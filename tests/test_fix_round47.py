"""Regressions for overflow token counts and infeasible CRC thresholds in review 47."""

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
from eval.live import Budget, MeteredTransport, _settle_token_usage, _whole_tokens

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
ABOVE_FLOAT_MAX = int(sys.float_info.max) + 1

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


def _usage_body(tokens: int) -> bytes:
    return json.dumps({"usage": {"prompt_tokens": 0, "completion_tokens": tokens}}).encode()


def _overflow_attempt(
    path: Path, status: int, tokens: int, *, kind: str, reset: bool
) -> tuple[Budget, dict[str, object]]:
    payload = _usage_body(tokens)
    body = _event(payload) if kind == "sse" else payload
    headers = {
        "Content-Type": "text/event-stream" if kind == "sse" else "application/json",
    }
    if kind == "sse" or reset:
        response = httpx.Response(status, headers=headers, stream=_Chunks(body, reset=reset))
    else:
        response = httpx.Response(status, headers=headers, content=body)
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


def _assert_halt(path: Path, budget: Budget, attempt: dict[str, object], tokens: int) -> None:
    assert attempt["reserved_usd"] == OVERFLOW_HOLD
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == sys.float_info.max
    assert attempt["cost_usd"] > attempt["reserved_usd"]
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"] == {"prompt_tokens": 0, "completion_tokens": tokens}
    settle = json.loads(path.read_text().splitlines()[-1])
    assert settle["event"] == "settle"
    assert settle["usd"] == sys.float_info.max
    assert settle["reservation_exceeded"] is True
    assert settle["cost_basis"] == "uncached_input_upper_bound"
    assert settle["usage"]["completion_tokens"] == tokens
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.01, {})
    reopened = Budget(path, 2.5)
    assert reopened.halted
    assert reopened.charged == sys.float_info.max
    with pytest.raises(ValueError, match="halted"):
        reopened.reserve(0.01, {})


@pytest.mark.parametrize(
    ("status", "kind", "reset", "tokens"),
    [
        (429, "json", False, 10**309),
        (429, "json", True, 10**309),
        (429, "sse", False, 10**309),
        (429, "sse", True, 10**309),
        (200, "json", False, 10**309),
        (200, "sse", False, 10**309),
        (429, "json", False, ABOVE_FLOAT_MAX),
        (429, "json", False, 10**308),
        (200, "json", False, 10**308),
    ],
    ids=[
        "json-429-eof",
        "json-429-reset",
        "sse-429-eof",
        "sse-429-reset",
        "json-200-eof",
        "sse-200-eof",
        "json-429-above-float-max",
        "control-10**308-429",
        "control-10**308-200",
    ],
)
def test_whole_token_count_above_float_max_halts(
    tmp_path: Path, status: int, kind: str, reset: bool, tokens: int
) -> None:
    path = tmp_path / "budget.jsonl"
    budget, attempt = _overflow_attempt(path, status, tokens, kind=kind, reset=reset)
    _assert_halt(path, budget, attempt, tokens)
    if reset:
        assert attempt["status"] == "transport_error"
        assert attempt["http_status"] == status
        if kind == "json":
            assert attempt["complete_rate_limit"] is True
        else:
            assert "complete_rate_limit" not in attempt
    else:
        assert attempt["status"] == status
    assert attempt["cost_basis"] != "rate_limit_without_usage"


def test_whole_tokens_keeps_integers_past_the_float_maximum() -> None:
    assert _whole_tokens(10**309) == 10**309
    assert _whole_tokens(ABOVE_FLOAT_MAX) == ABOVE_FLOAT_MAX
    assert _whole_tokens(10**308) == 10**308
    assert _whole_tokens(10.0) == 10
    assert _whole_tokens(10.5) is None
    assert _whole_tokens(True) is None
    assert _whole_tokens(-1) is None
    assert _whole_tokens(-(10**309)) is None
    priced = _settle_token_usage(
        {"prompt_tokens": 0, "completion_tokens": 10**309}, OVERFLOW_PRICES
    )
    assert priced is not None
    cost, basis, stored = priced
    assert cost == sys.float_info.max
    assert basis == "uncached_input_upper_bound"
    assert stored["completion_tokens"] == 10**309


def _sse_attempt(path: Path, body: bytes, *, status: int, reset: bool) -> dict[str, object]:
    response = httpx.Response(
        status,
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
        assert asyncio.run(run()).status_code == status
    assert not budget.halted
    return meter.calls[0]


@pytest.mark.parametrize("status", [429, 200])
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
        (
            _event(USAGE) + _event(b'{"usage":{"prompt_tokens":0,"completion_tokens":0}}'),
            {"prompt_tokens": 0, "completion_tokens": 0},
            0.0,
        ),
        (
            _event(USAGE) + _event(b'{"usage":{"prompt_tokens":1.5,"completion_tokens":0}}'),
            {"prompt_tokens": 100, "completion_tokens": 50},
            PRICED,
        ),
    ],
    ids=["newer-lower", "newer-higher", "newer-whole-zero", "newer-unpriceable"],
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
    "sentinel,payload",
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
    assert attempt["http_status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == PRICED
    assert "complete_rate_limit" not in attempt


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
    assert attempt["usage"] == {"prompt_tokens": 100, "completion_tokens": 50}


def _strong(score: float, threshold: float) -> None:
    assert certification(score, threshold, "feat", "prompt", {}) == ("strong", "calibrated")


def test_exact_empty_risk_above_epsilon_is_infeasible() -> None:
    scores, regrets, epsilon = [0.5, 0.5], [1.0, 1.0], 1 / 3
    assert Fraction(epsilon) * 3 - 1 < 0
    assert float(Fraction(1, 3)) == epsilon
    assert crc_lambda(scores, regrets, epsilon) == 1.0
    threshold = certified_lambda(scores, regrets, epsilon)
    assert threshold == 1.0
    _strong(0.6, threshold)
    _strong(1.0, threshold)
    _strong(0.5, threshold)

    mixed = certified_lambda([0.2, 0.9], [1.0, 1.0], epsilon)
    assert crc_lambda([0.2, 0.9], [1.0, 1.0], epsilon) == mixed == 1.0
    _strong(0.95, mixed)

    sixth = float(Fraction(1, 6))
    assert crc_lambda([0.5] * 5, [1.0] * 5, sixth) == 1.0
    assert certified_lambda([0.5] * 5, [1.0] * 5, sixth) == 1.0


def test_float_floor_below_exact_ratio_stays_infeasible_for_positive_regret() -> None:
    infeasible: list[int] = []
    for count in range(2, 402):
        true = Fraction(1, count)
        epsilon = float(true)
        if not epsilon < true:
            continue
        n = count - 1
        infeasible.append(n)
        assert crc_lambda([0.5] * n, [1.0] * n, epsilon) == 1.0
        assert certified_lambda([0.5] * n, [1.0] * n, epsilon) == 1.0
    assert infeasible[0] == 2
    assert 5 in infeasible
    assert len(infeasible) == 241


def test_feasible_crc_sets_keep_their_thresholds() -> None:
    assert crc_lambda([0.2, 0.8, 0.8], [1, 1, 1], 0.5) == 0.8
    assert certified_lambda([0.2, 0.8, 0.8], [1, 1, 1], 0.5) == 0.8
    assert certification(0.9, 0.8, "feat", "prompt", {}) == ("cheap", "calibrated")
    assert certification(0.8, 0.8, "feat", "prompt", {}) == ("strong", "calibrated")
    # Exact empty risk equals epsilon, so the tied score is the smallest cutoff.
    assert crc_lambda([0.5, 0.5, 0.5], [1.0, 1.0, 1.0], 0.25) == 0.5
    assert certified_lambda([0.5, 0.5, 0.5], [1.0, 1.0, 1.0], 0.25) == 0.5
    # float(B/(n+1)) rounds above the true ratio; empty selection stays feasible.
    above = float(Fraction(1, 5))
    assert Fraction(above) > Fraction(1, 5)
    assert crc_lambda([0.5] * 4, [1.0] * 4, above) == 0.5
    # Zero-loss floors still use the float of B/(n+1).
    assert crc_lambda([0.0, 0.0], [1.0, 1.0], 1 / 3) == 0.0
    assert certified_lambda([0.0, 0.0], [1.0, 1.0], 1 / 3) == 1.0
    assert crc_lambda([0.9] * 9, [0.0] * 9, 0.10) == 0.0
    assert certified_lambda([0.9] * 9, [0.0] * 9, 0.10) == 1.0
    scores, regrets, epsilon = [0.5] * 4, [0.1, 0.0, 0.0, 0.0], 0.22
    assert crc_lambda(scores, regrets, epsilon) == 0.0
    assert certified_lambda(scores, regrets, epsilon) == 0.0


@pytest.mark.parametrize("epsilon", [0.01, 0.02, 0.05, 0.10])
def test_shipped_grid_boundary_stays_a_selective_threshold(epsilon: float) -> None:
    n = int(round(1 / epsilon - 1))
    threshold = certified_lambda([0.5] * n, [1.0] * n, epsilon)
    assert crc_lambda([0.5] * n, [1.0] * n, epsilon) == threshold == 0.5
    assert certification(0.6, threshold, "feat", "prompt", {}) == ("cheap", "calibrated")
