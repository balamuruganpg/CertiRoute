"""Regressions for arithmetic boundaries in review 49."""

import math
import sys
from pathlib import Path

import httpx
import pytest
from test_fix_round48 import UNIT_PRICES, _post

from eval.live import Budget, _settle_token_usage


@pytest.mark.parametrize("dollar_offset", [-1, 0, 1])
def test_invalid_cache_count_only_prices_exact_overflow(dollar_offset: int) -> None:
    dollars = int(sys.float_info.max) + dollar_offset
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": dollars * 10**6,
        "prompt_tokens_details": {"cached_tokens": 1},
    }
    priced = _settle_token_usage(usage, UNIT_PRICES)
    if dollar_offset <= 0:
        assert priced is None
    else:
        assert priced is not None
        assert priced[:2] == (sys.float_info.max, "uncached_input_upper_bound")


@pytest.mark.parametrize("format", ["json", "sse", "raw-429"])
@pytest.mark.parametrize("cost", [b"-1e-400", b"-0.0", b"0.0"])
def test_openrouter_rejects_negative_cost_before_rounding(
    tmp_path: Path, format: str, cost: bytes
) -> None:
    path = tmp_path / "budget.jsonl"
    body = b'{"usage":{"prompt_tokens":1,"completion_tokens":1,"cost":' + cost + b"}}"
    status = 200
    headers = {"Content-Type": "application/json"}
    if format == "sse":
        headers = {"Content-Type": "text/event-stream"}
        body = b"data: " + body + b"\n\n"
    elif format == "raw-429":
        status = 429
        headers = {}
        body += b"\ndata:\n\n"
    response = httpx.Response(status, headers=headers, content=body)
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )

    expected = (
        (2e-6, "uncached_input_upper_bound") if cost == b"-1e-400" else (0, "provider_reported")
    )
    attempt = meter.calls[0]
    assert attempt["cost_known"] is True
    assert (attempt["cost_usd"], attempt["cost_basis"]) == expected
    assert budget.charged == Budget(path, 1).charged == expected[0]


@pytest.mark.parametrize("token", ["1e-400", "1e-1000000000"])
def test_reopened_tiny_settlement_counts_toward_cap(tmp_path: Path, token: str) -> None:
    path = tmp_path / "budget.jsonl"
    raw = (
        f'{{"event":"reserve","id":"a","usd":{token}}}\n'
        f'{{"event":"settle","id":"a","usd":{token}}}\n'
    ).encode()
    path.write_bytes(raw)
    budget = Budget(path, 1)

    assert budget.settled == {"a"}
    assert budget.charged == 0
    with pytest.raises(ValueError, match="Live budget exhausted"):
        budget.reserve(1, {})
    assert path.read_bytes() == raw

    hold = math.nextafter(1, 0)
    budget.settle(budget.reserve(hold, {}), 0, {})
    with pytest.raises(ValueError, match="Live budget exhausted"):
        Budget(path, 1).reserve(1, {})
