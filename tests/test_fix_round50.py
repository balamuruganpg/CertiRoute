"""Regressions for live billing, journal replay, and pricing in review 50."""

import hashlib
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from test_fix_round48 import UNIT_PRICES, _post

from eval.fixtures import TokenCounts, TokenPrice
from eval.live import Budget, _settle_token_usage
from eval.publish_live import _snapshot_digest, verify_snapshot


@pytest.mark.parametrize(
    "token",
    ["1.7976931348623159e308", str(17976931348623159 * 10**292)],
    ids=["scientific", "integer"],
)
def test_openrouter_overflow_without_tokens_settles_and_halts(tmp_path: Path, token: str) -> None:
    path = tmp_path / "budget.jsonl"
    response = httpx.Response(
        429,
        headers={"Content-Type": "application/json"},
        content=f'{{"usage":{{"cost":{token}}}}}',
    )
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )

    attempt = meter.calls[0]
    assert attempt["cost_basis"] == "provider_reported"
    assert attempt["cost_usd"] == sys.float_info.max
    for ledger in (budget, Budget(path, 1)):
        assert ledger.charged == sys.float_info.max
        assert ledger.halted
        with pytest.raises(ValueError, match="halted"):
            ledger.reserve(1, {})


@pytest.mark.parametrize(
    ("token", "cost", "basis"),
    [
        ("2e-324", Decimal("2e-324"), "provider_reported"),
        ("-2e-324", Decimal("2e-6"), "uncached_input_upper_bound"),
        ("-0e-999", Decimal(0), "provider_reported"),
    ],
    ids=["positive-underflow", "negative-underflow", "exact-zero"],
)
def test_openrouter_settlement_preserves_exact_amount(
    tmp_path: Path, token: str, cost: Decimal, basis: str
) -> None:
    path = tmp_path / "budget.jsonl"
    response = httpx.Response(
        200, content=f'{{"usage":{{"prompt_tokens":1,"completion_tokens":1,"cost":{token}}}}}'
    )
    budget, meter = _post(
        path, response, UNIT_PRICES, host="openrouter.ai", model="openrouter/auto", limit=1
    )

    assert meter.calls[0]["cost_basis"] == basis
    assert meter.calls[0]["cost_usd"] == float(cost)
    raw = path.read_bytes()
    row = json.loads(raw.splitlines()[-1], parse_float=Decimal)
    assert row["usd"] == cost
    for ledger in (budget, Budget(path, 1)):
        assert ledger.charged == float(cost)
        if cost:
            with pytest.raises(ValueError, match="Live budget exhausted"):
                ledger.reserve(1, {})
        else:
            ledger.settle(ledger.reserve(1, {}), 0, {})


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("2e-324", 2),
        ("-2e-324", 2),
        ("1.00000000000000001", 2),
        ("9007199254740993.0", 2),
        ("-0e-999", 0),
        ("1e0", 1),
    ],
)
def test_newest_sse_usage_requires_an_exact_whole_count(
    tmp_path: Path, token: str, expected: int
) -> None:
    response = httpx.Response(
        429,
        headers={"Content-Type": "text/event-stream"},
        content=(
            'data: {"usage":{"prompt_tokens":2,"completion_tokens":0}}\n\n'
            f'data: {{"usage":{{"prompt_tokens":{token},"completion_tokens":0}}}}\n\n'
            "data: [DONE]\n\n"
        ),
    )
    budget, meter = _post(tmp_path / "budget.jsonl", response, UNIT_PRICES)

    assert meter.calls[0]["usage"]["prompt_tokens"] == expected
    assert budget.charged == expected / 1_000_000


def test_recovered_holds_round_after_summing(tmp_path: Path) -> None:
    path = tmp_path / "budget.jsonl"
    path.write_text(
        "".join(
            f'{{"event":"reserve","id":"{i}","usd":{token}}}\n'
            for i, token in enumerate(("2e-324", "2e-324", "1e-324"))
        )
    )

    budget = Budget(path, 1e-323)
    raw = path.read_bytes()
    assert len(raw.splitlines()) == 6
    for ledger in (budget, Budget(path, 1e-323), Budget(path, 1e-323)):
        assert ledger.settled == {"0", "1", "2"}
        assert ledger.charged == 5e-324
        assert path.read_bytes() == raw

    budget.reserve(5e-324, {})
    assert budget.charged == 1e-323
    with pytest.raises(ValueError, match="Live budget exhausted"):
        budget.reserve(5e-324, {})


@pytest.mark.parametrize("token", ["0e-100000000000000000000", "1e-100000000000000000000"])
def test_replay_preserves_settlement_with_extreme_exponent(tmp_path: Path, token: str) -> None:
    path = tmp_path / "budget.jsonl"
    raw = (
        f'{{"event":"reserve","id":"a","usd":0.5}}\n{{"event":"settle","id":"a","usd":{token}}}\n'
    ).encode()
    path.write_bytes(raw)

    budgets = (Budget(path, 1), Budget(path, 1))
    assert path.read_bytes() == raw
    for budget in budgets:
        assert budget.settled == {"a"}
        assert budget.charged == 0
        if token.startswith("1"):
            with pytest.raises(ValueError, match="Live budget exhausted"):
                budget.reserve(1, {})
        else:
            budget.settle(budget.reserve(1, {}), 0, {})


@pytest.mark.parametrize("dollars", [1, int(math.nextafter(sys.float_info.max, 0))])
def test_snapshot_verifies_a_finite_cached_split(tmp_path: Path, dollars: int) -> None:
    prices = {"input": 1, "cached_input": 0.5, "output": 1}
    usage = {
        "prompt_tokens": 1,
        "completion_tokens": dollars * 10**6,
        "prompt_tokens_details": {"cached_tokens": 1},
    }
    priced = _settle_token_usage(usage, prices)
    assert priced is not None
    cost, basis, stored_usage = priced
    assert cost == float(dollars) + 0.5e-6
    attempt = {
        "tier": "cheap",
        "cost_known": True,
        "cost_basis": basis,
        "cost_usd": cost,
        "usage": stored_usage,
    }
    row = {"phase": "train", "cost_usd": cost, "attempts": [attempt]}
    raw = (json.dumps(row) + "\n").encode()
    report = {
        "spec": {"cheap": prices},
        "summaries": {},
        "publication": {"observations_sha256": hashlib.sha256(raw).hexdigest()},
    }
    files = {
        "observations.jsonl": raw,
        "results.json": json.dumps(report).encode(),
        "splits.json": b'{"train": [], "calibration": [], "test": []}',
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)

    verify_snapshot(tmp_path, _snapshot_digest(files))


def test_offline_fixture_prices_a_finite_charge_without_intermediate_overflow() -> None:
    usage = TokenCounts(prompt_tokens=1_797_693, completion_tokens=0)
    prices = TokenPrice(input_per_million=1e308, output_per_million=1)
    priced = _settle_token_usage(usage.model_dump(), {"input": 1e308, "output": 1})

    assert priced is not None
    assert prices.cost(usage) == priced[0] == 1.797693e308
