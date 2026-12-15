"""Regressions for exact live billing and snapshot verification in review 51."""

import asyncio
import hashlib
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from test_fix_round48 import MESSAGES, UNIT_PRICES, _post

from eval.live import Budget, MeteredTransport
from eval.publish_live import _snapshot_digest, export_snapshot, verify_snapshot

SPLITS = '{"train":[],"calibration":[],"test":[]}'
MAX_DOLLARS = sys.float_info.max


@pytest.mark.parametrize("token", ["1e309", "1" + "0" * 309], ids=["scientific", "integer"])
@pytest.mark.parametrize(
    ("host", "model", "fields", "cost", "basis"),
    [
        ("openrouter.ai", "openrouter/auto", "", MAX_DOLLARS, "provider_reported"),
        (
            "api.groq.com",
            "cheap-v1",
            '"prompt_tokens":1,"completion_tokens":1,',
            2e-6,
            "uncached_input_upper_bound",
        ),
    ],
    ids=["openrouter", "groq"],
)
def test_untyped_429_recovers_raw_overflow_before_sse_trailer(
    tmp_path: Path, token: str, host: str, model: str, fields: str, cost: float, basis: str
) -> None:
    response = httpx.Response(
        429,
        content=(
            f'{{"usage":{{{fields}"cost":{token}}}}}'
            '\ndata: {"usage":{"cost":0,"prompt_tokens":0,"completion_tokens":0}}\n\n'
        ),
    )
    budget, meter = _post(tmp_path / "budget.jsonl", response, UNIT_PRICES, host=host, model=model)

    assert (meter.calls[0]["cost_basis"], meter.calls[0]["cost_usd"]) == (basis, cost)
    for ledger in (budget, Budget(budget.path, budget.limit)):
        assert ledger.charged == cost
        assert ledger.halted is (cost == MAX_DOLLARS)


@pytest.mark.parametrize("token", ["1e4300", "1" + "0" * 4300], ids=["scientific", "integer"])
def test_complete_sse_429_bills_an_overlong_integer(tmp_path: Path, token: str) -> None:
    response = httpx.Response(
        429,
        headers={"Content-Type": "text/event-stream"},
        content=f'data: {{"usage":{{"cost":{token}}}}}\n\ndata: [DONE]\n\n',
    )
    budget, meter = _post(
        tmp_path / "budget.jsonl",
        response,
        UNIT_PRICES,
        host="openrouter.ai",
        model="openrouter/auto",
    )

    assert (meter.calls[0]["cost_basis"], meter.calls[0]["cost_usd"]) == (
        "provider_reported",
        MAX_DOLLARS,
    )
    assert budget.halted and Budget(budget.path, budget.limit).halted


def test_positive_token_charge_survives_float_underflow_and_replay(tmp_path: Path) -> None:
    cap = 1.5e-323
    response = httpx.Response(200, content='{"usage":{"prompt_tokens":1,"completion_tokens":1}}')
    budget, meter = _post(
        tmp_path / "budget.jsonl", response, {"input": 1e-320, "output": 1e-320}, limit=cap
    )

    assert meter.calls[0]["cost_usd"] == 0
    hold, settlement = [
        json.loads(line, parse_float=Decimal) for line in budget.path.read_bytes().splitlines()
    ]
    assert settlement["usd"] == Decimal("2e-326")
    assert hold["usd"] == Decimal("1.166e-323")
    for ledger in (budget, Budget(budget.path, cap)):
        with pytest.raises(ValueError, match="Live budget exhausted"):
            ledger.reserve(cap, {})


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
def test_exact_reservation_over_cap_stops_before_upstream(tmp_path: Path, per_run: bool) -> None:
    path = tmp_path / "budget.jsonl"
    cap = 0.251166
    budget = Budget(path, 1 if per_run else cap, run_limit=cap if per_run else None)
    budget.settle(budget.reserve(0.25, {}), 0.25, {})
    before = path.read_bytes()
    sent = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(503, content="{}")

    prices = {"input": 1, "output": math.nextafter(1.0, math.inf)}
    spec = {"model": "cheap-v1", "tier": "cheap", **prices}
    meter = MeteredTransport(httpx.MockTransport(upstream), budget, {"api.groq.com": spec})
    request = httpx.Request(
        "POST",
        "https://api.groq.com/v1/chat/completions",
        json={"model": "cheap-v1", "messages": MESSAGES, "max_tokens": 1},
    )
    match = "Pilot budget exhausted" if per_run else "Live budget exhausted"
    with pytest.raises(ValueError, match=match):
        asyncio.run(meter.handle_async_request(request))
    assert sent == meter.calls == []
    assert path.read_bytes() == before


def test_charged_rounds_exact_recovered_totals_independent_of_journal_shape(tmp_path: Path) -> None:
    for name, amounts in (("split", ("0.1", "0.2", "1e-17")), ("single", ("0.30000000000000001",))):
        path = tmp_path / name
        path.write_text(
            "".join(
                f'{{"event":"reserve","id":"{i}","usd":{amount}}}\n'
                for i, amount in enumerate(amounts)
            )
        )
        budget = Budget(path, 1)
        assert budget.charged == Budget(path, 1).charged == 0.3
        assert len(path.read_bytes().splitlines()) == 2 * len(amounts)


def _export_attempt(tmp_path: Path, attempt: dict[str, object]) -> tuple[Path, str]:
    row = {"phase": "train", "cost_usd": attempt["cost_usd"], "attempts": [attempt]}
    report = {
        "status": "complete",
        "spec": {"cheap": UNIT_PRICES},
        "summaries": {},
        "observations": [row],
    }
    (tmp_path / "results.json").write_text(json.dumps(report))
    (tmp_path / "splits.json").write_text(SPLITS)
    out = tmp_path / "published"
    return out, export_snapshot(tmp_path, out)


@pytest.mark.parametrize("token", ["1e309", "1" + "0" * 309], ids=["scientific", "integer"])
def test_exported_saturated_provider_charge_verifies(tmp_path: Path, token: str) -> None:
    response = httpx.Response(429, content=f'{{"usage":{{"cost":{token}}}}}')
    _, meter = _post(
        tmp_path / "budget.jsonl",
        response,
        UNIT_PRICES,
        host="openrouter.ai",
        model="openrouter/auto",
    )
    assert meter.calls[0]["cost_usd"] == MAX_DOLLARS

    out, digest = _export_attempt(tmp_path, meter.calls[0])
    verify_snapshot(out, digest)


@pytest.mark.parametrize("tokens", ["", ',"prompt_tokens":1,"completion_tokens":0.5'])
def test_exported_xai_tick_charge_verifies_with_null_usage(tmp_path: Path, tokens: str) -> None:
    response = httpx.Response(429, content=f'{{"usage":{{"cost_in_usd_ticks":1{tokens}}}}}')
    _, meter = _post(
        tmp_path / "budget.jsonl",
        response,
        UNIT_PRICES,
        host="api.x.ai",
        model="grok-4.20-0309-non-reasoning",
    )

    attempt = meter.calls[0]
    assert (attempt["cost_basis"], attempt["cost_usd"], attempt["usage"]) == (
        "xai_reported_usd_ticks",
        1e-10,
        None,
    )
    out, digest = _export_attempt(tmp_path, attempt)
    verify_snapshot(out, digest)
    saved = json.loads((out / "observations.jsonl").read_bytes())["attempts"][0]
    assert saved["usage"] is None and saved["cost_in_usd_ticks"] == 1


@pytest.mark.parametrize(
    ("usage_tail", "billed", "whole"),
    [
        ('"completion_tokens":1.00000000000000001', 2e-6, False),
        ('"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":2e-324}', 1e-6, False),
        ('"completion_tokens":1.0', 2e-6, True),
        ('"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":0e-324}', 1e-6, True),
    ],
    ids=["fractional-completion", "fractional-cache", "whole-completion", "zero-cache"],
)
def test_snapshot_and_meter_check_exact_whole_usage(
    tmp_path: Path, usage_tail: str, billed: float, whole: bool
) -> None:
    usage = '{"prompt_tokens":1,' + usage_tail + "}"
    response = httpx.Response(429, content='{"usage":' + usage + "}")
    _, meter = _post(tmp_path / "budget.jsonl", response, UNIT_PRICES)
    assert meter.calls[0]["cost_usd"] == (billed if whole else 0)

    out = tmp_path / "published"
    out.mkdir()
    observations = (
        f'{{"phase":"train","cost_usd":{billed},"attempts":[{{"tier":"cheap","cost_known":true,'
        f'"cost_basis":"uncached_input_upper_bound","cost_usd":{billed},"usage":{usage}}}]}}\n'
    ).encode()
    report = {
        "spec": {"cheap": UNIT_PRICES},
        "summaries": {},
        "publication": {"observations_sha256": hashlib.sha256(observations).hexdigest()},
    }
    files = {
        "observations.jsonl": observations,
        "results.json": json.dumps(report).encode(),
        "splits.json": SPLITS.encode(),
    }
    for name, raw in files.items():
        (out / name).write_bytes(raw)

    digest = _snapshot_digest(files)
    if whole:
        verify_snapshot(out, digest)
    else:
        with pytest.raises(ValueError, match="usage"):
            verify_snapshot(out, digest)
