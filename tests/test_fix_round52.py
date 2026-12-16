"""Regressions for exact live charge totals and snapshot token counts."""

import asyncio
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from test_fix_round48 import UNIT_PRICES, _post

from eval.live import Budget, summarize_calls
from eval.live_study import study
from eval.publish_live import export_snapshot, verify_snapshot


@pytest.mark.parametrize("token", ["9007199254740993", "9007199254740993.0"])
def test_openrouter_settles_integer_and_decimal_charges_exactly(tmp_path: Path, token: str) -> None:
    path = tmp_path / "budget.jsonl"
    budget, meter = _post(
        path,
        httpx.Response(429, content=f'{{"usage":{{"cost":{token}}}}}'),
        UNIT_PRICES,
        host="openrouter.ai",
        model="openrouter/auto",
    )

    row = json.loads(path.read_bytes().splitlines()[-1], parse_float=Decimal)
    assert meter.calls[0]["cost_basis"] == "provider_reported"
    assert row["usd"] == 9007199254740993
    assert row["reservation_exceeded"] is True
    assert budget.halted and Budget(path, budget.limit).halted


@pytest.mark.parametrize("observations", [False, True], ids=["attempts", "observations"])
def test_summary_sums_exact_charges_before_rounding(tmp_path: Path, observations: bool) -> None:
    path = tmp_path / "budget.jsonl"
    calls = []
    for _ in range(2):
        budget, meter = _post(
            path,
            httpx.Response(200, content='{"usage":{"cost":2e-324}}'),
            UNIT_PRICES,
            host="openrouter.ai",
            model="openrouter/auto",
        )
        (attempt,) = meter.calls
        assert attempt["cost_usd"] == 0.0
        calls.append(dict(attempt, attempts=[attempt]) if observations else attempt)

    assert summarize_calls(calls)["cost_usd"] == 5e-324
    assert budget.charged == Budget(path, budget.limit).charged == 5e-324


def test_pilot_reports_exact_current_run_charges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec["pricing_as_of"] = date.today().isoformat()
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    providers = {httpx.URL(spec[tier]["base_url"]).host: spec[tier] for tier in ("cheap", "strong")}
    for provider in providers.values():
        monkeypatch.setenv(provider["api_key_env"], "fixture-key")
        provider.update(input=1e-20, cached_input=1e-20, output=1e-20)

    async def upstream(_transport, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            model = providers[request.url.host]["model"]
            return httpx.Response(200, json={"data": [{"id": model}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "7"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 0},
            },
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    path = tmp_path / "budget.jsonl"
    prior = Budget(path, spec["budget_usd"])
    prior.settle(prior.reserve(0.75, {}), 0.75, {})
    pilot = Budget(path, spec["budget_usd"], run_limit=spec["pilot_budget_usd"])
    report = asyncio.run(study(spec, tmp_path, pilot, pilot_requests=10, interval_seconds=0))

    assert report["budget_charged_usd_including_prior_runs"] == 0.75
    assert report["upstream_attempts"]["cost_usd"] == 1e-25
    assert report["pilot_charged_usd"] == 1e-25


@pytest.mark.parametrize("offset", [0, 1], ids=["correct", "off-by-one"])
def test_snapshot_checks_large_token_counts_exactly(tmp_path: Path, offset: int) -> None:
    with Path("data/eval/gsm8k-full/paired.jsonl").open(encoding="utf-8") as stream:
        case = json.loads(next(stream))
    count = 10**309
    usage = {"prompt_tokens": count, "completion_tokens": 0, "cost_in_usd_ticks": 1}
    _, meter = _post(
        tmp_path / "budget.jsonl",
        httpx.Response(200, json={"usage": usage}),
        UNIT_PRICES,
        host="api.x.ai",
        model="grok-4.20-0309-non-reasoning",
    )
    (attempt,) = meter.calls
    row = {
        "id": case["id"],
        "phase": "test",
        "ok": True,
        "output": str(case["expected"]),
        "quality": 1.0,
        "regret": 0.0,
        "cost_usd": attempt["cost_usd"],
        "cost_known": True,
        "latency_ms": 1,
        "attempts": [attempt],
    }
    summary = summarize_calls([row])
    assert summary["known_prompt_tokens"] == count
    summary["known_prompt_tokens"] += offset
    report = {
        "status": "complete",
        "spec": {"cheap": UNIT_PRICES, "strong": UNIT_PRICES},
        "summaries": {"cheap-only": summary},
        "observations": [
            dict(row, policy="cheap-only"),
            dict(row, policy="strong-only", attempts=[dict(attempt, tier="strong")]),
            dict(row, policy="CertiRoute"),
        ],
    }
    (tmp_path / "results.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "splits.json").write_text(
        json.dumps({"train": [], "calibration": [], "test": [case["id"]]}), encoding="utf-8"
    )
    out = tmp_path / "public"
    digest = export_snapshot(tmp_path, out)

    if offset:
        with pytest.raises(ValueError, match="Metric mismatch: cheap-only / known_prompt_tokens"):
            verify_snapshot(out, digest)
    else:
        verify_snapshot(out, digest)
