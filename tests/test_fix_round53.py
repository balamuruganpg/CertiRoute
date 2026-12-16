"""Regressions for exact checkpoint, snapshot, pilot and fixture arithmetic."""

import asyncio
import json
import math
import sys
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from eval import live_study
from eval.decimal_amounts import JSONFloat
from eval.fixtures import TokenCounts, TokenPrice
from eval.live import Budget, _settle_token_usage, sum_call_costs, summarize_calls
from eval.live_recovery import load_checkpoint
from eval.live_study import study, validate_pilot_report
from eval.publish_live import _snapshot_digest, _snapshot_files, export_snapshot, verify_snapshot


def test_checkpoint_restores_exact_charge_and_retained_hold(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "budget.jsonl", 1)
    amount = JSONFloat("2e-324")
    observations = []
    for ok in (False, True):
        ident = budget.reserve(0.01 if ok else amount, {})
        budget.settle(ident, amount, {})
        observations.append(
            {
                "id": "case",
                "phase": "acquisition",
                "policy": "cheap-only",
                "output": "7" if ok else "",
                "ok": ok,
                "status": 200 if ok else 503,
                "cost_known": ok,
                "latency_ms": 1,
                "cost_usd": 0.0,
                "attempts": [{"id": ident, "tier": "cheap", "cost_usd": amount}],
            }
        )
    splits = {"train": ["case"], "calibration": []}
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    (tmp_path / "responses.jsonl").write_text(
        "".join(json.dumps(observation) + "\n" for observation in observations)
    )
    budget = Budget(budget.path, budget.limit)

    resumed = load_checkpoint(tmp_path, splits, budget)

    assert summarize_calls(resumed)["cost_usd"] == summarize_calls(observations)["cost_usd"]
    assert summarize_calls(resumed)["cost_usd"] == budget.charged == 5e-324


def _export(
    root: Path, observations: list[dict[str, Any]], summaries: dict[str, Any]
) -> tuple[Path, str]:
    prices = {"input": 1, "output": 1}
    report = {
        "status": "complete",
        "spec": {"cheap": prices, "strong": prices},
        "observations": observations,
        "summaries": summaries,
    }
    (root / "results.json").write_text(json.dumps(report))
    (root / "splits.json").write_text(
        json.dumps(
            {
                "train": [],
                "calibration": [],
                "test": sorted({row["id"] for row in observations if row["phase"] == "test"}),
            }
        )
    )
    out = root / "public"
    return out, export_snapshot(root, out)


def test_snapshot_verifies_finite_total_from_exact_attempt_costs(tmp_path: Path) -> None:
    attempts = []
    for dollars in (int(sys.float_info.max), 2**970 - 1):
        usage = {"prompt_tokens": 0, "completion_tokens": dollars * 10**6}
        priced = _settle_token_usage(usage, {"input": 1, "output": 1})
        assert priced is not None
        cost, basis, usage = priced
        attempts.append(
            {
                "tier": "cheap",
                "cost_known": True,
                "cost_basis": basis,
                "cost_usd": cost,
                "usage": usage,
            }
        )
    total = sum_call_costs(attempts)
    assert total == sys.float_info.max
    assert math.isinf(sum(attempt["cost_usd"] for attempt in attempts))
    out, digest = _export(
        tmp_path, [{"phase": "train", "cost_usd": total, "attempts": attempts}], {}
    )

    verify_snapshot(out, digest)


def test_snapshot_verifies_exact_count_in_exponent_notation(tmp_path: Path) -> None:
    with Path("data/eval/gsm8k-full/paired.jsonl").open(encoding="utf-8") as stream:
        case = json.loads(next(stream))
    count = 10**309
    attempt = {
        "tier": "cheap",
        "cost_usd": 1e-10,
        "cost_known": True,
        "cost_basis": "xai_reported_usd_ticks",
        "usage": {"prompt_tokens": count, "completion_tokens": 0, "cost_in_usd_ticks": 1},
    }
    row = {
        "id": case["id"],
        "phase": "test",
        "ok": True,
        "output": str(case["expected"]),
        "quality": 1.0,
        "regret": 0.0,
        "cost_usd": 1e-10,
        "cost_known": True,
        "latency_ms": 1,
        "attempts": [attempt],
    }
    out, _ = _export(
        tmp_path,
        [dict(row, policy=policy) for policy in ("cheap-only", "strong-only", "CertiRoute")],
        {"cheap-only": {"known_prompt_tokens": count}},
    )
    results = out / "results.json"
    text = results.read_text()
    field = f'"known_prompt_tokens": {count}'
    assert field in text
    results.write_text(text.replace(field, '"known_prompt_tokens": 1e309'))
    verify_snapshot(out, _snapshot_digest(_snapshot_files(out)))

    results.write_text(text.replace(field, '"known_prompt_tokens": 1.000000000000000001e309'))
    with pytest.raises(ValueError, match="Metric mismatch: cheap-only / known_prompt_tokens"):
        verify_snapshot(out, _snapshot_digest(_snapshot_files(out)))


def _run_pilot(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: dict[str, Any],
    prior: float,
    completion_tokens: int,
) -> tuple[dict[str, Any], Budget]:
    spec["pricing_as_of"] = date.today().isoformat()
    rows, manifest, config = live_study.load_task("gsm8k", Path("data/eval/multibench"))
    monkeypatch.setattr(live_study, "load_task", lambda *args: (rows[:20], manifest, config))
    providers = {httpx.URL(spec[tier]["base_url"]).host: spec[tier] for tier in ("cheap", "strong")}
    for provider in providers.values():
        monkeypatch.setenv(provider["api_key_env"], "fixture-key")

    async def upstream(
        _transport: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200, json={"data": [{"id": providers[request.url.host]["model"]}]}
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "7"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": completion_tokens},
            },
        )

    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    path = root / "budget.jsonl"
    limit = spec["budget_usd"]
    ledger = Budget(path, limit)
    ledger.settle(ledger.reserve(prior, {}), prior, {})
    budget = Budget(path, limit, run_limit=spec["pilot_budget_usd"])
    report = asyncio.run(
        study(spec, root, budget, pilot_requests=spec["pilot_requests"], interval_seconds=0)
    )
    return report, Budget(path, limit)


def test_pilot_scales_subnormal_charges_before_rounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec["pilot_requests"] = 10
    for tier in ("cheap", "strong"):
        spec[tier].update(input=2e-318, cached_input=2e-318, output=2e-318)

    report, _ = _run_pilot(tmp_path, monkeypatch, spec, prior=0.75, completion_tokens=0)

    assert report["pilot_charged_usd"] == 2e-323
    assert all(summary["cost_usd"] == 1e-323 for summary in report["summaries"].values())
    assert report["projected_full_study_usd"] == 1.36e-321


def test_pilot_projection_can_equal_the_remaining_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec.update(train=25, calibration=25, test=25, max_tokens=1)
    for tier in ("cheap", "strong"):
        spec[tier].update(input=1, cached_input=1, output=1499)

    report, budget = _run_pilot(tmp_path, monkeypatch, spec, prior=2.17, completion_tokens=1)

    assert report["pilot_charged_usd"] == 0.03
    assert report["budget_charged_usd_including_prior_runs"] == budget.charged == 2.20
    assert report["projected_full_study_usd"] == 0.30
    validate_pilot_report(dict(report, eligible_for_full_study=True), spec, budget.charged)
    assert report["eligible_for_full_study"] is True
    validate_pilot_report(report, spec, budget)
    over = dict(report, projected_full_study_usd=math.nextafter(0.30, math.inf))
    with pytest.raises(ValueError, match="remaining budget"):
        validate_pilot_report(over, spec, budget.charged)
    budget.settle(budget.reserve(1e-30, {}), 1e-30, {})
    assert budget.charged == report["budget_charged_usd_including_prior_runs"]
    with pytest.raises(ValueError, match="remaining budget"):
        validate_pilot_report(report, spec, budget)


def test_fixture_keeps_integer_rate_exact_until_scaling() -> None:
    rate = 2**53 + 1
    usage = TokenCounts(prompt_tokens=1, completion_tokens=0)
    prices = TokenPrice(input_per_million=rate, output_per_million=0)
    priced = _settle_token_usage(usage.model_dump(), {"input": rate, "output": 0})

    assert priced is not None
    assert prices.cost(usage) == priced[0] == 9007199254.740993
