"""Local regressions for the five findings in review 44."""

import asyncio
import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import httpx
import pytest
from test_fix_round43 import _Chunks
from test_fix_round43 import streaming_gateway as streaming_gateway
from test_fix_round43 import study_spec as study_spec

from certiroute.monitor.drift import score_shift
from eval import live_study
from eval.live import Budget
from eval.live_study import AcquisitionError
from eval.multibench import load_task


@pytest.fixture
def local_study(monkeypatch, study_spec):
    rows, manifest, config = load_task("gsm8k", Path("data/eval/multibench"))
    monkeypatch.setattr(live_study, "load_task", lambda *_: (rows[:100], manifest, config))
    for tier in ("cheap", "strong"):
        monkeypatch.setenv(study_spec[tier]["api_key_env"], f"{tier}-fixture")
    return {**study_spec, "train": 20, "calibration": 20, "test": 20}


def test_dkw_threshold_compares_before_float_rounding():
    for alpha, detected in ((0.7427610560635313, False), (0.7427610560635315, True)):
        with localcontext() as context:
            context.prec = 60
            distance = Decimal(5) / 6
            log_term = (Decimal(4) / Decimal.from_float(alpha)).ln()
            threshold = (log_term / 8).sqrt() + (log_term / 12).sqrt()
        assert (distance > threshold) is detected
        assert score_shift([1.0] * 4, [0.0] * 5 + [1.0], alpha=alpha, windows=1) == {
            "statistic": float(distance),
            "threshold": float(threshold),
            "detected": detected,
        }


def test_first_sse_event_allows_later_event_to_cross_chunk_boundary(streaming_gateway):
    first = b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
    tail = b"data: [DONE]\n\n"
    unicode_tail = 'data: {"choices":[{"delta":{"content":"é"}}]}\n\n'.encode()
    for event, split in ((tail, 0), (tail, 2), (unicode_tail, unicode_tail.index(b"\xc3") + 1)):
        response, calls = streaming_gateway(first + event[:split], event[split:])
        assert (
            response.status_code,
            response.headers["x-certiroute-tier"],
            response.content,
            calls,
        ) == (200, "cheap", first + event, ["cheap-v1"])


def test_journal_replay_halts_on_decimal_overage_hidden_by_float(tmp_path):
    path = tmp_path / "journal.jsonl"
    reserve = b'{"event":"reserve","id":"a","usd":0.25}\n'
    settled = b'{"event":"settle","id":"a","usd":0.125}\n'
    overage = b'{"event":"settle","id":"a","usd":0.25000000000000001}\n'
    path.write_bytes(reserve + settled + overage)

    budget = Budget(path, 1.0)

    assert budget.entries == {"a": 0.25}
    assert budget.charged == 0.25
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.125, {})
    assert path.read_bytes() == reserve + settled + overage

    same_float = b'{"event":"settle","id":"a","usd":0.25}\n'
    path.write_bytes(reserve + settled + same_float + overage)
    assert Budget(path, 1.0).halted

    precise_hold = reserve.replace(b"0.25", b"0.24999999999999999")
    path.write_bytes(precise_hold)
    assert Budget(path, 1.0).charged == 0.25
    recovery = json.loads(path.read_bytes().splitlines()[-1], parse_float=Decimal)
    assert recovery["usd"] == Decimal("0.24999999999999999")
    assert not Budget(path, 1.0).halted


def test_catalog_http_failure_survives_body_reset(tmp_path, monkeypatch, local_study):
    calls = []
    reset = False

    async def upstream(_transport, request):
        calls.append((request.method, request.url.path))
        return httpx.Response(
            503,
            headers={"Content-Type": "application/json"},
            stream=_Chunks(b'{"error":"fixture"}', reset=reset),
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    expected = {
        "provider": "Groq",
        "http_status": 503,
        "hint": "Model catalog request failed.",
    }
    message = r"Groq: HTTP 503\. Model catalog request failed"
    keys = {"cheap": "fixture", "strong": "fixture"}
    for reset_body in (False, True):
        reset = reset_body
        with pytest.raises(AcquisitionError, match=message) as caught:
            asyncio.run(live_study.preflight(local_study, keys))
        assert caught.value.diagnostic == expected

    config = tmp_path / "study.json"
    config.write_text(json.dumps(local_study), encoding="utf-8")
    out, journal = tmp_path / "pilot", tmp_path / "journal.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.live_study",
            "--mode",
            "pilot",
            "--execute",
            "--config",
            str(config),
            "--out",
            str(out),
            "--journal",
            str(journal),
        ],
    )
    with pytest.raises(SystemExit, match=message):
        live_study.main()
    saved = json.loads((out / "results.json").read_bytes())
    assert (saved["status"], saved["error_type"], saved["failure"]) == (
        "incomplete",
        "AcquisitionError",
        expected,
    )
    assert calls == [("GET", "/openai/v1/models")] * 3
    assert not journal.exists()


def test_full_study_retries_priced_429_after_read_reset(tmp_path, monkeypatch, local_study):
    tiers_by_host = {
        httpx.URL(local_study[tier]["base_url"]).host: tier for tier in ("cheap", "strong")
    }
    body = b'{"error":"fixture","usage":{"prompt_tokens":3,"completion_tokens":2}}'
    cost = 8.25e-7
    calls = []
    post_times = []
    waits = []
    reset = False
    response_body = body

    async def upstream(_transport, request):
        tier = tiers_by_host[request.url.host]
        calls.append((tier, request.method))
        if request.method == "GET":
            assert request.url.path.endswith("/models")
            return httpx.Response(200, json={"data": [{"id": local_study[tier]["model"]}]})
        assert tier == "cheap"
        assert request.url.path.endswith("/chat/completions")
        post_times.append(sum(waits))
        return httpx.Response(
            429,
            headers={"Content-Type": "application/json"},
            stream=_Chunks(response_body, reset=reset),
        )

    async def sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    for case, reset_body, fixture_body, expected_times in (
        ("clean", False, body, [0, 60, 180, 420]),
        ("reset", True, body, [0, 60, 180, 420]),
        ("truncated", True, b'{"nested":' + body, [0]),
    ):
        reset, response_body = reset_body, fixture_body
        out = tmp_path / case
        out.mkdir()
        calls.clear()
        post_times.clear()
        waits.clear()
        budget = Budget(out / "journal.jsonl", 1.0)
        with pytest.raises(AcquisitionError, match="Groq: HTTP 429"):
            asyncio.run(live_study.study(local_study, out, budget, interval_seconds=0))

        observations = [
            json.loads(line) for line in (out / "responses.jsonl").read_bytes().splitlines()
        ]
        attempts = [attempt for row in observations for attempt in row["attempts"]]
        count = len(expected_times)
        assert post_times == expected_times
        assert calls == [("cheap", "GET"), ("strong", "GET")] + [("cheap", "POST")] * count
        assert [row["status"] for row in observations] == [
            None if case == "truncated" else 429
        ] * count
        status = "transport_error" if reset else 429
        assert [(a["status"], a["cost_usd"]) for a in attempts] == [(status, cost)] * count
        if reset:
            assert all(a["http_status"] == 429 for a in attempts)
        assert all(a["cost_known"] and a["usage"]["prompt_tokens"] == 3 for a in attempts)
        assert Budget(budget.path, 1.0).charged == budget.charged == count * cost
