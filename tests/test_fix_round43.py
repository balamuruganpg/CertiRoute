"""Local regressions for the seven findings in review 43."""

import asyncio
import json
import math
from datetime import date
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from certiroute.config import Settings
from certiroute.gateway.app import create_app
from certiroute.monitor.drift import score_shift
from certiroute.providers.openai_compat import iter_sse_data_payloads
from eval import live_study
from eval.live import Budget
from eval.live_study import AcquisitionError, preflight, study
from eval.multibench import load_task

_TEXT_LINE = b'data: {"choices":[{"delta":{"content":"x"}}]}\n'
_STRONG_FRAME = b'data: {"choices":[{"delta":{"content":"strong"}}]}\n\n'


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes, reset: bool = False) -> None:
        self.chunks = chunks
        self.reset = reset

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.reset:
            raise httpx.ReadError("fixture reset")


@pytest.fixture
def streaming_gateway(tmp_path):
    config = tmp_path / "gateway.json"
    config.write_text(
        json.dumps(
            {
                "models": {
                    tier: {
                        "base_url": f"https://{tier}.test/v1",
                        "model": f"{tier}-v1",
                        "api_key_env": f"TEST_{tier.upper()}_KEY",
                    }
                    for tier in ("cheap", "strong")
                },
                "calibration": {
                    "artifact": str(tmp_path / "calibration.json"),
                    "allowed_epsilons": [0.05],
                    "default_epsilon": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, config_file=config, api_key=SecretStr("gateway-fixture"))

    def post(*cheap_chunks: bytes) -> tuple[httpx.Response, list[str]]:
        calls: list[str] = []

        def upstream(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            calls.append(model)
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_Chunks(*(cheap_chunks if model == "cheap-v1" else (_STRONG_FRAME,))),
            )

        app = create_app(settings, transport=httpx.MockTransport(upstream))

        async def request() -> httpx.Response:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app), base_url="http://gateway.test"
                ) as client,
            ):
                return await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer gateway-fixture"},
                    json={
                        "model": "certiroute/cheap",
                        "messages": [{"role": "user", "content": "x"}],
                        "stream": True,
                    },
                )

        return asyncio.run(request()), calls

    return post


@pytest.fixture
def study_spec(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec["pricing_as_of"] = date.today().isoformat()
    return spec


def test_dkw_threshold_is_finite_at_tiny_alpha():
    result = score_shift([0.0], [1.0], alpha=1e-308, windows=1)
    assert (result["statistic"], result["detected"]) == (1.0, False)
    assert math.isfinite(result["threshold"])
    assert result["threshold"] == pytest.approx(37.69834221828026)


def test_sse_leading_space_is_part_of_field_name(streaming_gateway):
    frame = b" " + _TEXT_LINE + b"\n"
    assert list(iter_sse_data_payloads(frame)) == []
    response, calls = streaming_gateway(frame)
    assert (response.status_code, response.headers["x-certiroute-tier"], response.content) == (
        200,
        "strong",
        _STRONG_FRAME,
    )
    assert calls == ["cheap-v1", "strong-v1"]


def test_sse_split_before_bare_data_field_falls_back(streaming_gateway):
    tail = b"data\n\n"
    assert list(iter_sse_data_payloads(_TEXT_LINE)) == []
    assert list(iter_sse_data_payloads(_TEXT_LINE + tail)) == [_TEXT_LINE.removeprefix(b"data: ")]
    response, calls = streaming_gateway(_TEXT_LINE, tail)
    assert (response.status_code, response.headers["x-certiroute-tier"], response.content) == (
        200,
        "strong",
        _STRONG_FRAME,
    )
    assert calls == ["cheap-v1", "strong-v1"]


def test_replay_skips_negative_amount_that_underflows(tmp_path):
    path = tmp_path / "journal.jsonl"
    original = (
        b'{"event":"reserve","id":"a","usd":0.25}\n{"event":"settle","id":"a","usd":-1e-400}\n'
    )
    path.write_bytes(original)

    budget = Budget(path, 1.0)

    assert (budget.entries, budget.charged) == ({"a": 0.25}, 0.25)
    recovered = path.read_bytes()
    assert recovered.startswith(original)
    (settlement,) = recovered[len(original) :].splitlines()
    assert json.loads(settlement) == {
        "event": "settle",
        "id": "a",
        "usd": 0.25,
        "reservation_exceeded": False,
        "recovered": "unsettled_reservation",
    }
    assert Budget(path, 1.0).charged == 0.25
    assert path.read_bytes() == recovered


def test_replay_halts_when_later_settlement_exceeds_reserve(tmp_path):
    path = tmp_path / "journal.jsonl"
    original = (
        b'{"event":"reserve","id":"a","usd":0.25}\n'
        b'{"event":"settle","id":"a","usd":0.125}\n'
        b'{"event":"settle","id":"a","usd":0.375}\n'
    )
    path.write_bytes(original)

    budget = Budget(path, 1.0)

    assert budget.charged == 0.375
    assert budget.halted
    with pytest.raises(ValueError, match="halted"):
        budget.reserve(0.125, {})
    assert path.read_bytes() == original


def test_full_acquisition_retries_complete_rate_limit_after_reset(
    tmp_path, monkeypatch, study_spec
):
    rows, manifest, config = load_task("gsm8k", Path("data/eval/multibench"))
    # A bounded local sample still fills the bundled spec's 240 study slots.
    pool = rows[:300], manifest, config
    monkeypatch.setattr(live_study, "load_task", lambda *_: pool)
    for tier in ("cheap", "strong"):
        monkeypatch.setenv(study_spec[tier]["api_key_env"], f"{tier}-fixture")
    tiers_by_host = {
        httpx.URL(study_spec[tier]["base_url"]).host: tier for tier in ("cheap", "strong")
    }

    def run(case: str, body: bytes, *, reset: bool):
        out = tmp_path / case
        out.mkdir()
        calls = []
        waits = []
        post_times = []

        async def sleep(delay):
            waits.append(delay)

        async def upstream(_transport, request):
            tier = tiers_by_host[request.url.host]
            calls.append((tier, request.method))
            if request.method == "GET":
                assert request.url.path.endswith("/models")
                return httpx.Response(200, json={"data": [{"id": study_spec[tier]["model"]}]})
            assert tier == "cheap"
            assert request.url.path.endswith("/chat/completions")
            post_times.append(sum(waits))
            return httpx.Response(
                429,
                headers={"Content-Type": "application/json"},
                stream=_Chunks(body, reset=reset),
            )

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
        monkeypatch.setattr(asyncio, "sleep", sleep)
        budget = Budget(out / "journal.jsonl", 1.0)
        with pytest.raises(AcquisitionError, match="Groq: HTTP 429"):
            asyncio.run(study(study_spec, out, budget, interval_seconds=0))

        assert calls == [("cheap", "GET"), ("strong", "GET")] + [("cheap", "POST")] * len(
            post_times
        )
        observations = [
            json.loads(line) for line in (out / "responses.jsonl").read_bytes().splitlines()
        ]
        return post_times, observations, budget.charged

    for case, reset in (("clean-eof", False), ("complete-reset", True)):
        post_times, observations, charge = run(case, b'{"error":"fixture"}', reset=reset)
        assert post_times == [0, 60, 180, 420]
        assert len(observations) == 4
        for observation in observations:
            (attempt,) = observation["attempts"]
            assert (observation["status"], attempt["status"], attempt["cost_usd"]) == (429, 429, 0)
            assert attempt["cost_basis"] == "rate_limit_without_usage"
        assert charge == 0

    post_times, observations, charge = run("truncated-reset", b'{"error":', reset=True)
    assert post_times == [0]
    (observation,) = observations
    (attempt,) = observation["attempts"]
    assert (observation["status"], attempt["status"], attempt["http_status"]) == (
        None,
        "transport_error",
        429,
    )
    assert charge == attempt["reserved_usd"] > 0


def test_catalog_preflight_diagnostic_describes_catalog_failure(monkeypatch, study_spec):
    calls = []

    async def upstream(_transport, request):
        calls.append((request.method, request.url.path))
        return httpx.Response(503, json={"error": "fixture"})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    with pytest.raises(AcquisitionError) as caught:
        asyncio.run(preflight(study_spec, {"cheap": "fixture-key", "strong": "fixture-key"}))

    assert calls == [("GET", "/openai/v1/models")]
    assert caught.value.diagnostic["provider"] == "Groq"
    assert caught.value.diagnostic["http_status"] == 503
    assert "catalog" in str(caught.value).lower()
    assert "reservation" not in str(caught.value).lower()
