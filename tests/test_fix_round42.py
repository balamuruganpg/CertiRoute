"""Regression tests for the seven local contracts in review 42."""

import asyncio
import json
from datetime import date
from fractions import Fraction
from math import nextafter
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.config import INSECURE_LOCAL_API_KEY, Settings
from certiroute.gateway.app import create_app
from eval.live import Budget, MeteredTransport, summarize_calls
from eval.live_study import AcquisitionError, study

_TEXT_FRAME = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
_DONE_FRAME = b"data: [DONE]\n\n"


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes, reset: bool = False) -> None:
        self.chunks = chunks
        self.reset = reset

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.reset:
            raise httpx.ReadError("fixture reset")


def test_published_bearer_rejects_truthy_environment_alias(monkeypatch):
    monkeypatch.delenv("CERTIROUTE_API_KEY", raising=False)
    monkeypatch.setenv("CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY", "true")
    app = create_app(Settings(_env_file=None))

    async def get_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://gateway.test"
        ) as client:
            return await client.get(
                "/v1/models", headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"}
            )

    response = asyncio.run(get_models())
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "api_key_not_configured"


def test_crc_accepts_a_threshold_at_exact_corrected_risk_equality():
    scores, regrets, epsilon = [0.5] * 4, [0.1, 0, 0, 0], 0.22
    assert (1 + Fraction.from_float(regrets[0])) / 5 == Fraction.from_float(epsilon)
    assert (1 + regrets[0]) / 5 > epsilon
    assert (crc_lambda(scores, regrets, epsilon), certified_lambda(scores, regrets, epsilon)) == (
        0.0,
        0.0,
    )
    assert crc_lambda(scores, [nextafter(0.1, 1.0), 0, 0, 0], epsilon) == 0.5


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
            chunks = cheap_chunks if model == "cheap-v1" else (_TEXT_FRAME, _DONE_FRAME)
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=_Chunks(*chunks)
            )

        app = create_app(settings, transport=httpx.MockTransport(upstream))

        async def request() -> httpx.Response:
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app, raise_app_exceptions=False),
                    base_url="http://gateway.test",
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


def test_malformed_sse_finish_reason_falls_back_to_strong(streaming_gateway):
    frame = b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":[]}]}\n\n'
    response, calls = streaming_gateway(frame, _DONE_FRAME)
    assert (response.status_code, calls) == (200, ["cheap-v1", "strong-v1"])
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.content == _TEXT_FRAME + _DONE_FRAME


def test_unframed_json_with_sse_content_type_falls_back_to_strong(streaming_gateway):
    response, calls = streaming_gateway(b'{"choices":[{"delta":{"content":"hello"}}]}')
    assert (response.status_code, calls) == (200, ["cheap-v1", "strong-v1"])
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == _TEXT_FRAME + _DONE_FRAME


def test_invalid_utf8_tail_preserves_usage_received_before_reset(tmp_path):
    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://cheap.test/v1/chat/completions")
        return httpx.Response(
            429,
            headers={"Content-Type": "application/json"},
            stream=_Chunks(
                b'{"model":"cheap-v1","usage":{"prompt_tokens":3,"completion_tokens":2}}',
                b"\n\xff",
                reset=True,
            ),
        )

    journal = tmp_path / "journal.jsonl"
    budget = Budget(journal, 1)
    prices = {"tier": "cheap", "model": "cheap-v1", "input": 1, "output": 2}
    meter = MeteredTransport(httpx.MockTransport(upstream), budget, {"cheap.test": prices})

    async def run() -> None:
        async with httpx.AsyncClient(transport=meter) as client:
            with pytest.raises(httpx.ReadError, match="fixture reset"):
                await client.post(
                    "https://cheap.test/v1/chat/completions",
                    json={"model": "cheap-v1", "max_tokens": 10, "messages": []},
                )

    asyncio.run(run())
    (attempt,) = meter.calls
    totals = summarize_calls(meter.calls)
    assert (attempt["status"], attempt["http_status"]) == ("transport_error", 429)
    assert (attempt["cost_known"], attempt["usage"], budget.charged) == (
        True,
        {"prompt_tokens": 3, "completion_tokens": 2},
        0.000007,
    )
    assert (totals["known_prompt_tokens"], totals["known_completion_tokens"]) == (3, 2)
    assert Budget(journal, 1).charged == 0.000007


def test_late_orphan_recovery_cannot_make_an_actual_settlement_reducible(tmp_path):
    journal = tmp_path / "journal.jsonl"
    saved = (
        '{"event":"reserve","id":"a","usd":0.1}\n'
        '{"event":"settle","id":"a","usd":0.06}\n'
        '{"event":"settle","id":"a","usd":0.1,"recovered":"unsettled_reservation"}\n'
        '{"event":"settle","id":"a","usd":0.04}\n'
    )
    journal.write_text(saved, encoding="utf-8")
    assert Budget(journal, 1).charged == 0.1
    assert journal.read_text(encoding="utf-8") == saved


def test_acquisition_diagnostic_retains_http_status_after_reset(tmp_path, monkeypatch):
    spec = json.loads(Path("configs/live.study.json").read_bytes())
    spec["pricing_as_of"] = date.today().isoformat()
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    tiers_by_host = {httpx.URL(spec[tier]["base_url"]).host: tier for tier in ("cheap", "strong")}
    for tier in tiers_by_host.values():
        monkeypatch.setenv(spec[tier]["api_key_env"], f"{tier}-fixture")
    calls: list[tuple[str, str]] = []

    async def upstream(_transport, request: httpx.Request) -> httpx.Response:
        tier = tiers_by_host[request.url.host]
        calls.append((tier, request.method))
        if request.method == "GET":
            assert request.url.path.endswith("/models")
            return httpx.Response(200, json={"data": [{"id": spec[tier]["model"]}]})
        assert request.url.path.endswith("/chat/completions")
        assert tier == "cheap"
        assert json.loads(request.content)["model"] == "openai/gpt-oss-20b"
        return httpx.Response(
            402, headers={"Content-Type": "application/json"}, stream=_Chunks(b"{", reset=True)
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", upstream)
    budget = Budget(tmp_path / "journal.jsonl", 1)
    with pytest.raises(AcquisitionError) as caught:
        asyncio.run(study(spec, tmp_path, budget, pilot_requests=10, interval_seconds=0))
    assert calls == [("cheap", "GET"), ("strong", "GET"), ("cheap", "POST")]
    observation = json.loads((tmp_path / "responses.jsonl").read_text(encoding="utf-8"))
    (attempt,) = observation["attempts"]
    assert (attempt["status"], attempt["http_status"]) == ("transport_error", 402)
    assert caught.value.diagnostic == {
        "provider": "Groq",
        "http_status": 402,
        "hint": "Check provider credits and API-key spending limits before retrying.",
    }
    assert "Groq: HTTP 402" in str(caught.value)
