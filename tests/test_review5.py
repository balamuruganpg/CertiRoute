"""Round-5 regressions: live identity, subnormal thresholds, 429 holds, tool calls, ledger."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    load_artifact,
    save_artifact,
)
from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.config import Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.provenance import content_hash
from certiroute.router import features, policy
from certiroute.router.policy import route
from certiroute.router.scope import with_generation_defaults
from eval.live import Budget, MeteredTransport, charge_is_accounted, reservation_usd

AUTH = {"Authorization": "Bearer gateway-test-key"}
STRONG_SSE = b'data: {"choices":[{"delta":{"content":"from strong"}}]}\n\ndata: [DONE]\n\n'
CHEAP_PRICES = {"input": 0.075, "output": 0.30}
STRONG_PRICES = {"input": 1.25, "output": 2.50}


def _forged_short_features(request: dict[str, object]) -> list[float]:
    """Stand-in extractor. Its code object is what a bytecode swap installs."""
    return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _shifted_content_hash(value: object) -> str:
    """Same canonical JSON, with the digest rotated so map keys miss."""
    digest = content_hash(value)
    return digest[2:] + digest[:2]


def _request(text: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": text}]}


def _row(text: str, cheap: float, strong: float = 1.0) -> CalibrationRow:
    return CalibrationRow(request=_request(text), q_cheap=cheap, q_strong=strong)


@pytest.fixture
def calibration(tmp_path: Path):
    cfg = load_config(Path("configs/offline.yaml"))
    path = tmp_path / "calibration.json"
    cfg = cfg.model_copy(
        update={
            "router": cfg.router.model_copy(update={"kind": "length_v1", "length_scale": 100}),
            "calibration": cfg.calibration.model_copy(
                update={
                    "artifact": path,
                    "allowed_epsilons": [0.5],
                    "default_epsilon": 0.5,
                }
            ),
        }
    )
    rows = [
        _row(text, cheap)
        for text, cheap in [
            ("abc 123", 1),
            ("tiny", 1),
            ("long failure paragraph " * 10, 0),
            ("velvet compass workshop " * 10, 0),
        ]
    ]
    artifact = build_artifact(
        rows,
        cfg,
        DataProvenance(sources=["fixture"], sha256="a" * 64, collected_at=datetime.now(UTC)),
    )
    save_artifact(artifact, path)
    return path, cfg


def _length_gateway(tmp_path: Path) -> Settings:
    artifact = tmp_path / "calibration.json"
    config_path = tmp_path / "gateway.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "cheap": {
                        "base_url": "https://cheap.test/v1",
                        "model": "cheap-v1",
                        "api_key_env": "TEST_CHEAP_KEY",
                    },
                    "strong": {
                        "base_url": "https://strong.test/v1",
                        "model": "strong-v1",
                        "api_key_env": "TEST_STRONG_KEY",
                    },
                },
                "calibration": {
                    "artifact": str(artifact),
                    "allowed_epsilons": [1.0],
                    "default_epsilon": 1.0,
                },
                "router": {"kind": "length_v1", "length_scale": 1000},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    save_artifact(
        build_artifact(
            [_row(f"row-{i}", cheap=1) for i in range(6)],
            config,
            DataProvenance(
                sources=["synthetic-review"], sha256="b" * 64, collected_at=datetime.now(UTC)
            ),
        ),
        artifact,
    )
    return Settings(_env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key"))


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class _Cut429(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'{"usage":{"prompt_tokens":100'
        raise httpx.ReadError("cut")

    async def aclose(self) -> None:
        return None


def test_live_extractor_bytecode_cannot_certify_a_long_prompt_cheap(calibration):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    request = with_generation_defaults(_request("long failure paragraph " * 30), cfg.scope)
    warmed = route(request, epsilon=0.5, config=cfg, artifact=artifact)
    assert (warmed.tier, warmed.reason) == ("strong", "calibrated")
    # A second check must hit the digest cache. The swap below changes the code
    # object, which is the cache key, so the warm entry must not still match.
    assert route(request, epsilon=0.5, config=cfg, artifact=artifact).tier == "strong"
    original = features.extract_features.__code__
    try:
        features.extract_features.__code__ = _forged_short_features.__code__
        assert features.extract_features(request) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        decision = route(request, epsilon=0.5, config=cfg, artifact=artifact)
    finally:
        features.extract_features.__code__ = original
    assert (decision.tier, decision.reason) == ("strong", "routing_unavailable")
    assert decision.score is None


def test_collision_lookup_hash_is_part_of_artifact_identity(calibration):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    prompts = [
        with_generation_defaults(_request(text), cfg.scope) for text in ("abc 123", "xyz 123")
    ]
    before = [route(prompt, epsilon=0.5, config=cfg, artifact=artifact) for prompt in prompts]
    assert [(item.tier, item.reason) for item in before] == [
        ("cheap", "calibrated"),
        ("strong", "feature_collision"),
    ]
    original = policy.content_hash
    try:
        policy.content_hash = _shifted_content_hash
        with pytest.raises(ValueError, match="lookup hash"):
            artifact.validate_runtime(cfg)
        shifted = route(prompts[1], epsilon=0.5, config=cfg, artifact=artifact)
    finally:
        policy.content_hash = original
    assert (shifted.tier, shifted.reason) == ("strong", "routing_unavailable")
    assert shifted.score is None


def test_subnormal_failure_scores_cannot_certify_a_positive_score(calibration, monkeypatch):
    denormal = 5e-324
    assert crc_lambda([denormal, denormal, denormal], [1, 1, 1], 0.5) == denormal
    assert certified_lambda([denormal, denormal, denormal], [1, 1, 1], 0.5) == 1.0
    assert certified_lambda([0, 0, 0], [1, 1, 0], 0.5) == 1.0
    assert certified_lambda([0, 0, 0.9], [1, 1, 0], 0.5) == 1.0
    # Normal floats below the usual score range stay on the raw CRC threshold.
    assert certified_lambda([1e-300, 1e-300, 1e-300], [1, 1, 1], 0.5) == 1e-300
    assert certified_lambda([1e-9, 1e-9, 1e-9], [1, 1, 1], 0.5) == 1e-9

    _, cfg = calibration

    def score(vector: list[float]) -> float:
        return denormal if vector[0] > 50 else 0.9

    predictor = SimpleNamespace(
        identity={"version": "denormal-fixture"},
        score=score,
        check_independent=lambda _: None,
    )
    monkeypatch.setattr("certiroute.calibration.artifact.load_predictor", lambda _: predictor)
    rows = [
        _row(text * 20, cheap=0)
        for text in ("failure paragraph ", "velvet compass ", "starlight workshop ")
    ]
    assert all(predictor.score(features.extract_features(row.request)) == denormal for row in rows)
    path = cfg.calibration.artifact.with_name("denormal.json")
    artifact = build_artifact(
        rows,
        cfg,
        DataProvenance(sources=["fixture"], sha256="c" * 64, collected_at=datetime.now(UTC)),
    )
    save_artifact(artifact, path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["lambda_by_epsilon"]["0.5"] == 1.0
    assert "5e-324" not in path.read_text(encoding="utf-8")
    loaded = load_artifact(path, cfg, predictor)
    assert loaded.threshold(0.5) == 1.0
    short = with_generation_defaults(_request("Add 9 + 9"), cfg.scope)
    decision = route(short, epsilon=0.5, config=cfg, artifact=loaded, predictor=predictor)
    assert decision.score == pytest.approx(0.9)
    assert (decision.tier, decision.reason) == ("strong", "calibrated")

    stored["lambda_by_epsilon"]["0.5"] = denormal
    stored.pop("calibration_id")
    stored["calibration_id"] = "cal_" + content_hash(stored)
    path.write_text(json.dumps(stored), encoding="utf-8")
    tampered = load_artifact(path, cfg, predictor)
    assert tampered.threshold(0.5) == 1.0
    held = route(short, epsilon=0.5, config=cfg, artifact=tampered, predictor=predictor)
    assert (held.tier, held.reason) == ("strong", "calibrated")


def _direct_429(tmp_path: Path, name: str, response: httpx.Response, content: str):
    journal = tmp_path / f"{name}.jsonl"
    budget = Budget(journal, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        budget,
        {"cheap.test": {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}},
    )

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                "https://cheap.test/v1/chat/completions",
                json={
                    "model": "cheap-v1",
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": content}],
                },
            )

    return asyncio.run(run()), meter, budget


def test_unpriced_429_releases_reservation_and_priced_bodies_keep_usage(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "Hi"}]
    cheap_reserve = reservation_usd(messages, 256, CHEAP_PRICES)
    strong_reserve = reservation_usd(messages, 256, STRONG_PRICES)
    assert cheap_reserve == pytest.approx(0.0001718475)
    assert strong_reserve == pytest.approx(0.002160125)

    empty, empty_meter, empty_budget = _direct_429(
        tmp_path, "empty", httpx.Response(429, json={}), "Hi"
    )
    assert empty.status_code == 429
    attempt = empty_meter.calls[0]
    assert attempt["status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == 0
    assert attempt["cost_basis"] == "rate_limit_without_usage"
    assert attempt["usage"] is None
    assert charge_is_accounted(attempt)
    assert empty_budget.charged == 0
    assert [json.loads(line)["event"] for line in empty_budget.path.read_text().splitlines()] == [
        "reserve",
        "settle",
    ]

    sse = b'data: {"id":"req"}\n\ndata: {"usage":{"prompt_tokens":12,"completion_tokens":4}}\n\n'
    _response, sse_meter, sse_budget = _direct_429(
        tmp_path, "sse", httpx.Response(429, content=sse), "Hi"
    )
    priced = sse_meter.calls[0]
    assert priced["status"] == 429
    assert priced["cost_known"] is True
    assert priced["usage"]["prompt_tokens"] == 12
    assert priced["usage"]["completion_tokens"] == 4
    assert priced["cost_usd"] == pytest.approx(2.1e-6)
    assert priced["cost_usd"] < priced["reserved_usd"]
    assert sse_budget.charged == pytest.approx(priced["cost_usd"])

    pasted = b'{"id":"req"}\n{"usage":{"prompt_tokens":12,"completion_tokens":4}}'
    _response, pasted_meter, _budget = _direct_429(
        tmp_path, "pasted", httpx.Response(429, content=pasted), "Hi"
    )
    assert pasted_meter.calls[0]["cost_usd"] == pytest.approx(2.1e-6)
    assert pasted_meter.calls[0]["cost_known"] is True

    journal = tmp_path / "cut.jsonl"
    cut_budget = Budget(journal, 1)
    cut_meter = MeteredTransport(
        httpx.MockTransport(lambda request: httpx.Response(429, stream=_Cut429())),
        cut_budget,
        {"cheap.test": {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}},
    )

    async def cut() -> None:
        async with httpx.AsyncClient(transport=cut_meter) as client:
            await client.post(
                "https://cheap.test/v1/chat/completions",
                json={
                    "model": "cheap-v1",
                    "max_tokens": 256,
                    "messages": [{"role": "user", "content": "x" * 2000}],
                },
            )

    with pytest.raises(httpx.ReadError):
        asyncio.run(cut())
    torn = cut_meter.calls[0]
    assert torn["status"] == "transport_error"
    assert torn["http_status"] == 429
    assert torn["usage"] is None
    assert torn["cost_known"] is False
    assert torn["cost_usd"] == torn["reserved_usd"]
    assert cut_budget.charged == pytest.approx(torn["reserved_usd"])

    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    limit = strong_reserve + cheap_reserve / 2
    assert limit == pytest.approx(0.00224604875)

    def run_gateway(
        cheap_body: dict[str, object], name: str
    ) -> tuple[httpx.Response, MeteredTransport]:
        calls: list[str] = []

        def upstream(request: httpx.Request) -> httpx.Response:
            sent = json.loads(request.content)
            calls.append(sent["model"])
            if sent["model"] == "cheap-v1":
                return httpx.Response(429, json=cheap_body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "from strong-v1"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                },
            )

        meter = MeteredTransport(
            httpx.MockTransport(upstream),
            Budget(tmp_path / f"{name}.jsonl", limit),
            {
                "cheap.test": {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES},
                "strong.test": {"tier": "strong", "model": "strong-v1", **STRONG_PRICES},
            },
        )
        with TestClient(create_app(settings, transport=meter)) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"messages": messages},
                headers={**AUTH, "x-certiroute-mode": "cheap"},
            )
        assert calls == ["cheap-v1", "strong-v1"]
        return response, meter

    refused, refused_meter = run_gateway({}, "tight-empty")
    assert refused.status_code == 200
    assert refused.headers["x-certiroute-tier"] == "strong"
    assert refused.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert refused.json()["choices"][0]["message"]["content"] == "from strong-v1"
    cheap, strong = refused_meter.calls
    assert cheap["status"] == 429 and cheap["cost_usd"] == 0 and cheap["cost_known"] is True
    assert cheap["reserved_usd"] == pytest.approx(cheap_reserve)
    assert strong["status"] == 200 and strong["cost_known"] is True
    assert strong["reserved_usd"] == pytest.approx(strong_reserve)
    assert all(charge_is_accounted(item) for item in refused_meter.calls)
    assert refused_meter.budget.charged == pytest.approx(strong["cost_usd"])
    assert len(refused_meter.budget.settled) == 2

    billed, billed_meter = run_gateway(
        {"usage": {"prompt_tokens": 15, "completion_tokens": 0}}, "tight-usage"
    )
    assert billed.status_code == 200
    assert billed.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    priced_cheap, priced_strong = billed_meter.calls
    assert priced_cheap["cost_usd"] == pytest.approx(15 * 0.075 / 1e6)
    assert priced_cheap["cost_basis"] == "uncached_input_upper_bound"
    assert priced_strong["cost_known"] is True
    assert all(charge_is_accounted(item) for item in billed_meter.calls)


def _tool_call(name: str = "shell") -> dict[str, object]:
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": name, "arguments": '{"a":1}'},
    }


def test_tool_call_payloads_do_not_commit_on_the_cheap_tier(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    message = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "tool_calls": [_tool_call()],
                }
            }
        ]
    }
    message_chunk = b"data: " + json.dumps(message).encode() + b"\n\n"
    nonstream = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [_tool_call()],
                },
            }
        ]
    }
    later = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "shell", "arguments": '{"a":1}'},
                        }
                    ]
                }
            }
        ]
    }
    later_chunk = b"data: " + json.dumps(later).encode() + b"\n\n"
    hello = b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
    def check(name: str, stream: bool, cheap_body: list[bytes] | dict[str, object]) -> None:
        calls: list[str] = []

        def upstream(request: httpx.Request) -> httpx.Response:
            sent = json.loads(request.content)
            calls.append(sent["model"])
            if sent["model"] == "strong-v1":
                if stream:
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        stream=_Bytes([STRONG_SSE]),
                    )
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {"message": {"role": "assistant", "content": "from strong-v1"}}
                        ]
                    },
                )
            if stream:
                assert isinstance(cheap_body, list)
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_Bytes(cheap_body),
                )
            assert isinstance(cheap_body, dict)
            return httpx.Response(200, json=cheap_body)

        with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream},
                headers={**AUTH, "x-certiroute-mode": "cheap"},
            )
        assert response.status_code == 200, name
        assert response.headers["x-certiroute-tier"] == "strong", name
        assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure", name
        assert calls == ["cheap-v1", "strong-v1"], name
        assert b"tool_calls" not in response.content, name
        assert b"shell" not in response.content, name
        if stream:
            assert response.content == STRONG_SSE
        else:
            assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"

    check("message", True, [message_chunk])
    check("nonstream", False, nonstream)
    check("later-delta", True, [hello, later_chunk])


def test_restart_settles_open_reservations_and_quarantines_torn_tail(tmp_path):
    path = tmp_path / "journal.jsonl"
    budget = Budget(path, 0.10)
    ident = budget.reserve(
        0.02,
        {
            "tier": "cheap",
            "model": "openai/gpt-oss-20b",
            "calibration_id": "cal_" + "ab" * 32,
        },
    )
    reloaded = Budget(path, 0.10)
    assert ident in reloaded.settled
    assert reloaded.charged == pytest.approx(0.02)
    assert not path.with_name(path.name + ".quarantine").exists()
    reserve, settle = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert reserve["event"] == "reserve" and settle["event"] == "settle"
    assert settle["id"] == ident
    assert settle["usd"] == pytest.approx(0.02)
    assert settle["reservation_exceeded"] is False
    assert settle["recovered"] == "unsettled_reservation"
    assert settle["calibration_id"] == reserve["calibration_id"]
    assert settle["tier"] == "cheap"
    assert settle["model"] == "openai/gpt-oss-20b"

    torn = b'{"event": "reserve", "id": "abc", "usd": '
    with path.open("ab") as handle:
        handle.write(torn)
    reopened = Budget(path, 0.10)
    assert reopened.charged == pytest.approx(0.02)
    assert ident in reopened.settled
    quarantine = path.with_name(path.name + ".quarantine")
    record = json.loads(quarantine.read_text(encoding="utf-8"))
    assert record["text"] == torn.decode()
    assert record["sha256"]
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line)
    fresh = reopened.reserve(0.01, {"tier": "strong"})
    reopened.settle(fresh, 0.005, {})
    assert Budget(path, 0.10).charged == pytest.approx(0.025)

    only_torn = tmp_path / "only-torn.jsonl"
    only_torn.write_bytes(torn)
    opened = Budget(only_torn, 0.10)
    assert opened.charged == 0
    assert opened.settled == set()
    only_record = json.loads(
        only_torn.with_name(only_torn.name + ".quarantine").read_text(encoding="utf-8")
    )
    assert only_record["text"] == torn.decode()
    assert only_torn.read_bytes() == b""

    corrupt = tmp_path / "corrupt.jsonl"
    kept = json.dumps({"event": "reserve", "id": "kept", "usd": 0.01})
    later = json.dumps(
        {"event": "settle", "id": "kept", "usd": 0.01, "reservation_exceeded": True}
    )
    corrupt.write_text(kept + "\n" + '{"event": "settle", "usd": ' + "\n" + later + "\n")
    with pytest.raises((json.JSONDecodeError, ValueError)):
        Budget(corrupt, 0.10)
    assert not corrupt.with_name(corrupt.name + ".quarantine").exists()
    assert corrupt.read_text(encoding="utf-8").splitlines()[0] == kept

    meter_path = tmp_path / "meter.jsonl"
    meter_budget = Budget(meter_path, 1)
    meter = MeteredTransport(
        httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                },
            )
        ),
        meter_budget,
        {"cheap.test": {"tier": "cheap", "model": "cheap-v1", "input": 1.0, "output": 2.0}},
    )
    meter.calibration_id = "cal_" + "cd" * 32

    async def once() -> None:
        async with httpx.AsyncClient(transport=meter) as client:
            await client.post(
                "https://cheap.test/v1/chat/completions",
                json={
                    "model": "cheap-v1",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )

    asyncio.run(once())
    recorded = [json.loads(line) for line in meter_path.read_text(encoding="utf-8").splitlines()]
    assert recorded[0]["calibration_id"] == meter.calibration_id
    assert recorded[1]["calibration_id"] == meter.calibration_id
    assert meter.calls[0]["calibration_id"] == meter.calibration_id
