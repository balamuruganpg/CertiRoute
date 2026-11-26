"""Regressions for the round-3 review."""

import asyncio
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute.calibration.artifact import (
    CalibrationArtifact,
    CalibrationRow,
    DataProvenance,
    build_artifact,
    save_artifact,
)
from certiroute.calibration.crc import certified_lambda, crc_lambda
from certiroute.config import INSECURE_LOCAL_API_KEY, GatewayConfig, Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.provenance import content_hash
from certiroute.router.features import extract_features
from certiroute.router.policy import route
from certiroute.router.predictor import LearnedPredictor, save_weights
from certiroute.router.scope import with_generation_defaults
from eval.fit_router import fit_router
from eval.live import Budget, MeteredTransport, charge_is_accounted, summarize_calls
from eval.publish_live import export_snapshot, verify_snapshot

AUTH = {"Authorization": "Bearer gateway-test-key"}
STRONG_SSE = b'data: {"choices":[{"delta":{"content":"from strong"}}]}\n\ndata: [DONE]\n\n'


def _messages(text: str) -> dict[str, object]:
    return {"messages": [{"role": "user", "content": text}]}


def _completion(model: str, content: str | None = None) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content or f"from {model}"},
            }
        ],
    }


def _row(text: str, cheap: float, strong: float = 1.0) -> CalibrationRow:
    return CalibrationRow(request=_messages(text), q_cheap=cheap, q_strong=strong)


def _logistic(tmp_path: Path, epsilons: list[float]) -> GatewayConfig:
    fields = load_config(Path("configs/offline.yaml")).model_dump(mode="json")
    fields["router"]["artifact"] = str(tmp_path / "router.json")
    fields["calibration"]["artifact"] = str(tmp_path / "calibration.json")
    fields["calibration"]["allowed_epsilons"] = epsilons
    fields["calibration"]["default_epsilon"] = epsilons[0]
    return GatewayConfig.model_validate(fields)


def _fit(
    tmp_path: Path,
    train: list[CalibrationRow],
    calibration: list[CalibrationRow],
    epsilons: list[float],
) -> tuple[GatewayConfig, CalibrationArtifact, LearnedPredictor]:
    config = _logistic(tmp_path, epsilons)
    weights = fit_router(train, config, "a" * 64)
    save_weights(weights, config.router.artifact)
    artifact = build_artifact(
        calibration,
        config,
        DataProvenance(sources=["review3"], sha256="b" * 64, collected_at=datetime.now(UTC)),
    )
    return config, artifact, LearnedPredictor(weights)


def _ask(config: GatewayConfig, text: str) -> dict[str, object]:
    return with_generation_defaults(_messages(text), config.scope)


def _length_gateway(tmp_path: Path) -> Settings:
    import yaml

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
    rows = [_row(f"row-{i}", cheap=1) for i in range(6)]
    save_artifact(
        build_artifact(
            rows,
            config,
            DataProvenance(
                sources=["synthetic-review"], sha256="a" * 64, collected_at=datetime.now(UTC)
            ),
        ),
        artifact,
    )
    return Settings(_env_file=None, config_file=config_path, api_key=SecretStr("gateway-test-key"))


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def test_all_success_calibration_does_not_certify_every_positive_score():
    assert crc_lambda([0.9] * 9, [0] * 9, 0.10) == 0
    assert certified_lambda([0.9] * 9, [0] * 9, 0.10) == 1
    assert crc_lambda([0.2] * 49, [0] * 49, 0.02) == 0
    assert certified_lambda([0.2] * 49, [0] * 49, 0.02) == 1
    assert crc_lambda([0.9] * 8, [0] * 8, 0.10) == 1
    assert certified_lambda([0.9] * 8, [0] * 8, 0.10) == 1
    # Zero-scored failures leave the raw CRC minimum at zero and cannot certify it.
    assert crc_lambda([0, 0], [1, 1], 1 / 3) == 0
    assert certified_lambda([0, 0], [1, 1], 1 / 3) == 1


def test_all_success_artifact_routes_low_and_high_scores_strong(tmp_path):
    train = [_row("Add 2 + 2", cheap=1), _row("Obsolete harmonica factory essay " * 30, cheap=0)]
    calibration = [
        _row(f"Success sample {i} discusses quartz xylophone nebula {i} only.", cheap=1)
        for i in range(9)
    ]
    config, artifact, predictor = _fit(tmp_path, train, calibration, [0.10])
    scored = [
        predictor.score(extract_features(with_generation_defaults(row.request, config.scope)))
        for row in calibration
    ]
    assert crc_lambda(scored, [0.0] * 9, 0.10) == 0
    assert artifact.threshold(0.10) == 1
    low = route(
        _ask(config, "This long failing prompt " * 15),
        epsilon=0.10,
        config=config,
        artifact=artifact,
    )
    high = route(_ask(config, "Add 3 + 3"), epsilon=0.10, config=config, artifact=artifact)
    assert low.score is not None and high.score is not None
    assert 0 < low.score < 0.2
    assert high.score > 0.8
    assert (low.tier, low.reason) == ("strong", "calibrated")
    assert (high.tier, high.reason) == ("strong", "calibrated")


def test_feature_twins_of_a_zero_regret_row_stay_strong(tmp_path):
    twins = ("abc 123", "xyz 123", "qqq 123")
    assert extract_features(_messages(twins[0])) == extract_features(_messages(twins[1]))
    assert extract_features(_messages(twins[0])) == extract_features(_messages(twins[2]))
    lexicon = [
        "amber",
        "brisk",
        "cobalt",
        "drift",
        "ember",
        "flint",
        "grove",
        "harbor",
        "ivory",
        "jasper",
        "kelp",
        "lattice",
    ]
    failures = [_row(f"{word}-{index} " * 80, cheap=0) for index, word in enumerate(lexicon)]
    train = [_row("Add 2 + 2", cheap=1), _row("Obsolete harmonica factory essay " * 30, cheap=0)]
    config, artifact, predictor = _fit(
        tmp_path, train, [_row("abc 123", cheap=1), *failures], [0.05, 0.10]
    )
    features = extract_features(_messages("abc 123"))
    feature_key = content_hash(features)
    assert artifact.zero_regret_features[feature_key] == [
        content_hash(_messages("abc 123")["messages"])
    ]
    score = predictor.score(features)
    assert score > artifact.threshold(0.10)
    decisions = {
        text: route(_ask(config, text), epsilon=0.10, config=config, artifact=artifact)
        for text in twins
    }
    assert (decisions["abc 123"].tier, decisions["abc 123"].reason) == ("cheap", "calibrated")
    assert (decisions["xyz 123"].tier, decisions["xyz 123"].reason) == (
        "strong",
        "feature_collision",
    )
    assert (decisions["qqq 123"].tier, decisions["qqq 123"].reason) == (
        "strong",
        "feature_collision",
    )
    long = route(
        _ask(config, "unrelated hard prompt " * 25),
        epsilon=0.10,
        config=config,
        artifact=artifact,
    )
    assert (long.tier, long.reason) == ("strong", "calibrated")
    blocked = route(_ask(config, "xyz 123"), epsilon=0.05, config=config, artifact=artifact)
    assert (blocked.tier, blocked.reason) == ("strong", "calibrated")


def test_a_regret_inside_the_calibration_set_pins_the_tied_score(tmp_path):
    train = [_row("Add 2 + 2", cheap=1), _row("Obsolete harmonica factory essay " * 30, cheap=0)]
    config, artifact, predictor = _fit(
        tmp_path,
        train,
        [_row("abc 123", cheap=1), _row("xyz 123", cheap=0)],
        [0.5],
    )
    features = extract_features(_messages("abc 123"))
    assert content_hash(features) not in artifact.zero_regret_features
    assert artifact.threshold(0.5) == pytest.approx(predictor.score(features))
    for text in ("abc 123", "xyz 123", "qqq 123"):
        decision = route(_ask(config, text), epsilon=0.5, config=config, artifact=artifact)
        assert (decision.tier, decision.reason) == ("strong", "calibrated")
    assert artifact.model_dump()["zero_regret_features"] == {}


def test_positive_regret_only_artifact_records_the_empty_collision_map(tmp_path):
    train = [_row("Add 2 + 2", cheap=1), _row("Obsolete harmonica factory essay " * 30, cheap=0)]
    calibration = [
        _row(f"Failure only sample {i} about velvet compass {i}.", cheap=0) for i in range(4)
    ]
    _config, artifact, _predictor = _fit(tmp_path, train, calibration, [0.5])
    assert artifact.zero_regret_features == {}
    assert artifact.model_dump()["zero_regret_features"] == {}


def _cheap_mode(tmp_path, monkeypatch, upstream):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[str] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        return upstream(sent["model"])

    with TestClient(create_app(settings, transport=httpx.MockTransport(wrapped))) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    return response, calls


@pytest.mark.parametrize(
    "body",
    [
        {"choices": [{"message": {"role": "assistant", "content": ["not", "a", "string"]}}]},
        {"choices": [{"message": {"role": "assistant", "content": None}}]},
        {"choices": [{"message": {"role": "assistant", "content": 5}}]},
        {"choices": [{"message": {"role": "assistant", "content": True}}]},
        {"choices": [{"message": {"role": "assistant"}}]},
        pytest.param(
            {"choices": [{"message": {"content": "partial"}, "error": {"message": "overloaded"}}]},
            id="choice-error",
        ),
        {"error": {"message": "overloaded"}, "choices": [{"message": {"content": "partial"}}]},
    ],
)
def test_non_text_or_error_completions_fall_back_to_strong(tmp_path, monkeypatch, body):
    def upstream(model: str) -> httpx.Response:
        if model == "cheap-v1":
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=_completion(model))

    response, calls = _cheap_mode(tmp_path, monkeypatch, upstream)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"
    assert "overloaded" not in response.text
    assert "partial" not in response.text


def test_html_content_type_is_not_a_completion_even_when_the_body_is_json(tmp_path, monkeypatch):
    raw = json.dumps(_completion("cheap-v1", "from-html")).encode()

    def upstream(model: str) -> httpx.Response:
        if model == "cheap-v1":
            return httpx.Response(
                200, content=raw, headers={"content-type": "Text/HTML; charset=utf-8"}
            )
        return httpx.Response(200, json=_completion(model))

    response, calls = _cheap_mode(tmp_path, monkeypatch, upstream)
    assert response.status_code == 200
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"
    assert "from-html" not in response.text


@pytest.mark.parametrize(
    ("content_type", "body", "content"),
    [
        ("text/plain", _completion("cheap-v1", "plain-text"), "plain-text"),
        ("application/json", {"choices": [{"message": {"role": "assistant", "content": ""}}]}, ""),
        (
            "application/json",
            {"error": None, "choices": [{"message": {"role": "assistant", "content": "kept"}}]},
            "kept",
        ),
    ],
)
def test_text_completions_still_count_including_empty_string(
    tmp_path, monkeypatch, content_type, body, content
):
    raw = json.dumps(body).encode()

    def upstream(model: str) -> httpx.Response:
        if model == "cheap-v1":
            return httpx.Response(200, content=raw, headers={"content-type": content_type})
        return httpx.Response(200, json=_completion(model))

    response, calls = _cheap_mode(tmp_path, monkeypatch, upstream)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert calls == ["cheap-v1"]
    assert response.json()["choices"][0]["message"]["content"] == content


def _stream_cheap(tmp_path, monkeypatch, chunks_for):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_Bytes(chunks_for(sent["model"])),
        )

    with TestClient(create_app(settings, transport=httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/chat/completions",
            json={**_messages("Hi"), "stream": True},
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    return response, calls


@pytest.mark.parametrize(
    "first",
    [
        b"\n\n",
        b': keep-alive\n\nevent: error\ndata: {"message":"overloaded"}\n\n',
        b"{",
        b'[{"error":{"message":"overloaded"}}]',
        b'data: [{"error":{"message":"overloaded"}}]\n\n',
        pytest.param(
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n\n',
            id="tool-call-delta",
        ),
        pytest.param(b'data: {"choices":[{"delta":{"content":[1]}}]}\n\n', id="nontext-delta"),
        pytest.param(
            b'data: {"choices":[{"delta":{"content":"partial"},"error":{}}]}\n\n',
            id="stream-choice-error",
        ),
        pytest.param(
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            id="terminal-only-delta",
        ),
        b"data: null\n\n",
        b"data: [DONE]\n\n",
        b"data: \n\n",
        b"<html>nope</html>",
        b"\xff\xfe not text",
        b'{"error":{"message":"overloaded"}}',
        b'event: error\ndata: {"message":"overloaded"}\n\n',
    ],
)
def test_non_completion_sse_first_chunk_falls_back(tmp_path, monkeypatch, first):
    def chunks_for(model: str) -> list[bytes]:
        return [first if model == "cheap-v1" else STRONG_SSE]

    response, calls = _stream_cheap(tmp_path, monkeypatch, chunks_for)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.content == STRONG_SSE
    assert b"overloaded" not in response.content


def test_split_json_before_a_valid_frame_is_not_committed(tmp_path, monkeypatch):
    def chunks_for(model: str) -> list[bytes]:
        if model == "cheap-v1":
            return [b"{", b'"choices":[{"delta":{"content":"Hi"}}]}']
        return [STRONG_SSE]

    response, calls = _stream_cheap(tmp_path, monkeypatch, chunks_for)
    assert response.status_code == 200
    assert calls == ["cheap-v1", "strong-v1"]
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.content == STRONG_SSE


@pytest.mark.parametrize(
    "first",
    [
        b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',
        b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
        b': keep-alive\n\ndata: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',
    ],
)
def test_valid_sse_start_stays_on_the_cheap_model(tmp_path, monkeypatch, first):
    def chunks_for(model: str) -> list[bytes]:
        return [first if model == "cheap-v1" else STRONG_SSE]

    response, calls = _stream_cheap(tmp_path, monkeypatch, chunks_for)
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "cheap"
    assert calls == ["cheap-v1"]
    assert response.content == first


def _direct_meter(tmp_path: Path, response: httpx.Response, **spec: object) -> MeteredTransport:
    host = str(spec.pop("host", "cheap.test"))
    model = str(spec.pop("model", "cheap"))
    provider = {"tier": "cheap", "model": model, "input": 1.0, "output": 2.0, **spec}
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: response),
        Budget(tmp_path / "journal.jsonl", 1),
        {host: provider},
    )

    async def run() -> None:
        async with httpx.AsyncClient(transport=meter) as client:
            await client.post(
                f"https://{host}/chat/completions",
                json={
                    "model": model,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )

    asyncio.run(run())
    return meter


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json=[{"error": {"message": "overloaded"}}]),
        httpx.Response(200, content=b"null", headers={"content-type": "application/json"}),
        httpx.Response(200, json={"error": {"message": "overloaded"}}),
        httpx.Response(
            200,
            content=json.dumps(_completion("cheap", "from-html")).encode(),
            headers={"content-type": "text/html"},
        ),
        httpx.Response(200, content=b""),
        httpx.Response(200, content=b"<html>nope</html>"),
    ],
)
def test_rejected_bodies_are_failed_metered_attempts(tmp_path, response):
    meter = _direct_meter(tmp_path, response)
    attempt = meter.calls[0]
    assert attempt["ok"] is False
    assert attempt["cost_known"] is False
    assert attempt["cost_usd"] == attempt["reserved_usd"]
    assert summarize_calls(meter.calls)["error_rate"] == 1


def test_rejected_completion_with_usage_is_failed_but_priced(tmp_path):
    meter = _direct_meter(
        tmp_path,
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ["not", "a", "string"]}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        ),
    )
    attempt = meter.calls[0]
    assert attempt["ok"] is False
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == pytest.approx(14e-6)
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert summarize_calls(meter.calls)["error_rate"] == 1


@pytest.mark.parametrize(
    ("cheap_body", "known", "cheap_cost"),
    [
        ([{"error": {"message": "overloaded"}}], False, None),
        (None, False, None),
        ({"error": {"message": "overloaded"}}, False, None),
        (
            {
                "error": {"message": "overloaded"},
                "usage": {"prompt_tokens": 50, "completion_tokens": 0},
            },
            True,
            5e-5,
        ),
    ],
)
def test_recovered_gateway_call_counts_the_cheap_failure(
    tmp_path, monkeypatch, cheap_body, known, cheap_cost
):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    prices = {"input": 1.0, "output": 2.0}
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: _gateway_upstream(request, cheap_body)),
        Budget(tmp_path / "journal.jsonl", 1),
        {
            "cheap.test": {"tier": "cheap", "model": "cheap-v1", **prices},
            "strong.test": {"tier": "strong", "model": "strong-v1", **prices},
        },
    )
    with TestClient(create_app(settings, transport=meter)) as client:
        response = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"
    cheap, strong = meter.calls
    assert cheap["ok"] is False
    assert strong["ok"] is True
    assert strong["cost_known"] is True
    assert strong["cost_usd"] == pytest.approx(14e-6)
    if known:
        assert cheap["cost_known"] is True
        assert cheap["cost_usd"] == pytest.approx(cheap_cost)
    else:
        assert cheap["cost_known"] is False
        assert cheap["cost_usd"] == cheap["reserved_usd"]
    assert all(charge_is_accounted(attempt) for attempt in meter.calls)
    assert summarize_calls(meter.calls)["error_rate"] == 0.5
    logical_cost = math.fsum(attempt["cost_usd"] for attempt in meter.calls)
    logical = {
        "ok": True,
        "latency_ms": 1.0,
        "cost_usd": logical_cost,
        "cost_known": all(charge_is_accounted(attempt) for attempt in meter.calls),
        "attempts": meter.calls,
    }
    assert logical["cost_known"] is True
    assert logical["cost_usd"] == pytest.approx(cheap["cost_usd"] + strong["cost_usd"])
    assert summarize_calls([logical])["error_rate"] == 0


def _gateway_upstream(request: httpx.Request, cheap_body: object) -> httpx.Response:
    sent = json.loads(request.content)
    if sent["model"] == "cheap-v1":
        if cheap_body is None:
            return httpx.Response(
                200, content=b"null", headers={"content-type": "application/json"}
            )
        return httpx.Response(200, json=cheap_body)
    return httpx.Response(
        200,
        json={
            "model": sent["model"],
            "choices": [{"message": {"role": "assistant", "content": "from strong-v1"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
    )


@pytest.mark.parametrize(
    ("usage", "known"),
    [
        ({"prompt_tokens": 10, "completion_tokens": 2}, True),
        (
            {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": None},
            },
            True,
        ),
        ({"prompt_tokens": 10.0, "completion_tokens": 2.0}, True),
        ({"prompt_tokens": True, "completion_tokens": 2}, False),
        ({"prompt_tokens": 10.5, "completion_tokens": 2}, False),
        ({"prompt_tokens": "10", "completion_tokens": 2}, False),
    ],
)
def test_whole_token_counts_and_null_cache_settle_the_reservation(tmp_path, usage, known):
    meter = _direct_meter(
        tmp_path,
        httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": usage},
        ),
    )
    attempt = meter.calls[0]
    assert attempt["ok"] is True
    if known:
        assert attempt["cost_known"] is True
        assert attempt["cost_usd"] == pytest.approx(14e-6)
        assert attempt["cost_basis"] == "uncached_input_upper_bound"
        assert meter.budget.charged == pytest.approx(14e-6)
        stored = attempt["usage"]
        assert type(stored["prompt_tokens"]) is int
        assert type(stored["completion_tokens"]) is int
        assert stored["prompt_tokens"] == 10
        assert stored["completion_tokens"] == 2
        details = stored.get("prompt_tokens_details") or {}
        assert "cached_tokens" not in details
    else:
        assert attempt["cost_known"] is False
        assert attempt["cost_usd"] == attempt["reserved_usd"]
        assert attempt["cost_usd"] > 0.001
        assert meter.budget.charged == pytest.approx(attempt["reserved_usd"])


def test_explicit_zero_cache_keeps_the_cache_basis(tmp_path):
    meter = _direct_meter(
        tmp_path,
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ),
        cached_input=0.5,
    )
    attempt = meter.calls[0]
    assert attempt["ok"] is True
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == pytest.approx(14e-6)
    assert attempt["cost_basis"] == "actual_usage_times_recorded_cache_prices"
    assert attempt["usage"]["prompt_tokens_details"]["cached_tokens"] == 0


def test_openrouter_zero_cost_is_a_verifiable_provider_charge(tmp_path):
    body = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0},
    }
    reported = _direct_meter(
        tmp_path / "openrouter",
        httpx.Response(200, json=body),
        host="openrouter.ai",
        model="openrouter/auto",
    ).calls[0]
    assert reported["ok"] is True
    assert reported["cost_known"] is True
    assert reported["cost_usd"] == 0.0
    assert reported["cost_basis"] == "provider_reported"
    assert reported["usage"]["cost"] == 0
    priced = _direct_meter(tmp_path / "tokens", httpx.Response(200, json=body)).calls[0]
    assert priced["cost_basis"] == "uncached_input_upper_bound"
    assert priced["cost_usd"] == pytest.approx(0.00014)

    _publish_and_verify(tmp_path / "zero", reported, 0.0)
    billed = _direct_meter(
        tmp_path / "positive",
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0002},
            },
        ),
        host="openrouter.ai",
        model="openrouter/auto",
    ).calls[0]
    assert billed["cost_basis"] == "provider_reported"
    assert billed["cost_usd"] == pytest.approx(0.0002)
    _publish_and_verify(tmp_path / "positive-snapshot", billed, 0.0002)


def _publish_and_verify(tmp_path: Path, attempt: dict[str, object], cost: float) -> None:
    source = tmp_path / "private"
    source.mkdir(parents=True)
    observation = {
        "id": "or-cost",
        "policy": "cheap-only",
        "phase": "acquisition",
        "status": 200,
        "ok": True,
        "output": "ok",
        "latency_ms": attempt["latency_ms"],
        "cost_usd": cost,
        "cost_known": True,
        "attempts": [attempt],
    }
    report = {
        "status": "complete",
        "created_at": "2026-11-25T00:00:00Z",
        "summaries": {},
        "spec": {
            "cheap": {
                "base_url": "https://openrouter.ai/api/v1",
                "model": "openrouter/auto",
                "input": 1,
                "output": 2,
            }
        },
        "execution": {},
        "observations": [observation],
    }
    (source / "results.json").write_text(json.dumps(report), encoding="utf-8")
    (source / "splits.json").write_text(
        json.dumps(
            {
                "mode": "frozen",
                "train": [],
                "calibration": [],
                "test": [],
                "source_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "public"
    digest = export_snapshot(source, out)
    saved = json.loads((out / "observations.jsonl").read_text(encoding="utf-8"))
    assert saved["attempts"][0]["usage"]["cost"] == attempt["usage"]["cost"]
    verify_snapshot(out, digest)


def test_chat_completions_stay_fail_closed_without_a_configured_key(monkeypatch):
    monkeypatch.delenv("CERTIROUTE_API_KEY", raising=False)
    monkeypatch.delenv("CERTIROUTE_ALLOW_INSECURE_LOCAL_KEY", raising=False)
    called: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        called.append(str(request.url))
        return httpx.Response(200, json=_completion("strong-v1"))

    unset = Settings(_env_file=None, config_file=Path("configs/gateway.yaml"))
    with TestClient(create_app(unset, transport=httpx.MockTransport(upstream))) as client:
        missing = client.post("/v1/chat/completions", json=_messages("Hi"))
        published = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"},
        )
    assert missing.status_code == 401
    assert published.status_code == 401
    assert missing.json()["error"]["code"] == "api_key_not_configured"
    assert published.json()["error"]["code"] == "api_key_not_configured"
    assert called == []

    monkeypatch.setenv("CERTIROUTE_API_KEY", "configured-key")
    configured = Settings(_env_file=None, config_file=Path("configs/gateway.yaml"))
    with TestClient(create_app(configured, transport=httpx.MockTransport(upstream))) as client:
        denied = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={"Authorization": f"Bearer {INSECURE_LOCAL_API_KEY}"},
        )
        allowed = client.post(
            "/v1/chat/completions",
            json=_messages("Hi"),
            headers={"Authorization": "Bearer configured-key"},
        )
    assert denied.status_code == 401
    assert denied.json()["error"]["code"] == "invalid_api_key"
    assert allowed.status_code == 200
    assert called
