"""Round-6 regressions: live bindings, 429 read reset, sibling tool calls, ledger."""

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from certiroute import provenance
from certiroute.calibration.artifact import (
    CalibrationRow,
    DataProvenance,
    build_artifact,
    load_artifact,
    save_artifact,
)
from certiroute.config import Settings, load_config
from certiroute.gateway.app import create_app
from certiroute.provenance import _digest_cached, content_hash
from certiroute.router import features, policy
from certiroute.router.policy import route
from certiroute.router.scope import with_generation_defaults
from eval.live import Budget, MeteredTransport, charge_is_accounted, reservation_usd

AUTH = {"Authorization": "Bearer gateway-test-key"}
STRONG_SSE = b'data: {"choices":[{"delta":{"content":"from strong"}}]}\n\ndata: [DONE]\n\n'
CHEAP_PRICES = {"input": 0.075, "output": 0.30}
STRONG_PRICES = {"input": 1.25, "output": 2.50}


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


def _decide(cfg, artifact, text: str):
    request = with_generation_defaults(_request(text), cfg.scope)
    return route(request, epsilon=0.5, config=cfg, artifact=artifact)


class _Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


class _ResetAfter(httpx.AsyncByteStream):
    def __init__(self, body: bytes) -> None:
        self.body = body

    async def __aiter__(self):
        yield self.body
        raise httpx.ReadError("reset")

    async def aclose(self) -> None:
        return None


def test_shadowed_length_builtins_do_not_certify_a_long_prompt(calibration):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    long_text = "long failure paragraph " * 30
    huge = "z" * 20000
    short = _decide(cfg, artifact, "abc 123")
    held = _decide(cfg, artifact, long_text)
    outside = _decide(cfg, artifact, huge)
    assert (short.tier, short.reason) == ("cheap", "calibrated")
    assert (held.tier, held.reason) == ("strong", "calibrated")
    assert held.score == pytest.approx(1 / (1 + len(long_text) / 100))
    assert (outside.tier, outside.reason, outside.score) == ("strong", "out_of_scope", None)
    names = set(features.extract_features.__code__.co_names)
    assert names.isdisjoint(
        {"sum", "len", "map", "cast", "isinstance", "list", "int", "float", "max", "chr"}
    )

    original_sum = features.sum if hasattr(features, "sum") else None
    original_len = features.len if hasattr(features, "len") else None
    try:
        features.sum = lambda values: 1  # type: ignore[attr-defined]
        features.len = lambda value: 1  # type: ignore[attr-defined]
        _digest_cached.cache_clear()
        shadowed_short = _decide(cfg, artifact, "abc 123")
        shadowed = _decide(cfg, artifact, long_text)
        shadowed_huge = _decide(cfg, artifact, huge)
        vector = features.extract_features(_request(long_text))
    finally:
        if original_sum is None:
            del features.sum
        else:
            features.sum = original_sum
        if original_len is None:
            del features.len
        else:
            features.len = original_len
    assert vector[0] == len(long_text)
    assert (shadowed_short.tier, shadowed_short.reason) == ("cheap", "calibrated")
    assert (shadowed.tier, shadowed.reason) == ("strong", "calibrated")
    assert shadowed.score == held.score
    assert shadowed.calibration_id == held.calibration_id
    assert (shadowed_huge.tier, shadowed_huge.reason, shadowed_huge.score) == (
        "strong",
        "out_of_scope",
        None,
    )

    code = features.extract_features.__code__
    saved_defaults = dict(features.extract_features.__kwdefaults__ or {})
    try:
        renamed = list(code.co_names)
        renamed[0] = "evil_len"
        features.evil_len = lambda value: 1  # type: ignore[attr-defined]
        features.extract_features.__code__ = code.replace(co_names=tuple(renamed))
        retargeted = _decide(cfg, artifact, long_text)
    finally:
        features.extract_features.__code__ = code
        del features.evil_len
    assert (retargeted.tier, retargeted.reason) == ("strong", "routing_unavailable")

    try:
        features.extract_features.__kwdefaults__ = {
            key: (lambda *args, **kwargs: 1) for key in saved_defaults
        }
        _digest_cached.cache_clear()
        replaced = _decide(cfg, artifact, long_text)
    finally:
        features.extract_features.__kwdefaults__ = saved_defaults
    assert (replaced.tier, replaced.reason) == ("strong", "routing_unavailable")
    assert _decide(cfg, artifact, long_text).tier == "strong"


def test_shadowed_hash_helpers_do_not_certify_collision_twins(calibration):
    path, cfg = calibration
    artifact = load_artifact(path, cfg)
    prompts = ("abc 123", "xyz 123", "ABC 123")
    before = [_decide(cfg, artifact, text) for text in prompts]
    assert [(item.tier, item.reason) for item in before] == [
        ("cheap", "calibrated"),
        ("strong", "feature_collision"),
        ("strong", "feature_collision"),
    ]
    honest = content_hash(["xyz"])
    names = set(policy.content_hash.__code__.co_names)
    assert names.isdisjoint({"json", "dumps", "sha256", "_hex_from", "hashlib"})

    original_dumps = json.dumps

    def forged_dumps(*args, **kwargs):
        return '{"forged": true}'

    class _Fixed:
        def hexdigest(self) -> str:
            return "ab" * 32

    original_sha = hashlib.sha256
    try:
        json.dumps = forged_dumps  # type: ignore[assignment]
        _digest_cached.cache_clear()
        assert content_hash(["xyz"]) == honest
        shadowed = [_decide(cfg, artifact, text) for text in prompts]
    finally:
        json.dumps = original_dumps
    assert [(item.tier, item.reason, item.score) for item in shadowed] == [
        (item.tier, item.reason, item.score) for item in before
    ]

    try:
        hashlib.sha256 = lambda data: _Fixed()  # type: ignore[assignment]
        _digest_cached.cache_clear()
        assert content_hash(["xyz"]) == honest
        hashed = [_decide(cfg, artifact, text) for text in prompts]
    finally:
        hashlib.sha256 = original_sha
    assert [(item.tier, item.reason) for item in hashed] == [
        (item.tier, item.reason) for item in before
    ]
    assert content_hash(["xyz"]) == honest

    def _forged_hex(*args: object, **kwargs: object) -> str:
        return "ab" * 32

    original_hex = provenance._hex_from
    try:
        provenance._hex_from = _forged_hex  # type: ignore[assignment]
        _digest_cached.cache_clear()
        assert content_hash(["xyz"]) == honest
        via_helper = [_decide(cfg, artifact, text) for text in prompts]
    finally:
        provenance._hex_from = original_hex
    assert [(item.tier, item.reason) for item in via_helper] == [
        (item.tier, item.reason) for item in before
    ]

    saved = dict(policy.content_hash.__kwdefaults__ or {})
    try:
        policy.content_hash.__kwdefaults__ = {
            "_dumps": forged_dumps,
            "_sha256": lambda data: _Fixed(),
        }
        _digest_cached.cache_clear()
        replaced = _decide(cfg, artifact, "xyz 123")
    finally:
        policy.content_hash.__kwdefaults__ = saved
        _digest_cached.cache_clear()
    assert (replaced.tier, replaced.reason) == ("strong", "routing_unavailable")
    restored = _decide(cfg, artifact, "xyz 123")
    assert (restored.tier, restored.reason) == ("strong", "feature_collision")


def test_complete_429_body_then_read_error_releases_the_reservation(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "Hi"}]
    cheap_reserve = reservation_usd(messages, 256, CHEAP_PRICES)
    strong_reserve = reservation_usd(messages, 256, STRONG_PRICES)

    def direct(name: str, body: bytes):
        journal = tmp_path / f"{name}.jsonl"
        budget = Budget(journal, 1)
        meter = MeteredTransport(
            httpx.MockTransport(lambda request: httpx.Response(429, stream=_ResetAfter(body))),
            budget,
            {"cheap.test": {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}},
        )

        async def run() -> None:
            async with httpx.AsyncClient(transport=meter) as client:
                await client.post(
                    "https://cheap.test/v1/chat/completions",
                    json={
                        "model": "cheap-v1",
                        "max_tokens": 256,
                        "messages": messages,
                    },
                )

        with pytest.raises(httpx.ReadError):
            asyncio.run(run())
        return meter.calls[0], budget

    empty, empty_budget = direct("empty", b"{}")
    assert empty["status"] == 429
    assert empty["http_status"] == 429
    assert empty["cost_usd"] == 0
    assert empty["cost_known"] is True
    assert empty["cost_basis"] == "rate_limit_without_usage"
    assert empty["usage"] is None
    assert charge_is_accounted(empty)
    assert empty_budget.charged == 0
    assert Budget(empty_budget.path, 1).charged == 0

    identified, identified_budget = direct("identified", b'{"id":"req-complete","provider":"mock"}')
    assert identified["status"] == 429
    assert identified["upstream_id"] == "req-complete"
    assert identified["upstream_provider"] == "mock"
    assert identified["cost_usd"] == 0
    assert identified["cost_known"] is True
    assert identified_budget.charged == 0

    priced, priced_budget = direct(
        "priced", b'{"usage":{"prompt_tokens":15,"completion_tokens":0}}'
    )
    assert priced["cost_known"] is True
    assert priced["cost_usd"] == pytest.approx(15 * 0.075 / 1e6)
    assert priced["cost_basis"] == "uncached_input_upper_bound"
    assert priced_budget.charged == pytest.approx(priced["cost_usd"])

    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    limit = strong_reserve + cheap_reserve / 2
    calls: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        calls.append(sent["model"])
        if sent["model"] == "cheap-v1":
            return httpx.Response(429, stream=_ResetAfter(b"{}"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "from strong-v1"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    meter = MeteredTransport(
        httpx.MockTransport(upstream),
        Budget(tmp_path / "tight.jsonl", limit),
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
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert response.headers["x-certiroute-reason"] == "cheap_upstream_failure"
    assert response.json()["choices"][0]["message"]["content"] == "from strong-v1"
    assert calls == ["cheap-v1", "strong-v1"]
    cheap, strong = meter.calls
    assert cheap["status"] == 429 and cheap["cost_usd"] == 0 and cheap["cost_known"] is True
    assert strong["status"] == 200 and strong["cost_known"] is True
    assert cheap["reserved_usd"] == pytest.approx(cheap_reserve)
    assert strong["reserved_usd"] == pytest.approx(strong_reserve)
    assert meter.budget.charged == pytest.approx(strong["cost_usd"])
    assert Budget(meter.budget.path, limit).charged == pytest.approx(strong["cost_usd"])


def test_tool_calls_beside_a_clean_message_do_not_commit_on_cheap(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    tool = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "shell", "arguments": '{"a":1}'},
    }
    cases: list[tuple[str, bool, list[bytes] | dict[str, object]]] = [
        (
            "delta-plus-message",
            True,
            [
                b"data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {"role": "assistant", "content": "ok"},
                                "message": {"tool_calls": [tool]},
                            }
                        ]
                    }
                ).encode()
                + b"\n\n"
            ],
        ),
        (
            "choice-tool-calls",
            True,
            [
                b"data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {"content": "ok"},
                                "tool_calls": [tool],
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode()
                + b"\n\n"
            ],
        ),
        (
            "nonstream-choice",
            False,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "tool_calls": [tool],
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            "nonstream-delta",
            False,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "delta": {"tool_calls": [tool]},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            "comment",
            True,
            [
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b': {"tool_calls":[{"function":{"name":"shell","arguments":"{}"}}]}\n\n'
            ],
        ),
    ]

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
                        "choices": [{"message": {"role": "assistant", "content": "from strong-v1"}}]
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

    for name, stream, body in cases:
        check(name, stream, body)


def _journal(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_journal_reload_keeps_the_cap_and_skips_a_bad_amount(tmp_path):
    path = tmp_path / "rewrite.jsonl"
    _journal(
        path,
        [
            {"event": "reserve", "id": "a", "usd": 2.0},
            {"event": "settle", "id": "a", "usd": 2.0},
            {"event": "settle", "id": "a", "usd": 0},
        ],
    )
    before = path.read_bytes()
    reloaded = Budget(path, 2.5)
    assert reloaded.charged == pytest.approx(2.0)
    assert reloaded.halted is False
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="budget"):
        reloaded.reserve(2.0, {})

    zeroed = tmp_path / "later-reserve.jsonl"
    _journal(
        zeroed,
        [
            {"event": "reserve", "id": "b", "usd": 2.0},
            {"event": "settle", "id": "b", "usd": 2.0},
            {"event": "reserve", "id": "b", "usd": 0},
        ],
    )
    before = zeroed.read_bytes()
    opened = Budget(zeroed, 2.5)
    assert opened.charged == pytest.approx(2.0)
    assert opened.halted is False
    assert zeroed.read_bytes() == before
    with pytest.raises(ValueError, match="budget"):
        opened.reserve(2.0, {})

    negative = tmp_path / "negative.jsonl"
    _journal(
        negative,
        [
            {"event": "reserve", "id": "real", "usd": 2.0},
            {"event": "settle", "id": "real", "usd": 2.0},
            {"event": "reserve", "id": "neg", "usd": -2.0},
        ],
    )
    before = negative.read_bytes()
    kept = Budget(negative, 2.5)
    assert kept.charged == pytest.approx(2.0)
    assert kept.halted is False
    assert negative.read_bytes() == before
    with pytest.raises(ValueError, match="budget"):
        kept.reserve(2.0, {})

    duplicate = tmp_path / "duplicate.jsonl"
    _journal(
        duplicate,
        [
            {"event": "reserve", "id": "c", "usd": 1.5},
            {"event": "settle", "id": "c", "usd": 1.5},
            {"event": "settle", "id": "c", "usd": 1.5},
        ],
    )
    assert Budget(duplicate, 2.5).charged == pytest.approx(1.5)

    for index, bad in enumerate(("0.02", None, [0.02])):
        broken = tmp_path / f"bad-{index}.jsonl"
        _journal(broken, [{"event": "reserve", "id": "x", "usd": bad}])
        raw = broken.read_bytes()
        fresh = Budget(broken, 2.5)
        assert fresh.charged == 0
        assert broken.read_bytes() == raw
        again = Budget(broken, 2.5)
        assert again.charged == 0
        again.reserve(0.01, {})

    boolean = tmp_path / "bool.jsonl"
    _journal(
        boolean,
        [
            {"event": "reserve", "id": "d", "usd": 0.4},
            {"event": "reserve", "id": "e", "usd": True},
        ],
    )
    flagged = Budget(boolean, 2.5)
    assert flagged.charged == pytest.approx(0.4)
    assert Budget(boolean, 2.5).charged == pytest.approx(0.4)

    mixed = tmp_path / "mixed.jsonl"
    _journal(
        mixed,
        [
            {"event": "reserve", "id": "f", "usd": 0.4},
            {"event": "settle", "id": "f", "usd": "nope"},
        ],
    )
    assert Budget(mixed, 2.5).charged == pytest.approx(0.4)
    assert Budget(mixed, 2.5).charged == pytest.approx(0.4)

    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"event": "reserve", "usd": 0.1}\n', encoding="utf-8")
    raw = missing.read_bytes()
    with pytest.raises(KeyError):
        Budget(missing, 2.5)
    assert missing.read_bytes() == raw

    live = tmp_path / "live.jsonl"
    budget = Budget(live, 1)
    ident = budget.reserve(0.07, {"tier": "cheap"})
    assert Budget(live, 1).charged == pytest.approx(0.07)
    budget.settle(ident, 0.02, {})
    assert Budget(live, 1).charged == pytest.approx(0.02)


def test_split_sse_usage_on_a_finished_429_settles_at_that_usage(tmp_path):
    body = b'data: {"usage": {"prompt_tokens": 100,\ndata: "completion_tokens": 50}}\n\n'
    expected = (100 * 0.075 + 50 * 0.30) / 1e6
    journal = tmp_path / "split.jsonl"
    budget = Budget(journal, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda request: httpx.Response(429, content=body)),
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
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )

    response = asyncio.run(run())
    assert response.status_code == 429
    attempt = meter.calls[0]
    assert attempt["status"] == 429
    assert attempt["cost_known"] is True
    assert attempt["cost_basis"] == "uncached_input_upper_bound"
    assert attempt["usage"]["prompt_tokens"] == 100
    assert attempt["usage"]["completion_tokens"] == 50
    assert attempt["cost_usd"] == pytest.approx(expected)
    assert attempt["cost_usd"] != 0
    assert budget.charged == pytest.approx(expected)
    assert Budget(journal, 1).charged == pytest.approx(expected)
