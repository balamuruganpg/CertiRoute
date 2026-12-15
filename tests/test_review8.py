"""Round-8 regressions for journal recovery and live metering."""

import asyncio
import json
import math
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from test_review6 import AUTH, STRONG_PRICES, _length_gateway

from certiroute.gateway.app import create_app
from eval.live import Budget, MeteredTransport, summarize_calls

MESSAGES = [{"role": "user", "content": "Hi"}]
CHEAP_PRICES = {"input": 0.075, "cached_input": 0.0375, "output": 0.30}
CHEAP_HOLD = 0.0001718475
STRONG_HOLD = 0.002160125
REFUSAL = b'data: {"error":{"message":"rate limited"}}\n\ndata: [DONE]\r\n\r\n'


def _row(kind, ident, usd, **metadata):
    return json.dumps({"event": kind, "id": ident, "usd": usd, **metadata}).encode() + b"\n"


@pytest.mark.parametrize("settled", [False, True])
def test_append_preserves_unterminated_final_row(tmp_path, settled):
    path = tmp_path / "budget.jsonl"
    path.write_bytes(_row("reserve", "a", 0.5) + _row("settle", "a", 0.25).rstrip(b"\n"))
    budget = Budget(path, 1)
    assert budget.charged == 0.25
    ident = budget.reserve(0.75, {})
    if settled:
        budget.settle(ident, 0.75, {})
    recovered = Budget(path, 1)
    assert recovered.charged == budget.charged == 1
    rows = [json.loads(row) for row in path.read_bytes().splitlines()]
    assert [row["event"] for row in rows if row["id"] == ident] == ["reserve", "settle"]
    with pytest.raises(ValueError, match="exhausted"):
        recovered.reserve(0.125, {})


@pytest.mark.parametrize("amount", [str(10**309), "9" * 4301, "1e309"], ids=["int", "long", "exp"])
def test_replay_skips_unrepresentable_amounts_and_keeps_neighbours(tmp_path, amount):
    path = tmp_path / "budget.jsonl"
    raw = (
        _row("reserve", "a", 0.5)
        + _row("settle", "a", 0.25)
        + b'{"event":"reserve","id":"x","usd":'
        + amount.encode()
        + b"}\n"
        + _row("reserve", "b", 0.375)
        + _row("settle", "b", 0.125)
    )
    path.write_bytes(raw)
    budget = Budget(path, 2.5)
    assert budget.charged == 0.375
    assert set(budget.entries) == {"a", "b"}
    assert path.read_bytes() == raw


def test_replay_preserves_over_cap_state_when_holds_overflow_sum(tmp_path):
    path = tmp_path / "budget.jsonl"
    path.write_bytes(_row("reserve", "a", 1e308) + _row("reserve", "b", 1e308))
    budget = Budget(path, 2.5)
    assert budget.charged == math.inf
    assert budget.entries == {"a": 1e308, "b": 1e308}
    assert budget.settled == {"a", "b"}
    recovered = path.read_bytes()
    assert len(recovered.splitlines()) == 4
    reopened = Budget(path, 2.5)
    assert reopened.charged == math.inf
    assert path.read_bytes() == recovered
    with pytest.raises(ValueError, match="exhausted"):
        reopened.reserve(0.125, {})


@pytest.mark.parametrize("kind", ["reserve", "settle"])
def test_writer_rejects_boolean_amounts(tmp_path, kind):
    path = tmp_path / "budget.jsonl"
    budget = Budget(path, 2.5)
    if kind == "reserve":
        with pytest.raises(ValueError, match="Invalid reservation"):
            budget.reserve(True, {})
        assert budget.charged == 0
        assert not path.exists()
    else:
        ident = budget.reserve(1.25, {})
        raw = path.read_bytes()
        with pytest.raises(ValueError, match="Invalid settlement"):
            budget.settle(ident, True, {})
        assert budget.charged == 1.25
        assert ident not in budget.settled
        assert path.read_bytes() == raw
        assert Budget(path, 2.5).charged == 1.25


@pytest.mark.parametrize(
    "hold,cost,flag,halted",
    [
        (0.5, 0.25, {"reservation_exceeded": flag}, False)
        for flag in ("false", 1, {"bad": False}, True)
    ]
    + [
        (0.25, 0.75, {"reservation_exceeded": False}, True),
        (0.25, 0.75, {}, True),
        (0.25, 0.75, {"reservation_exceeded": True}, True),
    ],
)
def test_replay_derives_first_settlement_halt_from_hold(tmp_path, hold, cost, flag, halted):
    path = tmp_path / "budget.jsonl"
    path.write_bytes(_row("reserve", "a", hold) + _row("settle", "a", cost, **flag))
    budget = Budget(path, 1)
    assert budget.charged == cost
    assert budget.halted is halted
    if halted:
        with pytest.raises(ValueError, match="halted"):
            budget.reserve(0.125, {})
    else:
        budget.reserve(0.125, {})
        assert budget.charged == 0.375


@pytest.mark.parametrize("flag,halted", [("false", False), (True, True)])
def test_higher_duplicate_settlement_requires_boolean_halt_flag(tmp_path, flag, halted):
    path = tmp_path / "budget.jsonl"
    path.write_bytes(
        _row("reserve", "a", 0.5)
        + _row("settle", "a", 0.25)
        + _row("settle", "a", 0.375, reservation_exceeded=flag)
    )
    budget = Budget(path, 1)
    assert budget.charged == 0.375
    assert budget.halted is halted


def test_late_owner_settlement_can_carry_recovery_metadata(tmp_path):
    path = tmp_path / "budget.jsonl"
    owner = Budget(path, 1)
    ident = owner.reserve(0.50, {})
    assert Budget(path, 1).charged == 0.50

    owner.settle(ident, 0.25, {"recovered": "unsettled_reservation"})
    reopened = Budget(path, 1)
    assert reopened.charged == owner.charged == 0.25
    assert not reopened.halted
    assert json.loads(path.read_bytes().splitlines()[-1])["recovered"] == "unsettled_reservation"
    reopened.reserve(0.625, {})
    assert Budget(path, 1).charged == reopened.charged == 0.875
    reopened.append({"event": "settle", "id": ident, "usd": 0.125})
    assert Budget(path, 1).charged == 0.875


class _Body(httpx.AsyncByteStream):
    def __init__(self, chunks, reset):
        self.chunks = chunks
        self.read_error = httpx.ReadError("reset") if reset else None

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.read_error is not None:
            raise self.read_error

    async def aclose(self):
        pass


def _sse_429(chunks, reset, *, typed=True):
    headers = {"Content-Length": str(sum(map(len, chunks)))}
    if typed:
        headers["Content-Type"] = "text/event-stream"
    return httpx.Response(
        429,
        headers=headers,
        stream=_Body(chunks, reset),
    )


def _run_meter(path, response, host="cheap.test", reset=False):
    if host == "cheap.test":
        spec = {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}
    else:
        spec = {"tier": "strong", "model": "grok-4.20-0309-non-reasoning", **STRONG_PRICES}
    budget = Budget(path, 1)
    meter = MeteredTransport(httpx.MockTransport(lambda _: response), budget, {host: spec})

    async def run():
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                f"https://{host}/v1/chat/completions",
                json={"model": spec["model"], "messages": MESSAGES, "max_tokens": 256},
            )

    if reset:
        read_error = response.stream.read_error
        with pytest.raises(httpx.ReadError) as raised:
            asyncio.run(run())
        assert raised.value is read_error
    else:
        assert asyncio.run(run()).status_code == response.status_code
    assert len(meter.calls) == 1
    assert Budget(path, 1).charged == budget.charged == meter.calls[0]["cost_usd"]
    return meter.calls[0]


@pytest.mark.parametrize(
    "body",
    [
        REFUSAL,
        b"data: rate limited\n\ndata: [DONE]\n\n",
        b"event: error\ndata:  \n\ndata: [DONE]\n\n",
        b"event: error\ndata:\ndata:\n\ndata: [DONE]\n\n",
        b"event: error\ndata\ndata\n\ndata: [DONE]\n\n",
        b"event: error\ndata:\ndata\n\ndata: [DONE]\n\n",
        b"event: error\ndata\ndata:\n\ndata: [DONE]\n\n",
    ],
    ids=["json", "text", "space", "newline", "bare-data", "colon-then-bare", "bare-then-colon"],
)
def test_complete_sse_refusal_reset_releases_hold_and_allows_fallback(tmp_path, monkeypatch, body):
    cheap = _run_meter(tmp_path / "direct.jsonl", _sse_429([body], True), reset=True)
    assert cheap["status"] == cheap["http_status"] == 429
    assert cheap["cost_known"] is True and cheap["cost_usd"] == 0

    monkeypatch.setenv("TEST_CHEAP_KEY", "cheap-secret")
    monkeypatch.setenv("TEST_STRONG_KEY", "strong-secret")
    settings = _length_gateway(tmp_path)
    calls = []

    def upstream(request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "cheap-v1":
            return _sse_429([body], True)
        return _completion({"prompt_tokens": 10, "completion_tokens": 2})

    limit = 0.00224604875
    path = tmp_path / "fallback.jsonl"
    budget = Budget(path, limit)
    meter = MeteredTransport(
        httpx.MockTransport(upstream),
        budget,
        {
            "cheap.test": {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES},
            "strong.test": {"tier": "strong", "model": "strong-v1", **STRONG_PRICES},
        },
    )
    with TestClient(create_app(settings, transport=meter)) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": MESSAGES},
            headers={**AUTH, "x-certiroute-mode": "cheap"},
        )
    assert response.status_code == 200
    assert response.headers["x-certiroute-tier"] == "strong"
    assert calls == ["cheap-v1", "strong-v1"]
    cheap, strong = meter.calls
    assert cheap["reserved_usd"] == pytest.approx(CHEAP_HOLD)
    assert cheap["cost_known"] is True and cheap["cost_usd"] == 0
    assert strong["reserved_usd"] == pytest.approx(STRONG_HOLD)
    assert strong["cost_known"] is True and strong["cost_usd"] == 0.0000175
    assert Budget(path, limit).charged == budget.charged == 0.0000175


@pytest.mark.parametrize("reset", [False, True])
def test_complete_sse_usage_survives_truncated_utf8_in_later_event(tmp_path, reset):
    first = (
        b'data: {"usage":{"prompt_tokens":100,"completion_tokens":50,'
        b'"prompt_tokens_details":{"cached_tokens":40}},"note":"caf\xc3\xa9"}\r\n\r\n'
    )
    tail = b'data: {"note":"caf\xc3'
    attempt = _run_meter(tmp_path / "budget.jsonl", _sse_429([first, tail], reset), reset=reset)
    assert attempt["cost_known"] is True
    assert attempt["cost_usd"] == 0.000021
    assert attempt["usage"]["prompt_tokens_details"]["cached_tokens"] == 40


UNTYPED_SSE_PREFIXES = [
    pytest.param(b"id", id="bare-id"),
    pytest.param(b"x-provider: mock", id="extension"),
    pytest.param(b"x-provider", id="bare-extension"),
    pytest.param(b"x.provider: mock", id="dotted-extension"),
    pytest.param("séquence: mock".encode(), id="unicode-extension"),
    pytest.param(b"x provider: mock", id="spaced-extension"),
    pytest.param(b"x provider", id="bare-spaced-extension"),
    pytest.param(b"x-provider : mock", id="space-before-colon"),
    pytest.param(b"[provider]: mock", id="bracketed-extension"),
    pytest.param(b'["provider"]: mock', id="array-extension"),
    pytest.param(b'"provider": mock', id="quoted-extension"),
    pytest.param(b"[1]: mock", id="numeric-array-extension"),
]
SSE_USAGE = (
    b'{"usage":{"prompt_tokens":100,"completion_tokens":50,'
    b'"prompt_tokens_details":{"cached_tokens":40}}}'
)
SSE_LATER_USAGE = b'{"usage":{"prompt_tokens":40,"completion_tokens":0}}'
SSE_TEXT_REFUSAL = b"data: rate limited\n\ndata: [DONE]\n\n"
TRUNCATED_DATA_LINE = b'data: {"note":"caf\xc3'
DECORATED_SSE_FIELDS = [b"[1] trace", b"[1]trace: mock", b'"provider"-trace: mock']


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "field",
    UNTYPED_SSE_PREFIXES
    + [b"[1]", b'["provider"]', b'"provider"', b"[true]", b"[{}]", b"[true]: mock", b"[{}]: mock"]
    + DECORATED_SSE_FIELDS,
)
def test_untyped_sse_refusal_ignores_usage_in_comment(tmp_path, reset, field):
    comment = b": " + SSE_USAGE + b"\n\n"
    refusal = b"data: rate limited\n\ndata: [DONE]\n\n"
    response = _sse_429([field + b"\n" + comment + refusal], reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == 429
    assert attempt["usage"] is None
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("field", UNTYPED_SSE_PREFIXES)
def test_untyped_sse_keeps_usage_before_truncated_utf8(tmp_path, reset, field):
    chunks = [
        field + b"\ndata: " + SSE_USAGE + b"\n\n",
        b'data: {"note":"caf\xc3',
    ]
    response = _sse_429(chunks, reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021
    assert attempt["usage"]["prompt_tokens_details"]["cached_tokens"] == 40


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("field", [b"[1]", b"[1] trace: mock", b"[1]: mock"] + DECORATED_SSE_FIELDS)
@pytest.mark.parametrize("tail", [b"", b"trace: caf\xc3"], ids=["open-data", "cut-utf8"])
def test_untyped_sse_ignores_unfinished_usage_after_json_like_extension(
    tmp_path, reset, field, tail
):
    chunks = [
        field + b"\n",
        b"data: " + SSE_USAGE + b"\n\n",
        b'data: {"usage":{"prompt_tokens":40,"completion_tokens":0}}\n' + tail,
    ]
    response = _sse_429(chunks, reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("field", [b"[1]", b"[null]", b'"provider"', b"[1] trace: mock"])
@pytest.mark.parametrize(
    "ending,dispatched",
    [(b"", False), (b"\n", False), (b"\nid: 7\n", False), (b"\n\n", True)],
    ids=["data", "line-end", "id-line", "blank-line"],
)
def test_untyped_sse_requires_blank_line_to_price_first_event(
    tmp_path, reset, field, ending, dispatched
):
    body = field + b"\ndata: " + SSE_USAGE + ending
    response = _sse_429([body], reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    if reset:
        assert attempt["http_status"] == 429
    assert attempt["cost_known"] is (dispatched or not reset)
    assert (attempt["usage"] is not None) is dispatched
    unpriced_cost = CHEAP_HOLD if reset else 0
    assert attempt["cost_usd"] == (0.000021 if dispatched else unpriced_cost)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "frame",
    [b": keep-alive\ndata: " + SSE_USAGE + b"\n", b": " + SSE_USAGE + b"\ndata: rate limited\n"],
    ids=["usage-in-data", "usage-in-comment"],
)
def test_untyped_sse_ignores_usage_in_unfinished_frame(tmp_path, reset, frame):
    response = _sse_429([b"x-provider: mock\n" + frame], reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["usage"] is None
    assert attempt["cost_known"] is not reset
    assert attempt["cost_usd"] == pytest.approx(CHEAP_HOLD if reset else 0)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "last_line",
    [
        b"data",
        b"data\n",
        b"data\n\n",
        b"id: 7",
        b"event: error",
        b"retry: 1000",
        b"dat",
        b"even",
        b"e",
        b"i",
        b"retr",
        b"dat\n",
        b"event",
        b"id",
        b"retry",
    ],
    ids=[
        "bare-data",
        "data-line",
        "data-frame",
        "id",
        "event",
        "retry",
        "partial-data",
        "even",
        "e",
        "i",
        "retr",
        "partial-data-line",
        "bare-event",
        "bare-id",
        "bare-retry",
    ],
)
@pytest.mark.parametrize(
    "prefix", [b"x-provider: mock\n: ", b"x-provider: "], ids=["comment", "extension-value"]
)
def test_untyped_sse_keeps_ignored_fields_unbilled(tmp_path, reset, last_line, prefix):
    body = prefix + SSE_USAGE + b"\n" + last_line
    response = _sse_429([body], reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["usage"] is None
    assert attempt["cost_known"] is not reset
    assert attempt["cost_usd"] == (CHEAP_HOLD if reset else 0)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("line_end", [b"\n", b"\r\n", b"\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("partial", [b"even", b"d", b"dat", b"i", b"retr"])
def test_untyped_sse_keeps_extension_usage_unbilled_after_partial_field_and_blank_line(
    tmp_path, reset, line_end, partial
):
    first = b"x-provider: " + SSE_USAGE + line_end + partial + line_end
    chunks = [first, line_end] if reset else [first + line_end]
    response = _sse_429(chunks, reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    if reset:
        assert attempt["http_status"] == 429
    assert attempt["usage"] is None
    assert attempt["cost_known"] is not reset
    assert attempt["cost_usd"] == (CHEAP_HOLD if reset else 0)


@pytest.mark.parametrize(
    "opening,closing",
    [(b"", b""), (b"[\n", b"\n]"), (b"[1]", b"")],
    ids=["object", "array", "concatenated"],
)
def test_untyped_json_recovery_keeps_usage_before_a_data_line(tmp_path, opening, closing):
    body = opening + SSE_USAGE + closing + b"\ndata: [DONE]\n\n"
    response = _sse_429([body], True, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=True)
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("opening,closing", [(b"", b""), (b"[\n", b"\n]")], ids=["object", "array"])
@pytest.mark.parametrize("tail_prefix", [b"data: ", b""], ids=["data-line", "second-json"])
def test_untyped_json_recovery_keeps_usage_before_truncated_utf8(
    tmp_path, reset, opening, closing, tail_prefix
):
    leading_json = opening + SSE_USAGE + closing
    tail = b"\n" + tail_prefix + b'{"note":"caf\xc3'
    response = _sse_429([leading_json, tail], reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021
    assert attempt["usage"]["prompt_tokens_details"]["cached_tokens"] == 40


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "first", [b"null", b"true", b"false", b"1", b"-1", b"0.25", b'"s"', b"{}", b"[]"]
)
@pytest.mark.parametrize("tail_prefix", [b"data: ", b""], ids=["data-line", "json-tail"])
def test_untyped_json_recovery_keeps_usage_after_scalar(tmp_path, reset, first, tail_prefix):
    chunks = [first + b"\n", SSE_USAGE + b"\n", tail_prefix + b'{"note":"caf\xc3']
    response = _sse_429(chunks, reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("second", [b"false", b"0", b"null"])
@pytest.mark.parametrize("tail", [b'data: {"note":"caf\xc3', b"event: err", b"retr"])
def test_untyped_json_recovery_keeps_usage_after_two_scalars(tmp_path, reset, second, tail):
    chunks = [b"null\n", second + b"\n", SSE_USAGE + b"\n", tail]
    response = _sse_429(chunks, reset, typed=False)
    attempt = _run_meter(tmp_path / "budget.jsonl", response, reset=reset)
    assert attempt["status"] == ("transport_error" if reset else 429)
    if reset:
        assert attempt["http_status"] == 429
    assert attempt["cost_known"] is True and attempt["cost_usd"] == 0.000021


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "chunks,has_usage,complete_refusal",
    [
        pytest.param(
            [
                b'"provider"[1]: mock\n: '
                + SSE_USAGE
                + b"\n\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="bracket-decoration-comment",
        ),
        pytest.param(
            [
                b'"provider"[1]: mock\ndata: ' + SSE_USAGE + b"\n\n"
                b'data: {"usage":{"prompt_tokens":40,"completion_tokens":0}}\n'
            ],
            True,
            False,
            id="bracket-decoration-open-event",
        ),
        *[
            pytest.param([b"[1]-trace: " + SSE_USAGE + b"\n", tail], False, False, id=case)
            for tail, case in [
                (b"da\r\n\r", "partial-da"),
                (b"ev\r\n\n", "partial-ev"),
                (b"re\n\n", "partial-re"),
            ]
        ],
        *[
            pytest.param(
                [prefix, SSE_USAGE + b"\n", b'data: {"note":"caf\xc3'], True, False, id=case
            )
            for prefix, case in [
                (b"null false\n", "same-line-first-scalars"),
                (b"null\nfalse 0\n", "same-line-later-scalars"),
                (b'"label" null\n', "same-line-string-scalar-control"),
            ]
        ],
        *[
            pytest.param(
                [b"[1] trace: mock\n" + second + b"\ndata: " + SSE_USAGE + ending],
                dispatched,
                False,
                id=f"{field}-{event}",
            )
            for second, field in [
                (b"[2]: mock", "second-extension"),
                (b"[2]", "bare-second-extension"),
            ]
            for ending, dispatched, event in [(b"\n", False, "open"), (b"\n\n", True, "dispatched")]
        ],
        pytest.param(
            [
                b'["region:eu"]-trace: mock\n: '
                + SSE_USAGE
                + b"\n\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="colon-in-extension-comment",
        ),
        pytest.param(
            [
                b'"provider"[1]-trace: mock\ndata: '
                + SSE_USAGE
                + b"\n\ndata: "
                + SSE_LATER_USAGE
                + b"\n"
            ],
            True,
            False,
            id="round16-decoration-after-json-bracket",
        ),
        *[
            pytest.param(
                [b"[1]-trace: " + SSE_USAGE + b"\n", tail],
                False,
                False,
                id=f"round16-extension-then-{field}",
            )
            for tail, field in [
                (b"eve\r\n\r: keepalive\n", "partial-field-and-keepalive"),
                (b"id: 7\n\n", "id"),
                (b"event: error\n\n", "event"),
                (b"retry: 750\n\n", "retry"),
            ]
        ],
        *[
            pytest.param(
                [*prefix, b'data: {"note":"caf\xc3'], True, False, id=f"round16-scalars-{case}"
            )
            for prefix, case in [
                ([b'null "label"\n', SSE_USAGE + b"\n"], "quoted-second"),
                ([b"null false " + SSE_USAGE + b"\n"], "object-on-same-line"),
            ]
        ],
        *[
            pytest.param(
                [prefix + b"data: " + SSE_USAGE + ending],
                dispatched,
                False,
                id=f"round16-bare-first-{field}-{event}",
            )
            for prefix, field in [
                (b"[1]\n[3] trace: mock\n", "array"),
                (b"[1] trace\n[3]: mock\n", "decorated"),
            ]
            for ending, dispatched, event in [
                (b"\n", False, "open"),
                (b"\n\n", True, "dispatched"),
                (b"\n\ndata: " + SSE_LATER_USAGE + b"\n", True, "dispatched-then-open"),
            ]
        ],
        *[
            pytest.param(
                [prefix + b"\n: " + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round16-internal-colon-{field}",
            )
            for prefix, field in [
                (b'["region:eu"]-trace', "array"),
                (b'"region:eu"-trace', "string"),
                (b'{"region":"eu:west"}-trace', "object"),
            ]
        ],
        pytest.param(
            [b'["region:eu"]-trace\ndata: ' + SSE_USAGE + b"\n"],
            False,
            False,
            id="round16-internal-colon-open-event",
        ),
        pytest.param(
            [b'"provider"[2-west]: mock\n: ' + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
            False,
            True,
            id="round16-digit-led-bracket-label",
        ),
        pytest.param(
            [
                b'"provider"[1]"west"-trace: mock\n',
                b"data: " + SSE_USAGE + b"\n\n",
                b"data: " + SSE_LATER_USAGE + b"\n",
            ],
            True,
            False,
            id="round17-quoted-suffix-after-bracket",
        ),
        pytest.param(
            [b"[1]\n[2]-trace: " + SSE_USAGE + b"\n", b"eve\r\n\r: keepalive\n"],
            False,
            False,
            id="round17-bare-extension-before-keepalive",
        ),
        pytest.param(
            [b"[1]\n[2]\n[3]: mock\n", b"data: " + SSE_USAGE + b"\n"],
            False,
            False,
            id="round17-two-bare-extensions",
        ),
        *[
            pytest.param(
                [prefix + b"\n", b'data: {"note":"caf\xc3'],
                True,
                False,
                id=f"round17-{case}",
            )
            for prefix, case in [
                (b'null "label" ' + SSE_USAGE + b" null", "trailing-scalar"),
                (b"-0.5 " + SSE_USAGE, "single-numeric-scalar"),
                (b'null "label" [' + SSE_USAGE, "incomplete-array"),
            ]
        ],
        *[
            pytest.param(
                [prefix + b"\n", b": " + SSE_USAGE + b"\n\n", SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round17-{case}",
            )
            for prefix, case in [
                (b'["region:eu"][2]-trace', "internal-colon-before-adjacent-bracket"),
                (b"[2-west]: mock", "leading-digit-led-bracket-label"),
                (b'"provider"[2-west]"-trace: mock', "digit-led-label-before-open-quote"),
                (b'"provider"[2:"west"]-trace', "internal-colon-in-digit-led-label"),
                (b'["region:eu"]', "bare-internal-colon-metadata"),
            ]
        ],
        pytest.param(
            [
                b'[1]"west"-trace: mock\ndata: '
                + SSE_USAGE
                + b"\n\ndata: "
                + SSE_LATER_USAGE
                + b"\n"
            ],
            True,
            False,
            id="round18-01-leading-array-quoted-suffix",
        ),
        *[
            pytest.param(
                [prefix + b"\n: " + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round18-01-leading-label-{case}",
            )
            for prefix, case in [
                (b'[2-west]"eu"-trace: mock', "closed-quote"),
                (b'[2-west]"eu""-trace: mock', "open-second-quote"),
            ]
        ],
        pytest.param(
            [b"[1]\nevent\n[2]-trace: " + SSE_USAGE + b"\n: keepalive\n"],
            False,
            False,
            id="round18-02-sibling-before-extension",
        ),
        pytest.param(
            [b'null "label" ' + SSE_USAGE + b' "west\n', TRUNCATED_DATA_LINE],
            True,
            False,
            id="round18-03-truncated-trailing-string",
        ),
        *[
            pytest.param(
                [prefix + b"\n: " + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round18-04-member-colon-{case}",
            )
            for prefix, case in [
                (b'[{"region":"eu"}][2]-trace', "array"),
                (b'{"region":2}', "object"),
                (b'[2]{"region":2}-trace: mock', "leading-array-before-object"),
            ]
        ],
        pytest.param(
            [b"[] 0 " + SSE_USAGE + b"\n", TRUNCATED_DATA_LINE],
            True,
            False,
            id="round18-05-structured-metadata-before-scalar",
        ),
        pytest.param(
            [b'null "label" {"report":' + SSE_USAGE + b"\n", TRUNCATED_DATA_LINE],
            True,
            False,
            id="round18-06-usage-in-open-object",
        ),
        *[
            pytest.param(
                [prefix + b"\n[3]\n: " + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round18-07-bare-line-after-{case}",
            )
            for prefix, case in [
                (b'["region:eu"][2]-trace', "decorated-array"),
                (b'"provider"[2:"west"]-trace', "digit-led-label"),
                (b'["region:eu"]', "undecorated-array"),
            ]
        ],
        *[
            pytest.param(
                [prefix + b"\n: " + SSE_USAGE + b"\n\nevent: error\n"],
                False,
                False,
                id=f"round18-08-comment-and-sibling-after-{case}",
            )
            for prefix, case in [
                (b'["region:eu"]', "undecorated-array"),
                (b'"provider"[2:"west"]-trace', "digit-led-label"),
            ]
        ],
        *[
            pytest.param(
                [b"[1]\n" + bare + b"\n[3]: mock\ndata: " + SSE_USAGE + b"\n"],
                False,
                False,
                id=f"round18-09-bare-{case}-before-extension",
            )
            for bare, case in [
                (b"[2]\nx-trace", "plain-name"),
                (b'[2]"west"', "adjacent-prefixes"),
                (b"[2-west]", "digit-led-label"),
            ]
        ],
        *[
            pytest.param(
                [b"[1]\n[2:west]\n" + tail],
                False,
                False,
                id=f"round18-10-later-label-colon-before-{case}",
            )
            for tail, case in [
                (b": " + SSE_USAGE + b"\n\n", "comment"),
                (b"[3]: mock\ndata: " + SSE_USAGE + b"\n", "open-data"),
            ]
        ],
        pytest.param(
            [b"[1]\n[2:west] " + SSE_USAGE + b"\n: keepalive\n"],
            False,
            False,
            id="round18-10-later-label-colon-before-extension-usage",
        ),
        *[
            pytest.param(
                [document + b" " + scalar + b"\n", TRUNCATED_DATA_LINE],
                True,
                False,
                id=f"round18-11-trailing-{case}",
            )
            for document, scalar, case in [
                (SSE_USAGE, b"0", "zero"),
                (b"[" + SSE_USAGE + b"]", b"0", "zero-after-array"),
                (SSE_USAGE, b"-0.5", "decimal"),
                (SSE_USAGE, b"2.5e1", "exponent"),
                (SSE_USAGE, b"true", "true"),
                (SSE_USAGE, b"false", "false"),
                (SSE_USAGE, b"null", "null"),
            ]
        ],
        *[
            pytest.param(
                [prefix + SSE_USAGE + b"\n", TRUNCATED_DATA_LINE],
                True,
                False,
                id=f"round18-12-open-array-{case}",
            )
            for prefix, case in [
                (b'null "label" [\n', "line-break"),
                (b"[] 0 [", "after-structured-metadata"),
                (b'null "label"[', "adjacent-to-string"),
            ]
        ],
        *[
            pytest.param(
                [prefix + b"\n: " + SSE_USAGE + b"\n\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round19-01-open-{decoration}",
            )
            for prefix, decoration in [
                (b'[1]"eu""-trace: mock', "quote"),
                (b'[1]"eu"[-trace: mock', "bracket"),
            ]
        ],
        pytest.param(
            [b'[1]"eu""-trace: mock\ndata: ' + SSE_USAGE + b"\n\ndata: " + SSE_LATER_USAGE + b"\n"],
            True,
            False,
            id="round19-01-dispatched-then-open-event",
        ),
        *[
            pytest.param([prefix, b'data: {"note":"west'], True, False, id=f"round19-{case}")
            for prefix, case in [
                (b'null "label" ' + SSE_USAGE + b' "\\u00\n', "02-unicode-escape"),
                (b"{} 0" + SSE_USAGE + b"\n", "04-adjacent-usage"),
                (b'null []{} {"report":' + SSE_USAGE + b"\n", "04-adjacent-containers"),
                (b"null[][\n" + SSE_USAGE + b"\n", "04-adjacent-open-array"),
                (SSE_USAGE + b"0\n", "08-adjacent-trailing-scalar"),
                (b'null "label" [\n' + SSE_USAGE + b', "west]\n', "09-bracket-in-open-string"),
            ]
        ],
        *[
            pytest.param([body], False, False, id=f"round19-{case}")
            for body, case in [
                (b'{"region":2}\nx-trace: mock\n: ' + SSE_USAGE + b"\n", "03-later-extension"),
                (b'["region:eu"]\n[3]\n: ' + SSE_USAGE + b"\n\ndat", "05-partial-data"),
                (b'["region:eu"]\n: ' + SSE_USAGE + b"\n\neve", "05-partial-event"),
                (b'[1]"west"\n[3]: mock\ndata: ' + SSE_USAGE + b"\n", "06-bare-prefixes"),
                (
                    b'[1]"west"\n{"region":2}\n: ' + SSE_USAGE + b"\n\nid: 1\n",
                    "06-bare-prefixes-before-comment",
                ),
                (
                    b'[1]\n"west"[2:eu] ' + SSE_USAGE + b"\n: keepalive\n",
                    "07-quoted-prefix-before-label",
                ),
                (b"[1]\nid: 7\n2 west: " + SSE_USAGE + b"\n: keepalive\n", "10-after-id"),
                (b"[1]\nevent\n2 west: " + SSE_USAGE + b"\n: keepalive\n", "10-after-bare-event"),
                (b"[1-west]\n[3]: mock\ndata: " + SSE_USAGE + b"\n", "11-bare-digit-led-label"),
            ]
        ],
        pytest.param(
            [b"[1][2-west: " + SSE_USAGE + b"\n" + SSE_TEXT_REFUSAL],
            False,
            True,
            id="round20-01-open-second-bracket-extension",
        ),
        *[
            pytest.param([prefix, b'data: {"note":"west'], True, False, id=f"round20-{case}")
            for prefix, case in [
                (b'null "label" ' + SSE_USAGE + b' "\\u0041\n', "02-four-unicode-digits"),
                (b'{}true"west" ' + SSE_USAGE + b"\n", "04-adjacent-quoted-value"),
                (SSE_USAGE + b"tru\n", "08-adjacent-partial-literal"),
                (b"[" + SSE_USAGE + b', "west]\\u00\n', "09-bracket-in-unicode-cut-string"),
            ]
        ],
        *[
            pytest.param([body], False, False, id=f"round20-{case}")
            for body, case in [
                (
                    b'{"region":2}\n"trace: warm\nx-trace: mock\n: ' + SSE_USAGE + b"\n",
                    "03-intervening-quoted-extension",
                ),
                (b'"edge:west" []\n: ' + SSE_USAGE + b"\n\nret", "05-scalar-before-comment"),
                (
                    b'[1]"west"[2-edge]\n[3]: mock\ndata: ' + SSE_USAGE + b"\n",
                    "06-final-bare-bracket-label",
                ),
                (b'[1]\n"west"[2:eu mock\n: ' + SSE_USAGE + b"\n", "07-open-later-label"),
                (
                    b"[1]\nretry: 7\n2 [3]: " + SSE_USAGE + b"\n: keepalive\n",
                    "10-scalar-array-extension",
                ),
                (b"[1-west\n[3]: mock\ndata: " + SSE_USAGE + b"\n", "11-open-bare-label"),
            ]
        ],
        *[
            pytest.param(
                [label + value + b"\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round21-01-{name}-{shape}",
            )
            for label, name in [(b"[1][2.west: ", "dotted"), (b"[1][2_edge: ", "underscored")]
            for value, shape in [(SSE_USAGE, "object"), (b"[" + SSE_USAGE + b"]", "array")]
        ],
        *[
            pytest.param([prefix + b'\ndata: {"note":"west'], True, False, id=f"round21-{case}")
            for prefix, case in [
                (b'null "label" ' + SSE_USAGE + b'"\\u0041', "02-unicode-cut-after-object"),
                (b'null "label" [' + SSE_USAGE + b']"\\u0041', "02-unicode-cut-after-array"),
                (b'[]true"west"false ' + SSE_USAGE, "04-literal-after-quote"),
                (b'{}true"west"2 ' + SSE_USAGE, "04-number-after-quote"),
            ]
        ],
        *[
            pytest.param([body], False, False, id=f"round21-{case}")
            for body, case in [
                (
                    b'{"region":2}\n2 "trace: warm\nx-trace: mock\n: ' + SSE_USAGE + b"\n",
                    "03-scalar-led-open-quote",
                ),
                (
                    b'{"region":2}\n"trace: C:\\logs\nx-trace: mock\n: ' + SSE_USAGE + b"\n",
                    "03-quoted-path",
                ),
                (b'true "edge:west" []\n: ' + SSE_USAGE + b"\n\nid", "05-boolean-and-id"),
                (b'2 "edge:west" []\n: ' + SSE_USAGE + b"\n\neve", "05-number-and-partial-event"),
                (b'[1]\n"west"[2.eu: mock\n: ' + SSE_USAGE + b"\n", "06-dotted-later-label"),
                (
                    b"[1]\nretry: 7\n2 [3] west: " + SSE_USAGE + b"\n: keepalive\n",
                    "07-scalar-array-and-word",
                ),
                (
                    b"[1]\nid: 7\n2 [3-west:eu] " + SSE_USAGE + b"\n: keepalive\n",
                    "07-scalar-and-bracketed-label",
                ),
                (b"[1-west edge\n[3]: mock\ndata: " + SSE_USAGE + b"\n", "08-compound-bare-label"),
                (b"[1.west\n[3]: mock\ndata: " + SSE_USAGE + b"\n", "08-dotted-bare-label"),
            ]
        ],
        *[
            pytest.param(
                [label + value + b"\n" + SSE_TEXT_REFUSAL],
                False,
                True,
                id=f"round22-01-open-second-label-{case}",
            )
            for label, value, case in [
                (b"[1][2west: ", SSE_USAGE, "adjacent-word"),
                (b"[1][2 west: ", SSE_USAGE, "spaced-word"),
                (b"[1][2.5west: ", b"[" + SSE_USAGE + b"]", "digit-led-dot-segment"),
            ]
        ],
        *[
            pytest.param(
                [b'null "label" ' + value + tail + b'\ndata: {"note":"west'],
                True,
                False,
                id=f"round22-{case}",
            )
            for value, tail, case in [
                (SSE_USAGE, rb'"\u0041x', "02-unicode-then-character"),
                (SSE_USAGE, rb'"\u0041' + b"\\", "02-unicode-then-backslash"),
                (b"[" + SSE_USAGE + b"]", rb'"\u0041\n', "02-unicode-then-escape"),
                (SSE_USAGE, rb'["west]\u0041', "03-adjacent-open-array"),
                (b"[" + SSE_USAGE + b"]", rb'{"west":"\u0041', "03-adjacent-open-object"),
                (SSE_USAGE, b"[1", "03-adjacent-open-numeric-array"),
                (SSE_USAGE, b'"west"fa', "07-adjacent-cut-false"),
                (b"[" + SSE_USAGE + b"]", b'"west"nul', "07-adjacent-cut-null"),
                (b"[" + SSE_USAGE + b"]", b'"west"-', "07-adjacent-minus"),
            ]
        ],
        *[
            pytest.param(
                [b'{"region":2}\n' + extension + b"\nx-trace: mock\n: " + SSE_USAGE + b"\n"],
                False,
                False,
                id=f"round22-{case}",
            )
            for extension, case in [
                (b'"west" "trace: warm', "04-quote-before-open-extension"),
                (b'2 "west" "trace: warm', "04-scalar-and-quote-before-open-extension"),
                (b'{"west":1} "trace: warm', "04-object-before-open-extension"),
                (rb'"trace: C:\logs"', "05-closed-quoted-path"),
                (b'2 "trace: warm"', "05-scalar-before-closed-extension"),
            ]
        ],
        *[
            pytest.param([body], False, False, id=f"round22-{case}")
            for body, case in [
                (b'true "west" "edge:west" []\n: ' + SSE_USAGE + b"\n\nid", "06-quote-and-id"),
                (
                    b'"west" "north" "edge:west" []\n: ' + SSE_USAGE + b"\n\nevent: error\n",
                    "06-two-quotes-and-event",
                ),
            ]
        ],
        *[
            pytest.param(
                [b"[1]\n" + extension + b": mock\n: " + SSE_USAGE + b"\n"],
                False,
                False,
                id=f"round22-08-open-later-label-{case}",
            )
            for extension, case in [
                (b'"west"[2west', "adjacent-word"),
                (b'"west""north"[2 west', "spaced-word"),
                (b'{"region":2}"west"[2.5west', "digit-led-dot-segment"),
            ]
        ],
        *[
            pytest.param(
                [b"[1]\nretry: 7\n2 " + extension + SSE_USAGE + b"\n: keepalive\n"],
                False,
                False,
                id=f"round22-09-scalar-led-{case}",
            )
            for extension, case in [
                (b'"west" region: ', "quote-before-word"),
                (b'"west"[3-west:eu] ', "quote-before-bracket-label"),
                (b'{"region":1} west: ', "object-before-word"),
            ]
        ],
        *[
            pytest.param(
                [label + b"\n[3]: mock\ndata: " + SSE_USAGE + b"\n"],
                False,
                False,
                id=f"round22-10-open-bare-label-{case}",
            )
            for label, case in [
                (b"[1west", "adjacent-word"),
                (b"[1 west", "spaced-word"),
                (b"[1.5west", "digit-led-dot-segment"),
                (b"[1", "digit-only"),
            ]
        ],
        pytest.param(
            [b'[1]\n"west"[2.5-west: mock\n: ' + SSE_USAGE + b"\n" + SSE_TEXT_REFUSAL],
            False,
            True,
            id="round23-finding-1-decimal-hyphen-open-label",
        ),
        pytest.param(
            [b"[1.25\n[3]: mock\ndata: " + SSE_USAGE + b"\ndata: rate limited\n\ndata: [DONE]\n\n"],
            False,
            True,
            id="round23-finding-2-decimal-bare-label",
        ),
        *[
            pytest.param(
                [
                    scalar
                    + b"\n[1.25\n[3]: mock\ndata: "
                    + SSE_USAGE
                    + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
                ],
                False,
                True,
                id=f"round24-finding-1-scalar-{name}",
            )
            for scalar, name in [
                (b"true", "true"),
                (b"false", "false"),
                (b"null", "null"),
                (b"1", "integer"),
                (b"0.5", "decimal"),
            ]
        ],
        *[
            pytest.param(
                [
                    scalar
                    + b"\n"
                    + label
                    + b"\n[3]: mock\ndata: "
                    + SSE_USAGE
                    + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
                ],
                False,
                True,
                id=f"round25-finding-1-{scalar_name}-{label_name}",
            )
            for scalar, scalar_name, label, label_name in [
                (b"true", "true", b"[1.25.trace", "trace"),
                (b"true", "true", b"[2.75.tail", "tail"),
                (b"true", "true", b"[12.125.trace.more", "trace-more"),
                (b"true", "true", b"[1.25.7", "numeric-segment"),
                (b"false", "false", b"[1.25.trace", "neighbor-trace"),
            ]
        ],
        pytest.param(
            [
                b"true\n[1.25.\n[3]: mock\ndata: "
                + SSE_USAGE
                + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="round26-finding-1-true-decimal-trailing-dot",
        ),
        pytest.param(
            [
                b"false\n[2.75.\n[3]: mock\ndata: "
                + SSE_USAGE
                + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="round26-neighbor-false-decimal-trailing-dot",
        ),
        pytest.param(
            [
                b"true\n[1.25..\n[3]: mock\ndata: "
                + SSE_USAGE
                + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="round27-finding-1-true-decimal-two-trailing-dots",
        ),
        pytest.param(
            [
                b"false\n[2.75..\n[3]: mock\ndata: "
                + SSE_USAGE
                + b"\ndata: rate limited\n\ndata: [DONE]\n\n"
            ],
            False,
            True,
            id="round27-neighbor-false-decimal-two-trailing-dots",
        ),
        *[
            pytest.param(
                [prefix + frame + SSE_TEXT_REFUSAL],
                has_usage,
                not has_usage,
                id=f"round28-{label_case}-{frame_case}",
            )
            for prefix, label_case in [
                *[
                    (scalar + label + b"\n" + field, f"{position}-{label.decode()}-{extension}")
                    for scalar, position in [(b"", "first"), (b"true\n", "after-scalar")]
                    for label in (b"[1.25.trace..", b"[1.25..trace", b"[12.", b"[12..")
                    for field, extension in [(b"", "bare"), (b"[3]: mock\n", "extension")]
                ],
                (b"[1.25...\n", "first-triple-dot"),
                (b"[1.25..\n[3]: mock\n", "first-double-dot-with-extension"),
                (b"[2.75..\n[3]: mock\n", "first-other-decimal-with-extension"),
                (b"[1.25....\n[3]: mock\n", "first-four-dots-with-extension"),
                (b"[1.25........\n[3]: mock\n", "first-eight-dots-with-extension"),
                (b"true\n [1.25..\n", "space-before-bracket"),
                (b"true\n\t[1.25..\n", "tab-before-bracket"),
                (b"true\n[ 1.25..\n", "space-after-bracket"),
                (b"true\n[-1.25..\n", "negative-decimal"),
                (b"true\n[1.25..\r[3]: mock\n", "bare-cr-before-extension"),
            ]
            for frame, has_usage, frame_case in [
                (b"data: " + SSE_USAGE + b"\n", False, "merged"),
                (b"data: {\ndata: " + SSE_USAGE[1:-1] + b"\ndata: }\n\n", True, "multiline"),
            ]
        ],
    ],
)
def test_untyped_429_settlement(tmp_path, reset, chunks, has_usage, complete_refusal):
    status = "transport_error" if reset and not complete_refusal else 429
    cost = 0.000021 if has_usage else (0 if status == 429 else CHEAP_HOLD)
    usage = json.loads(SSE_USAGE)["usage"] if has_usage else None
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, cost)


def _assert_429_settlement(path, chunks, reset, status, usage, cost, *, typed=False):
    attempt = _run_meter(path, _sse_429(chunks, reset, typed=typed), reset=reset)
    known = usage is not None or status == 429
    assert attempt["status"] == status
    if reset:
        assert attempt["http_status"] == 429
    assert attempt["reserved_usd"] == CHEAP_HOLD
    assert attempt["usage"] == usage
    assert attempt["cost_known"] is known
    assert attempt["cost_usd"] == cost
    reserve, settle = map(json.loads, path.read_bytes().splitlines())
    assert reserve["event"] == "reserve" and reserve["usd"] == CHEAP_HOLD
    assert reserve["id"] == settle["id"] == attempt["id"]
    assert settle["event"] == "settle"
    assert settle["status"] == status
    assert settle["usage"] == usage
    assert settle["cost_known"] is known
    assert settle["usd"] == cost


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("multiline", [False, True], ids=["merged", "multiline"])
@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(b"[1.25...:\n", id="colon-empty"),
        pytest.param(b"[-12..: mock\n", id="colon-negative"),
        pytest.param(b"[1..25: mock\n", id="colon-empty-segment"),
        pytest.param(b"true\n[-1.25.trace..: mock\n", id="colon-after-scalar"),
        pytest.param(b"[1.25...: [" + SSE_LATER_USAGE + b"]\n", id="colon-with-usage-value"),
        pytest.param(b'"mock"\n[-12..\n', id="quoted-scalar"),
        pytest.param(b'"mock"\r[-12..\n', id="quoted-scalar-cr"),
        pytest.param(b'"trace: mock"\r\n \t[\t-12.. \t\r', id="quoted-scalar-mixed-endings"),
        pytest.param(b'"mock"\n[1..25\nx-trace: mock\n', id="quoted-scalar-extension"),
        pytest.param(b"[- 1.25..\n", id="spaced-sign"),
        pytest.param(b"[1.25... trace\n", id="spaced-suffix"),
        pytest.param(b"true\n[-\t1.25..\nx-trace: mock\n", id="spaced-sign-after-scalar"),
        pytest.param(b"true\n[1.25...\ttrace\nx-trace: mock\n", id="spaced-suffix-after-scalar"),
    ],
)
def test_round29_dotted_sse_label_framing(tmp_path, prefix, multiline, reset):
    if multiline:
        frame = b"data: {\ndata: " + SSE_USAGE[1:-1] + b"\ndata: }\n\n"
        usage = json.loads(SSE_USAGE)["usage"]
        cost = 0.000021
    else:
        frame = b"data: " + SSE_USAGE + b"\n"
        usage = None
        cost = 0
    status = "transport_error" if reset and multiline else 429
    chunks = [prefix, frame, SSE_TEXT_REFUSAL]
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, cost)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("lower_frame", [False, True], ids=["refusal", "billable-event"])
@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(b"[-12..\nx: ", id="later-extension"),
        pytest.param(b"true\n[-12..\nx: ", id="after-scalar"),
        pytest.param(b"[1..25\nx: ", id="empty-segment"),
        pytest.param(b"[..\nx: ", id="dots-only"),
        pytest.param(b"[-1.25.trace..\n[3]: ", id="bracketed-extension"),
        pytest.param(b'"mock"\r[-12..\n[1..25\nx: ', id="consecutive-labels-after-scalar"),
    ],
)
def test_round29_dotted_sse_label_ignores_extension_usage(tmp_path, prefix, lower_frame, reset):
    chunks = [prefix + SSE_USAGE + b"\n"]
    if lower_frame:
        chunks.append(b"data: {\ndata: " + SSE_LATER_USAGE[1:-1] + b"\ndata: }\n\n")
    chunks.append(SSE_TEXT_REFUSAL)
    status = "transport_error" if reset and lower_frame else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"] if lower_frame else None
    cost = 0.000003 if lower_frame else 0
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, cost)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b'{"label":"[-12.."\n,' + SSE_USAGE[1:], id="object-with-label-string"),
        pytest.param(b'"mock"\r[\t-1.25 \r,\n' + SSE_USAGE + b"\n]", id="complete-array"),
        pytest.param(b'"mock"\r[\t-1.25 \r,\n' + SSE_USAGE, id="truncated-array"),
        pytest.param(b"true\n[1.25..\n" + SSE_USAGE, id="usage-after-bare-label"),
        pytest.param(b"true\n" + SSE_USAGE + b"\n[1.25..", id="usage-before-bare-label"),
    ],
)
def test_round29_dotted_sse_label_preserves_raw_usage(tmp_path, raw, reset):
    chunks = [raw, b"\ndata: [DONE]\n\n"]
    status = "transport_error" if reset else 429
    usage = json.loads(SSE_USAGE)["usage"]
    path = tmp_path / "budget.jsonl"
    _assert_429_settlement(path, chunks, reset, status, usage, 0.000021)


_ESCAPED_QUOTE_SCALAR = rb'"\""'


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("leading", [b"", _ESCAPED_QUOTE_SCALAR + b"\n", b"0\n"])
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"[1.25," + SSE_LATER_USAGE + b"]\n", id="complete"),
        pytest.param(b"[1.25,\n" + SSE_LATER_USAGE + b"\n]\n", id="multiline"),
        pytest.param(b"[1.25,\n" + SSE_LATER_USAGE + b"\n", id="truncated"),
    ],
)
@pytest.mark.parametrize(
    "extension",
    [
        pytest.param(b"", id="no-extension"),
        pytest.param(b"x: " + SSE_USAGE + b"\n", id="object-value"),
        pytest.param(b"[1.25..trace: [" + SSE_USAGE + b"]\n", id="array-value"),
        pytest.param(b'x: {"a":[{"b":' + SSE_USAGE + b"}]}\n", id="nested-value"),
    ],
)
def test_round30_numeric_array_preserves_usage_before_extension(
    tmp_path, reset, leading, raw, extension
):
    chunks = [leading + raw, extension, SSE_TEXT_REFUSAL]
    status = "transport_error" if reset else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"]
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("billable", [False, True], ids=["refusal", "billable"])
@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(b"[1 .25..trace\n[12?: note\n", id="space-before-dot"),
        pytest.param(
            _ESCAPED_QUOTE_SCALAR + b"\n[1\t.25..trace\n[12?: note\n", id="tab-before-dot"
        ),
        *[
            pytest.param(
                leading + b"[1.25..trace\n[12?: " + value + b"\n", id=f"{position}-{shape}"
            )
            for leading, position in [(b"", "first"), (_ESCAPED_QUOTE_SCALAR + b"\n", "scalar")]
            for value, shape in [
                (b"[" + SSE_USAGE + b"]", "extension-array"),
                (SSE_USAGE, "extension-object"),
                (b'{"a":[{"b":' + SSE_USAGE, "extension-truncated"),
            ]
        ],
        pytest.param(b"[12:\n", id="integer-first"),
        pytest.param(_ESCAPED_QUOTE_SCALAR + b" 0\n[12:\n", id="integer-after-two-scalars"),
        pytest.param(
            b"0 " + _ESCAPED_QUOTE_SCALAR + b"\n[12:\n", id="integer-after-reversed-scalars"
        ),
        pytest.param(
            _ESCAPED_QUOTE_SCALAR + b" 0\n[1 .25..trace:\n", id="spaced-dot-after-two-scalars"
        ),
        pytest.param(b"[- 12:\n", id="space-after-minus"),
        pytest.param(_ESCAPED_QUOTE_SCALAR + b"\n[-\t12: \t\r", id="tab-after-minus-with-bare-cr"),
    ],
)
def test_round30_open_bracket_label_preserves_sse_framing(tmp_path, reset, billable, prefix):
    if billable:
        frame = b"data: {\ndata: " + SSE_LATER_USAGE[1:-1] + b"\ndata: }\n\n"
        usage = json.loads(SSE_LATER_USAGE)["usage"]
        cost = 0.000003
    else:
        frame = b"data: " + SSE_USAGE + b"\n"
        usage = None
        cost = 0
    body = prefix + frame + SSE_TEXT_REFUSAL
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset and billable else 429
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, cost)


_ROUND31_EXTENSION = b"x: " + SSE_USAGE + b"\n"
_ROUND31_BRACKET_EXTENSION = b"[12?: " + SSE_USAGE + b"\n"
_ROUND31_WRAPPED_EXTENSION = b"[12?: [" + SSE_USAGE + b"]\n"
_ROUND31_COMPLETE_ARRAY = b"[0," + SSE_LATER_USAGE + b"]\n"
_ROUND31_PENDING_ARRAY = b"[1.25,\n" + SSE_LATER_USAGE + b",\n"


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "raw,extension,tail",
    [
        pytest.param(
            b'{"result":' + _ROUND31_COMPLETE_ARRAY,
            _ROUND31_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="unfinished-object",
        ),
        pytest.param(
            b'{"result":' + _ROUND31_COMPLETE_ARRAY,
            _ROUND31_WRAPPED_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="unfinished-object-bracket-extension",
        ),
        pytest.param(
            b'{"outer":{"result":' + _ROUND31_COMPLETE_ARRAY,
            _ROUND31_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="two-unfinished-objects",
        ),
        pytest.param(
            b'{"result":[0,' + SSE_LATER_USAGE + b"\n",
            _ROUND31_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="unfinished-object-and-array",
        ),
        pytest.param(
            b'{"result":' + _ROUND31_COMPLETE_ARRAY,
            b"",
            SSE_TEXT_REFUSAL,
            id="unfinished-object-without-extension",
        ),
        pytest.param(
            _ROUND31_PENDING_ARRAY, _ROUND31_BRACKET_EXTENSION, SSE_TEXT_REFUSAL, id="pending-comma"
        ),
        pytest.param(
            b"0\ntrue\n" + _ROUND31_PENDING_ARRAY,
            _ROUND31_BRACKET_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="pending-comma-after-scalar-lines",
        ),
        pytest.param(
            b"0 " + _ROUND31_PENDING_ARRAY,
            _ROUND31_BRACKET_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="pending-comma-after-inline-scalar",
        ),
        pytest.param(
            b"0\ntrue\n" + _ROUND31_PENDING_ARRAY + b"]\n",
            _ROUND31_EXTENSION,
            SSE_TEXT_REFUSAL,
            id="trailing-comma-before-close",
        ),
        pytest.param(
            _ROUND31_PENDING_ARRAY, b"", SSE_TEXT_REFUSAL, id="pending-comma-without-extension"
        ),
        pytest.param(_ROUND31_COMPLETE_ARRAY, _ROUND31_EXTENSION, b"", id="terminal-extension"),
        pytest.param(
            _ROUND31_COMPLETE_ARRAY,
            _ROUND31_WRAPPED_EXTENSION,
            b"",
            id="terminal-bracket-extension",
        ),
        pytest.param(
            b"[1.25,\n" + SSE_LATER_USAGE + b"\n",
            _ROUND31_EXTENSION.rstrip(b"\n"),
            b"",
            id="terminal-extension-after-truncated-array",
        ),
        pytest.param(
            b"0\ntrue\n[-1," + SSE_LATER_USAGE + b"]\n",
            _ROUND31_WRAPPED_EXTENSION,
            b"",
            id="terminal-extension-after-negative-array-and-scalars",
        ),
        pytest.param(
            b'{"label":"[12ms .trace"\n,' + SSE_LATER_USAGE[1:] + b"\n",
            _ROUND31_EXTENSION,
            b"",
            id="terminal-extension-after-object-with-label",
        ),
        pytest.param(
            _ROUND31_PENDING_ARRAY,
            _ROUND31_BRACKET_EXTENSION,
            b"",
            id="terminal-after-pending-comma",
        ),
        pytest.param(_ROUND31_COMPLETE_ARRAY, b"", b"", id="standalone-raw-array"),
    ],
)
def test_round31_raw_usage_stops_at_extension(tmp_path, reset, raw, extension, tail):
    status = "transport_error" if reset else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"]
    _assert_429_settlement(
        tmp_path / "budget.jsonl", [raw, extension, tail], reset, status, usage, 0.000003
    )


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("frame", ["refusal", "merged-refusal", "billable"])
@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(b"[12ms .trace\n[12?: note\n", id="suffix-before-spaced-dot"),
        pytest.param(b"true\n[12-ms .trace\n[12?: note\n", id="dashed-suffix-after-scalar"),
        pytest.param(b"[12trace42\n" + _ROUND31_BRACKET_EXTENSION, id="integer-word-suffix"),
        pytest.param(b"[12_34\n" + _ROUND31_WRAPPED_EXTENSION, id="integer-underscore-suffix"),
        pytest.param(
            _ESCAPED_QUOTE_SCALAR + b"\n[12trace42\n" + _ROUND31_BRACKET_EXTENSION,
            id="integer-word-suffix-after-quote",
        ),
        pytest.param(
            b"0\n[12trace42\n[12?: [" + SSE_USAGE + b"\n", id="interrupted-extension-array"
        ),
        pytest.param(
            b'0\n[12trace42\n[12?: {"a":[{"b":' + SSE_USAGE + b"\n",
            id="interrupted-nested-extension",
        ),
        pytest.param(
            _ESCAPED_QUOTE_SCALAR + b"\n[12trace42\n", id="integer-label-without-extension"
        ),
        pytest.param(b"[+ 12:\n" + _ROUND31_WRAPPED_EXTENSION, id="plus-space"),
        pytest.param(b"[+\t12:\n" + _ROUND31_WRAPPED_EXTENSION, id="plus-tab"),
        pytest.param(b"[+12:\n" + _ROUND31_WRAPPED_EXTENSION, id="plus-contiguous"),
        pytest.param(
            _ESCAPED_QUOTE_SCALAR + b"\n0\n[+ 12:\n" + _ROUND31_WRAPPED_EXTENSION,
            id="plus-integer-after-scalar-lines",
        ),
        pytest.param(b"[+ 1.25:\n" + _ROUND31_WRAPPED_EXTENSION, id="plus-dotted-control"),
    ],
)
def test_round31_integer_label_preserves_sse_framing(tmp_path, reset, frame, prefix):
    billable = frame == "billable"
    if billable:
        prefix += b"data: {\ndata: " + SSE_LATER_USAGE[1:-1] + b"\ndata: }\n\n"
    elif frame == "merged-refusal":
        prefix += b"data: " + SSE_USAGE + b"\n"
    body = prefix + SSE_TEXT_REFUSAL
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset and billable else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"] if billable else None
    cost = 0.000003 if billable else 0
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, cost)


_ROUND32_ARRAY = _ROUND31_COMPLETE_ARRAY.rstrip(b"\n")
_ROUND32_WRAPPER = b'{"result":' + _ROUND32_ARRAY + b"}\n"


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("tail", [b"", SSE_TEXT_REFUSAL], ids=["terminal", "refusal"])
@pytest.mark.parametrize(
    "raw,extension",
    [
        pytest.param(_ROUND32_WRAPPER, b"", id="standalone-wrapper"),
        pytest.param(_ROUND32_WRAPPER, _ROUND31_BRACKET_EXTENSION, id="bracket-field"),
        pytest.param(_ROUND32_WRAPPER, _ROUND31_WRAPPED_EXTENSION, id="array-extension-value"),
        pytest.param(
            b'{"result":[-7,\n' + SSE_LATER_USAGE + b"\n]}\n",
            b'x: {"result":' + SSE_USAGE + b"\n",
            id="multiline-wrapper-interrupted-extension",
        ),
        pytest.param(b"[" + _ROUND32_ARRAY + b"]\n", b"", id="nested-array"),
        pytest.param(
            b'{"outer":[{"inner":' + _ROUND32_ARRAY + b"}]}\n",
            _ROUND31_BRACKET_EXTENSION,
            id="nested-wrappers",
        ),
    ],
)
def test_round32_complete_wrapper_preserves_usage(tmp_path, reset, tail, raw, extension):
    body = raw + extension + tail
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"]
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("field", [b"x: ", b"[27?: "], ids=["simple-field", "bracket-field"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["object-value", "array-value"])
@pytest.mark.parametrize("newline", [b"", b"\n"], ids=["no-newline", "newline"])
def test_round32_extension_only_has_no_usage(tmp_path, reset, field, wrapped, newline):
    value = b"[" + SSE_USAGE + b"]" if wrapped else SSE_USAGE
    body = field + value + newline
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset else 429
    cost = CHEAP_HOLD if reset else 0.0
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, None, cost)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("number", [b"-7", b"0", b"21.5"], ids=["negative", "zero", "decimal"])
@pytest.mark.parametrize(
    "tail",
    [b"", _ROUND31_EXTENSION, SSE_TEXT_REFUSAL, _ROUND31_EXTENSION + SSE_TEXT_REFUSAL],
    ids=["no-tail", "extension", "refusal", "extension-and-refusal"],
)
def test_round32_closed_inner_object_preserves_usage(tmp_path, reset, number, tail):
    body = b'{"o":{"i":[' + number + b"," + SSE_LATER_USAGE + b"]}\n" + tail
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset else 429
    usage = json.loads(SSE_LATER_USAGE)["usage"]
    _assert_429_settlement(tmp_path / "budget.jsonl", chunks, reset, status, usage, 0.000003)


_ROUND33_DEEPER_USAGE = b'{"r":[' + SSE_USAGE + b",[" + SSE_LATER_USAGE + b"]]"
_ROUND33_QUOTED_EXTENSION = b'"trace": ' + SSE_USAGE + b"\n"
_ROUND33_ARRAY_EXTENSION = b"[0,0]: " + SSE_USAGE + b"\n"
_ROUND33_BRACKET_EXTENSION = b"[49?: " + SSE_USAGE + b"\n"


def _round33_event(payload):
    return b"data: {\ndata: " + payload[1:-1] + b"\ndata: }\n\n"


_ROUND33_LOW_EVENT = _round33_event(SSE_LATER_USAGE)
_ROUND33_UNFINISHED = b'{"r":[' + SSE_LATER_USAGE + b"\n"
_ROUND33_ARRAY_PREFIX = b"[" + SSE_LATER_USAGE + b",\n"
_ROUND33_OBJECT_PREFIX = b'{"r":' + SSE_LATER_USAGE + b"\n"


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,payload,complete_refusal",
    [
        pytest.param(
            _ROUND33_DEEPER_USAGE + b"}\n", SSE_LATER_USAGE, False, id="later-deeper-array"
        ),
        pytest.param(
            _ROUND33_DEEPER_USAGE + b"}\n" + _ROUND33_LOW_EVENT,
            SSE_LATER_USAGE,
            False,
            id="later-deeper-array-before-event",
        ),
        pytest.param(
            _ROUND33_DEEPER_USAGE + b"\n",
            SSE_LATER_USAGE,
            False,
            id="later-deeper-array-in-unfinished-object",
        ),
        pytest.param(
            b'{"a":' + SSE_USAGE + b',"b":{"nested":' + SSE_LATER_USAGE + b"}}",
            SSE_LATER_USAGE,
            False,
            id="later-deeper-object",
        ),
        pytest.param(
            _ROUND33_UNFINISHED + SSE_TEXT_REFUSAL + _ROUND31_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="extension-after-refusal-and-unfinished-wrapper",
        ),
        pytest.param(
            b'{"r":[[' + SSE_LATER_USAGE + b"]]}\n" + SSE_TEXT_REFUSAL + _ROUND31_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="extension-after-refusal-and-complete-wrapper",
        ),
        pytest.param(_ROUND33_QUOTED_EXTENSION, None, False, id="leading-quoted-field"),
        pytest.param(_ROUND33_ARRAY_EXTENSION, None, False, id="leading-array-field"),
        pytest.param(SSE_USAGE + b": ignored\n", None, False, id="leading-usage-object-field"),
        pytest.param(
            _ROUND33_ARRAY_PREFIX + _ROUND33_QUOTED_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="quoted-field-in-unfinished-array",
        ),
        pytest.param(
            _ROUND33_ARRAY_PREFIX + _ROUND33_QUOTED_EXTENSION + _ROUND31_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="quoted-field-before-second-extension",
        ),
        pytest.param(
            b"[" + _ROUND33_ARRAY_PREFIX[:-2] + b"],]\n" + _ROUND33_QUOTED_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="quoted-field-after-malformed-array",
        ),
        pytest.param(
            _ROUND33_OBJECT_PREFIX + _ROUND33_QUOTED_EXTENSION,
            SSE_LATER_USAGE,
            False,
            id="quoted-field-in-unfinished-object",
        ),
        pytest.param(
            _ROUND33_OBJECT_PREFIX + _ROUND33_ARRAY_EXTENSION + b'"tail":' + SSE_USAGE + b"\n",
            SSE_LATER_USAGE,
            False,
            id="array-field-before-another-json-looking-line",
        ),
        *[
            pytest.param(
                scalar + b"\n" + _ROUND31_EXTENSION, None, False, id=f"{name}-before-extension"
            )
            for name, scalar in [
                ("zero", b"0"),
                ("decimal", b"-1.5"),
                ("boolean", b"true"),
                ("null", b"null"),
                ("string", b'"label"'),
            ]
        ],
        pytest.param(b"0\n" + _ROUND33_BRACKET_EXTENSION, None, False, id="scalar-bracket-field"),
        pytest.param(
            b"0\n" + _ROUND33_BRACKET_EXTENSION + SSE_TEXT_REFUSAL,
            None,
            True,
            id="scalar-bracket-field-before-refusal",
        ),
        pytest.param(
            b"0\n" + _ROUND33_BRACKET_EXTENSION + _ROUND33_LOW_EVENT,
            SSE_LATER_USAGE,
            False,
            id="scalar-bracket-field-before-usage",
        ),
        *[
            pytest.param(
                unfinished + b"\n" + _ROUND33_LOW_EVENT,
                SSE_LATER_USAGE,
                False,
                id=f"sse-after-usage-free-{name}",
            )
            for name, unfinished in [
                ("open-array", b'{"r":[{"result":40}'),
                ("closed-array", b'{"r":[{"result":40}]'),
                ("nested-array-member", b'{"r":[{"entry":[[{"result":40}]]}'),
                ("inner-wrapper", b'{"r":{"entry":[{"result":40}]}'),
                ("two-array-members", b'{"r":[{"result":100},{"result":40}'),
                ("two-object-members", b'{"a":{"result":100},"b":{"result":40}'),
                ("deeper-member", b'{"r":[{"result":100},{"nested":[{"result":40}]}]'),
            ]
        ],
    ],
)
def test_round33_429_regression(tmp_path, reset, body, payload, complete_refusal):
    _assert_round33_429(tmp_path, body, reset, payload, complete_refusal=complete_refusal)


def _assert_round33_429(tmp_path, body, reset, payload, *, complete_refusal=False, typed=False):
    chunks = [body[index : index + 7] for index in range(0, len(body), 7)]
    status = "transport_error" if reset and not complete_refusal else 429
    usage = json.loads(payload)["usage"] if payload else None
    if payload is None:
        cost = CHEAP_HOLD if status == "transport_error" else 0.0
    else:
        cost = 0.000003 if payload == SSE_LATER_USAGE else 0.000021
    _assert_429_settlement(
        tmp_path / "budget.jsonl", chunks, reset, status, usage, cost, typed=typed
    )


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,typed,payload",
    [
        pytest.param(
            b'{"r":[' + SSE_USAGE + b"," + SSE_LATER_USAGE + b"]}\n",
            False,
            SSE_LATER_USAGE,
            id="equal-depth",
        ),
        pytest.param(
            SSE_LATER_USAGE[:-1] + b',"r":[' + SSE_USAGE + b"]}\n",
            False,
            SSE_LATER_USAGE,
            id="direct-usage",
        ),
        pytest.param(
            b"[" + SSE_USAGE + b',\n{\n"child":' + SSE_LATER_USAGE + b"\n}\n",
            False,
            SSE_LATER_USAGE,
            id="member-of-closed-multiline-object",
        ),
        pytest.param(
            _ROUND33_UNFINISHED + SSE_TEXT_REFUSAL, False, SSE_LATER_USAGE, id="raw-before-refusal"
        ),
        pytest.param(
            _ROUND33_UNFINISHED + _ROUND31_EXTENSION + SSE_TEXT_REFUSAL,
            False,
            SSE_LATER_USAGE,
            id="raw-before-extension-and-refusal",
        ),
        pytest.param(
            b"event: error\n" + _ROUND33_QUOTED_EXTENSION, False, None, id="standard-field"
        ),
        pytest.param(_ROUND33_QUOTED_EXTENSION, True, None, id="typed-extension"),
        pytest.param(
            _ROUND33_ARRAY_PREFIX + _ROUND31_EXTENSION,
            False,
            SSE_LATER_USAGE,
            id="ordinary-field-in-unfinished-array",
        ),
        pytest.param(
            b'{"r":[{"result":40}]}\n' + _ROUND33_LOW_EVENT,
            False,
            SSE_LATER_USAGE,
            id="sse-after-finished-wrapper",
        ),
        *[
            pytest.param(
                _ROUND33_LOW_EVENT + extension + _round33_event(SSE_USAGE),
                typed,
                SSE_USAGE,
                id=f"newest-sse-{ext_name}-{media_type}",
            )
            for extension, ext_name in [(b"", "adjacent"), (_ROUND31_EXTENSION, "extension")]
            for typed, media_type in [(False, "untyped"), (True, "typed")]
        ],
    ],
)
def test_round33_429_controls(tmp_path, reset, body, typed, payload):
    _assert_round33_429(tmp_path, body, reset, payload, typed=typed)


_ROUND35_COMMA_BRACKETS = b"[trace,west]: " + SSE_USAGE + b"\n"
_ROUND35_COMMA_QUOTED = b"'trace,west': " + SSE_USAGE + b"\n"
_ROUND35_CONSECUTIVE_BRACKETS = b"[1][2]: " + SSE_USAGE + b"\n"
_ROUND35_ARRAY_BEFORE_SSE = b'{"r":[null,\n' + _ROUND35_COMMA_BRACKETS + _ROUND33_LOW_EVENT


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,payload",
    [
        pytest.param(_ROUND35_COMMA_BRACKETS, None, id="comma-brackets-alone"),
        pytest.param(
            _ROUND33_ARRAY_PREFIX + _ROUND35_COMMA_BRACKETS,
            SSE_LATER_USAGE,
            id="comma-brackets-in-array",
        ),
        pytest.param(_ROUND35_ARRAY_BEFORE_SSE, SSE_LATER_USAGE, id="comma-brackets-before-sse"),
        pytest.param(_ROUND35_COMMA_QUOTED, None, id="comma-quoted-alone"),
        pytest.param(
            _ROUND33_ARRAY_PREFIX + _ROUND35_COMMA_QUOTED,
            SSE_LATER_USAGE,
            id="comma-quoted-in-array",
        ),
        pytest.param(_ROUND35_CONSECUTIVE_BRACKETS, None, id="consecutive-brackets-alone"),
        pytest.param(
            b'"ready"\n' + _ROUND35_CONSECUTIVE_BRACKETS,
            None,
            id="consecutive-brackets-after-scalar",
        ),
        pytest.param(
            SSE_LATER_USAGE + b"\n" + _ROUND35_CONSECUTIVE_BRACKETS,
            SSE_LATER_USAGE,
            id="consecutive-brackets-after-usage",
        ),
    ],
)
def test_round35_429_regression(tmp_path, reset, body, payload):
    _assert_round33_429(tmp_path, body, reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,typed,payload",
    [
        pytest.param(
            _ROUND33_ARRAY_PREFIX + b"[trace]: " + SSE_USAGE + b"\n",
            False,
            SSE_LATER_USAGE,
            id="plain-brackets-in-array",
        ),
        pytest.param(b"'trace': " + SSE_USAGE + b"\n", False, None, id="plain-quoted-alone"),
        pytest.param(_ROUND35_ARRAY_BEFORE_SSE, True, SSE_LATER_USAGE, id="typed-sse-after-array"),
        *[
            pytest.param(
                _round33_event(SSE_USAGE) + field + _ROUND33_LOW_EVENT,
                typed,
                SSE_LATER_USAGE,
                id=f"newest-sse-{name}-{media_type}",
            )
            for field, name in [
                (b"", "adjacent"),
                (_ROUND35_COMMA_BRACKETS, "comma-brackets"),
                (_ROUND35_COMMA_QUOTED, "comma-quoted"),
                (_ROUND35_CONSECUTIVE_BRACKETS, "consecutive-brackets"),
            ]
            for typed, media_type in [(False, "untyped"), (True, "typed")]
        ],
    ],
)
def test_round35_429_controls(tmp_path, reset, body, typed, payload):
    _assert_round33_429(tmp_path, body, reset, payload, typed=typed)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(b"[trace[west]]", id="nested-brackets"),
        pytest.param(b"[trace] [west]", id="spaced-textual-brackets"),
        pytest.param(b"[:west]", id="leading-colon"),
        pytest.param(b"[trace, west:zone]", id="comma-before-colon"),
    ],
)
@pytest.mark.parametrize(
    "prefix,suffix,payload",
    [
        pytest.param(b"", b"", None, id="field-only"),
        pytest.param(SSE_LATER_USAGE + b"\n", b"", SSE_LATER_USAGE, id="after-raw-usage"),
        pytest.param(b"[" + SSE_LATER_USAGE + b",\n", b"", SSE_LATER_USAGE, id="unfinished-array"),
        pytest.param(b"[null,\n", _ROUND33_LOW_EVENT, SSE_LATER_USAGE, id="before-sse"),
    ],
)
def test_round36_429_bracketed_vendor_fields(tmp_path, reset, name, prefix, suffix, payload):
    body = prefix + name + b": " + SSE_USAGE + b"\n" + suffix
    _assert_round33_429(tmp_path, body, reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("gap", [b" ", b"\t"], ids=["space", "tab"])
@pytest.mark.parametrize(
    "prefix,suffix",
    [
        pytest.param(b"[" + SSE_LATER_USAGE + b",\n", b"", id="unfinished-array"),
        pytest.param(b"[null,\n", _ROUND33_LOW_EVENT, id="before-sse"),
    ],
)
def test_round36_429_spaced_numeric_vendor_field(tmp_path, reset, gap, prefix, suffix):
    body = prefix + b"[1]" + gap + b"[2]: " + SSE_USAGE + b"\n" + suffix
    _assert_round33_429(tmp_path, body, reset, SSE_LATER_USAGE)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,payload",
    [
        pytest.param(b"[1] [2]: " + SSE_USAGE + b"\n", None, id="spaced-numeric-field-only"),
        pytest.param(
            SSE_LATER_USAGE + b"\n[1] [2]: " + SSE_USAGE + b"\n",
            SSE_LATER_USAGE,
            id="spaced-numeric-field-after-raw-usage",
        ),
        pytest.param(b"[1] [[" + SSE_LATER_USAGE + b"]]\n", SSE_LATER_USAGE, id="raw-arrays"),
        pytest.param(
            b"[" + SSE_LATER_USAGE + b"] [2]: " + SSE_USAGE + b"\n",
            SSE_LATER_USAGE,
            id="raw-array-before-bracket-field",
        ),
        *[
            pytest.param(
                b"[" + SSE_LATER_USAGE + b",\n" + name + b": " + SSE_USAGE + b"\n",
                SSE_LATER_USAGE,
                id=label,
            )
            for name, label in [
                (b"[trace]", "plain-bracket"),
                (b"[1][2]", "adjacent-brackets"),
                (b"[1]\n[2]", "brackets-on-separate-lines"),
                (b"[trace:west]", "simple-internal-colon"),
                (b"[trace:west, zone]", "colon-before-comma"),
                (b'["trace:west"]', "quoted-internal-colon"),
            ]
        ],
    ],
)
def test_round36_429_raw_controls(tmp_path, reset, body, payload):
    _assert_round33_429(tmp_path, body, reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("typed", [False, True], ids=["untyped", "typed"])
@pytest.mark.parametrize(
    "field", [b"", b"[trace[west]]: " + SSE_USAGE + b"\n"], ids=["adjacent", "field"]
)
@pytest.mark.parametrize(
    "first,last",
    [(SSE_USAGE, SSE_LATER_USAGE), (SSE_LATER_USAGE, SSE_USAGE)],
    ids=["lower-last", "higher-last"],
)
def test_round36_429_newest_sse_usage(tmp_path, reset, typed, field, first, last):
    body = b"event: message\n" + _round33_event(first) + field + _round33_event(last)
    _assert_round33_429(tmp_path, body, reset, last, typed=typed)


_ROUND37_USAGE_BRACKET = b"[" + SSE_LATER_USAGE + b"]"
_ROUND37_NAME_POSITIONS = [
    pytest.param(b"", b"", None, id="field-only"),
    pytest.param(SSE_LATER_USAGE + b"\n", b"", SSE_LATER_USAGE, id="after-raw-usage"),
    pytest.param(_ROUND33_ARRAY_PREFIX, b"", SSE_LATER_USAGE, id="unfinished-array"),
    pytest.param(b"[null,\n", _ROUND33_LOW_EVENT, SSE_LATER_USAGE, id="before-sse"),
]
_ROUND37_BROKEN_MIDDLE = [
    pytest.param(b"[trace] " + _ROUND37_USAGE_BRACKET + b" [west]", id="spaced"),
    pytest.param(b"[trace]\t" + _ROUND37_USAGE_BRACKET + b"\t[west]", id="tabbed"),
    pytest.param(b"[trace]" + _ROUND37_USAGE_BRACKET + b" [west]", id="first-two-touching"),
    pytest.param(b"[trace,west] " + _ROUND37_USAGE_BRACKET + b" [west]", id="comma-then-usage"),
]
_ROUND37_QUOTED_NAMES = [
    pytest.param(b'[trace["west"],zone]', id="quoted-segment"),
    pytest.param(b'["trace west",zone]', id="quoted-space"),
]
_ROUND37_RECOGNIZED_NAMES = [
    pytest.param(b"[trace]" + _ROUND37_USAGE_BRACKET + b"[west]", id="three-touching"),
    pytest.param(b"[trace] [1] [west]", id="middle-number"),
    pytest.param(b"[trace] " + _ROUND37_USAGE_BRACKET, id="usage-bracket-last"),
    pytest.param(b"[trace[west],zone]", id="nested-without-quotes"),
    pytest.param(b'[[ "west" ],"zone"]', id="json-shaped"),
]
_ROUND37_PLACEHOLDERS = [
    pytest.param(b'[{"usage":null}] ', id="closed-null"),
    pytest.param(b'[{"usage":{}}] ', id="closed-empty"),
    pytest.param(b'[{"usage":null},\n', id="open-null"),
    pytest.param(b'{"outer":{"a":{"usage":null},\n', id="nested-null"),
    pytest.param(b'[{"usage":{}},\n', id="open-empty"),
    pytest.param(b'{"outer":{"a":{"usage":{}},\n', id="nested-empty"),
]
_ROUND37_NOTE_PREFIXES = [
    pytest.param(b'[{"note":null}] ', id="closed"),
    pytest.param(b'[{"note":null},\n', id="open"),
    pytest.param(b'{"outer":{"a":{"note":null},\n', id="nested"),
]


def _round37_body(prefix: bytes, name: bytes, suffix: bytes) -> bytes:
    return prefix + name + b": " + SSE_USAGE + b"\n" + suffix


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("name", _ROUND37_BROKEN_MIDDLE)
@pytest.mark.parametrize("prefix,suffix,payload", _ROUND37_NAME_POSITIONS)
def test_round37_429_usage_shaped_middle_bracket(tmp_path, reset, name, prefix, suffix, payload):
    _assert_round33_429(tmp_path, _round37_body(prefix, name, suffix), reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("name", _ROUND37_QUOTED_NAMES)
@pytest.mark.parametrize("prefix,suffix,payload", _ROUND37_NAME_POSITIONS)
def test_round37_429_quoted_bracket_name(tmp_path, reset, name, prefix, suffix, payload):
    _assert_round33_429(tmp_path, _round37_body(prefix, name, suffix), reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("prefix", _ROUND37_PLACEHOLDERS)
def test_round37_429_empty_usage_placeholder(tmp_path, reset, prefix):
    body = _round37_body(prefix, b"[west]", _ROUND33_LOW_EVENT)
    _assert_round33_429(tmp_path, body, reset, SSE_LATER_USAGE)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("name", _ROUND37_RECOGNIZED_NAMES)
@pytest.mark.parametrize("prefix,suffix,payload", _ROUND37_NAME_POSITIONS)
def test_round37_429_recognized_bracket_names(tmp_path, reset, name, prefix, suffix, payload):
    _assert_round33_429(tmp_path, _round37_body(prefix, name, suffix), reset, payload)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "suffix",
    [b"", _round33_event(SSE_USAGE)],
    ids=["field", "later-higher-sse"],
)
def test_round37_429_raw_usage_array_before_field(tmp_path, reset, suffix):
    body = _round37_body(b"[" + SSE_LATER_USAGE + b"] ", b"[west]", suffix)
    _assert_round33_429(tmp_path, body, reset, SSE_LATER_USAGE)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("prefix", _ROUND37_NOTE_PREFIXES)
def test_round37_429_note_placeholder_allows_sse(tmp_path, reset, prefix):
    body = _round37_body(prefix, b"[west]", _ROUND33_LOW_EVENT)
    _assert_round33_429(tmp_path, body, reset, SSE_LATER_USAGE)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("prefix", _ROUND37_PLACEHOLDERS)
def test_round37_429_typed_sse_after_usage_placeholder(tmp_path, reset, prefix):
    body = _round37_body(prefix, b"[west]", _ROUND33_LOW_EVENT)
    _assert_round33_429(tmp_path, body, reset, SSE_LATER_USAGE, typed=True)


@pytest.mark.parametrize(
    "body,reset,known,cost",
    [
        (b': {"usage":{"prompt_tokens":100,"completion_tokens":50}}\n\n' + REFUSAL, False, True, 0),
        (
            b'data: {"nested":{"usage":{"prompt_tokens":100,"completion_tokens":50}}',
            True,
            False,
            CHEAP_HOLD,
        ),
        (
            b'data: {"usage":{"prompt_tokens":100,"completion_tokens":50}}\n',
            True,
            False,
            CHEAP_HOLD,
        ),
        (b"event: error\ndata\n\ndata: [DONE]\n\n", True, False, CHEAP_HOLD),
        (b"event: error\ndata:\n\ndata: [DONE]\n\n", True, False, CHEAP_HOLD),
    ],
    ids=["comment", "unfinished-json", "unfinished-event", "empty-bare-data", "empty-colon-data"],
)
def test_sse_only_prices_complete_data_events(tmp_path, body, reset, known, cost):
    attempt = _run_meter(tmp_path / "budget.jsonl", _sse_429([body], reset), reset=reset)
    assert attempt["usage"] is None
    assert attempt["cost_known"] is known
    assert attempt["cost_usd"] == pytest.approx(cost)


def _completion(usage):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"role": "assistant", "content": "text"}}],
            "usage": usage,
        },
    )


def test_huge_whole_token_count_is_priced_and_ticks_still_win(tmp_path):
    path = tmp_path / "budget.jsonl"
    usage = {"prompt_tokens": 10**309, "completion_tokens": 0, "cost_in_usd_ticks": 1}
    attempt = _run_meter(path, _completion(usage), host="api.x.ai")
    assert attempt["ok"] is True
    assert attempt["cost_known"] is True
    assert attempt["cost_basis"] == "xai_reported_usd_ticks"
    assert attempt["cost_usd"] == pytest.approx(1e-10, rel=1e-14, abs=0)
    assert attempt["usage"] == usage
    assert not Budget(path, 1).halted

    halt_path = tmp_path / "halt.jsonl"
    plain = {"prompt_tokens": 10**309, "completion_tokens": 0}
    response = _completion(plain)
    spec = {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}
    budget = Budget(halt_path, 1)
    meter = MeteredTransport(
        httpx.MockTransport(lambda _: response), budget, {"cheap.test": spec}
    )

    async def run():
        async with httpx.AsyncClient(transport=meter) as client:
            return await client.post(
                "https://cheap.test/v1/chat/completions",
                json={"model": spec["model"], "messages": MESSAGES, "max_tokens": 256},
            )

    with pytest.raises(ValueError, match="exceeded its reservation"):
        asyncio.run(run())
    halted = meter.calls[0]
    assert halted["ok"] is True
    assert halted["cost_known"] is True
    assert halted["cost_basis"] == "uncached_input_upper_bound"
    assert halted["cost_usd"] == 7.5e301
    assert halted["usage"] == plain
    assert halted["reserved_usd"] == CHEAP_HOLD
    assert budget.halted
    assert Budget(halt_path, 1).halted


def test_cap_uses_same_sum_as_replayed_journal(tmp_path):
    path = tmp_path / "budget.jsonl"
    budget = Budget(path, 1)
    tiny_hold = 2**-54
    budget.reserve(0.75, {})
    budget.reserve(tiny_hold, {})
    with pytest.raises(ValueError, match="exhausted"):
        budget.reserve(0.25 + 2**-53, {})
    # The journal's decimal spelling of tiny_hold puts the total just above the midpoint.
    expected = float(Decimal("0.75") + Decimal(str(tiny_hold)))
    assert Budget(path, 1).charged == budget.charged == expected


def test_run_cap_accepts_exact_total_with_prior_spend(tmp_path):
    path = tmp_path / "budget.jsonl"
    budget = Budget(path, 2.5)
    budget.settle(budget.reserve(2, {}), 2, {})
    pilot = Budget(path, 2.5, run_limit=0.10)
    pilot.settle(pilot.reserve(0.06, {}), 0.06, {})
    pilot.reserve(0.04, {})
    assert Budget(path, 2.5).charged == pilot.charged == 2.10


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
def test_cap_accepts_exact_cent_sum(tmp_path, per_run):
    path = tmp_path / "budget.jsonl"
    limit = 1 if per_run else 0.30
    if per_run:
        prior = Budget(path, limit)
        prior.settle(prior.reserve(0.50, {}), 0.50, {})
    budget = Budget(path, limit, run_limit=0.30 if per_run else None)
    budget.settle(budget.reserve(0.10, {}), 0.10, {})

    exhausted = "Pilot budget exhausted" if per_run else "Live budget exhausted"
    with pytest.raises(ValueError, match=exhausted):
        budget.reserve(math.nextafter(0.20, math.inf), {})
    budget.reserve(0.20, {})
    assert Budget(path, limit).charged == budget.charged
    assert budget.charged == pytest.approx(0.80 if per_run else 0.30)


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
def test_cap_rejects_overage_rounded_to_limit(tmp_path, per_run):
    path = tmp_path / "budget.jsonl"
    limit = 1 if per_run else 0.50
    prior_entries = {}
    if per_run:
        prior = Budget(path, limit)
        prior_id = prior.reserve(0.125, {})
        prior.settle(prior_id, 0.125, {})
        prior_entries[prior_id] = 0.125
    budget = Budget(path, limit, run_limit=0.50 if per_run else None)
    current_id = budget.reserve(0.25, {})
    budget.settle(current_id, 0.25, {})

    exhausted = "Pilot budget exhausted" if per_run else "Live budget exhausted"
    with pytest.raises(ValueError, match=exhausted):
        budget.reserve(math.nextafter(0.25, math.inf), {})

    reopened = Budget(path, limit)
    assert budget.entries == reopened.entries == {**prior_entries, current_id: 0.25}
    assert budget.charged == reopened.charged == (0.375 if per_run else 0.25)


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
@pytest.mark.parametrize("settled", [False, True], ids=["open-hold", "settled"])
def test_cap_rejects_decimal_overage_rounded_below_limit(tmp_path, per_run, settled):
    path = tmp_path / "budget.jsonl"
    limit = 1 if per_run else 0.17
    prior_entries = {}
    if per_run:
        prior = Budget(path, limit)
        prior_id = prior.reserve(0.125, {})
        prior.settle(prior_id, 0.125, {})
        prior_entries[prior_id] = 0.125
    budget = Budget(path, limit, run_limit=0.17 if per_run else None)
    current_id = budget.reserve(0.15, {})
    if settled:
        budget.settle(current_id, 0.15, {})

    exhausted = "Pilot budget exhausted" if per_run else "Live budget exhausted"
    first_over = math.nextafter(0.02, math.inf)
    journal = path.read_bytes()
    for overage in (first_over, math.nextafter(first_over, math.inf)):
        with pytest.raises(ValueError, match=exhausted):
            budget.reserve(overage, {})
    assert path.read_bytes() == journal
    assert budget.entries == {**prior_entries, current_id: 0.15}
    assert budget.charged == (0.275 if per_run else 0.15)
    if settled:
        reopened = Budget(path, limit)
        assert reopened.entries == budget.entries
        assert reopened.charged == budget.charged

    budget.reserve(0.02, {})
    reopened = Budget(path, limit)
    assert reopened.entries == budget.entries
    assert reopened.charged == budget.charged


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
@pytest.mark.parametrize(
    "max_tokens,cap,admitted",
    [(4, 0.0000886875, True), (257, 0.00017217749999999998, False)],
    ids=["exact-cap", "over-cap"],
)
def test_metered_reservation_obeys_decimal_cap(tmp_path, per_run, max_tokens, cap, admitted):
    path = tmp_path / "budget.jsonl"
    global_limit = 1 if per_run else cap
    if per_run:
        prior = Budget(path, global_limit)
        prior.settle(prior.reserve(0.125, {}), 0.125, {})
    budget = Budget(path, global_limit, run_limit=cap if per_run else None)
    before = path.read_bytes() if path.exists() else b""
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(503, content=b"{}")

    spec = {"tier": "cheap", "model": "cheap-v1", **CHEAP_PRICES}
    meter = MeteredTransport(httpx.MockTransport(upstream), budget, {"cheap.test": spec})
    request = httpx.Request(
        "POST",
        "https://cheap.test/v1/chat/completions",
        json={"model": spec["model"], "messages": MESSAGES, "max_tokens": max_tokens},
    )
    if admitted:
        response = asyncio.run(meter.handle_async_request(request))
        assert response.status_code == 503
        assert len(calls) == len(meter.calls) == 1
        attempt = meter.calls[0]
        assert attempt["cost_known"] is False
        assert attempt["reserved_usd"] == attempt["cost_usd"] == cap
        rows = [json.loads(row) for row in path.read_bytes()[len(before) :].splitlines()]
        assert [(row["event"], row["usd"]) for row in rows] == [("reserve", cap), ("settle", cap)]
        expected = 0.1250886875 if per_run else cap
    else:
        exhausted = "Pilot budget exhausted" if per_run else "Live budget exhausted"
        with pytest.raises(ValueError, match=exhausted):
            asyncio.run(meter.handle_async_request(request))
        assert calls == meter.calls == []
        if per_run:
            assert path.read_bytes() == before
        else:
            assert not path.exists()
        expected = 0.125 if per_run else 0

    reopened = Budget(path, global_limit)
    assert reopened.entries == budget.entries
    assert reopened.charged == budget.charged == expected


@pytest.mark.parametrize("per_run", [False, True], ids=["global", "per-run"])
@pytest.mark.parametrize(
    "max_tokens,prices,cached,first_cost,hold,exact_cap",
    [
        (5, CHEAP_PRICES, None, 0.00000105, 0.0000890175, 0.0000900675),
        (4, CHEAP_PRICES, None, 0.00000105, 0.0000886875, 0.0000897375),
        (
            4,
            {"input": 0.10, "cached_input": 0.05, "output": 0.40},
            1,
            0.00000135,
            0.00011825,
            0.0001196,
        ),
    ],
    ids=["five-tokens", "four-tokens", "four-tokens-cached"],
)
@pytest.mark.parametrize(
    "cap_direction,admitted",
    [(None, True), (math.inf, True), (0, False)],
    ids=["exact-cap", "higher-cap", "lower-cap"],
)
def test_metered_usage_allows_next_hold_at_decimal_cap(
    tmp_path,
    per_run,
    max_tokens,
    prices,
    cached,
    first_cost,
    hold,
    exact_cap,
    cap_direction,
    admitted,
):
    path = tmp_path / "budget.jsonl"
    cap = exact_cap if cap_direction is None else math.nextafter(exact_cap, cap_direction)
    global_limit = 1 if per_run else cap
    if per_run:
        prior = Budget(path, global_limit)
        prior.settle(prior.reserve(0.125, {}), 0.125, {})
    budget = Budget(path, global_limit, run_limit=cap if per_run else None)
    calls = []

    def upstream(request):
        calls.append(request)
        if len(calls) == 1:
            usage = {"prompt_tokens": 10, "completion_tokens": 1}
            if cached is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": cached}
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
                    "usage": usage,
                },
            )
        return httpx.Response(503, content=b"{}")

    spec = {"tier": "cheap", "model": "cheap-v1", **prices}
    meter = MeteredTransport(httpx.MockTransport(upstream), budget, {"cheap.test": spec})

    async def run():
        async with httpx.AsyncClient(transport=meter) as client:

            async def send():
                return await client.post(
                    "https://cheap.test/v1/chat/completions",
                    json={"model": spec["model"], "messages": MESSAGES, "max_tokens": max_tokens},
                )

            assert (await send()).status_code == 200
            if admitted:
                assert (await send()).status_code == 503
            else:
                before = path.read_bytes()
                exhausted = "Pilot budget exhausted" if per_run else "Live budget exhausted"
                with pytest.raises(ValueError, match=exhausted):
                    await send()
                assert path.read_bytes() == before

    asyncio.run(run())
    assert len(calls) == len(meter.calls) == (2 if admitted else 1)
    first = meter.calls[0]
    assert first["cost_known"] is True and first["cost_usd"] == first_cost
    assert first["reserved_usd"] == hold
    if admitted:
        second = meter.calls[1]
        assert second["cost_known"] is False
        assert second["cost_usd"] == second["reserved_usd"] == hold
    settlements = [
        row["usd"]
        for line in path.read_text().splitlines()
        if (row := json.loads(line, parse_float=Decimal))["event"] == "settle"
    ]
    run_settlements = [Decimal(str(first_cost))]
    if admitted:
        run_settlements.append(Decimal(str(hold)))
        assert sum(run_settlements) == Decimal(str(exact_cap))
    expected = ([Decimal("0.125")] if per_run else []) + run_settlements
    assert settlements == expected
    reopened = Budget(path, global_limit)
    assert reopened.entries == budget.entries
    assert reopened.charged == budget.charged == float(sum(settlements))


def test_sub_picodollar_reservation_overage_halts_live_and_replayed_budget(tmp_path):
    path = tmp_path / "budget.jsonl"
    budget = Budget(path, 1)
    ident = budget.reserve(1, {})
    cost = 1 + 5e-13
    with pytest.raises(ValueError, match="exceeded its reservation"):
        budget.settle(ident, cost, {})
    reopened = Budget(path, 1)
    assert reopened.charged == budget.charged == cost
    assert reopened.halted and budget.halted


@pytest.mark.parametrize("tokens", [{}, {"prompt_tokens": -1, "completion_tokens": 2.5}])
def test_openrouter_summary_keeps_known_cost_without_priceable_counts(tmp_path, tokens):
    attempt = _run_meter(
        tmp_path / "budget.jsonl", _completion({"cost": 0.000001, **tokens}), host="openrouter.ai"
    )
    assert attempt["cost_known"] is True
    summary = summarize_calls([attempt])
    assert summary["cost_usd"] == 0.000001
    assert summary["unknown_cost_requests"] == 0
    assert summary["known_prompt_tokens"] == summary["known_completion_tokens"] == 0
    assert summary["attempts_without_usage"] == 1
