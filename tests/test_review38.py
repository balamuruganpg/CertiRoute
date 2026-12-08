"""Round-38 regressions for placeholder usage and a following billable array."""

import pytest
from test_review8 import (
    CHEAP_HOLD,
    SSE_LATER_USAGE,
    SSE_USAGE,
    _assert_429_settlement,
    _round33_event,
)

from eval.live import _usage_placeholder

LOW_USAGE = {"prompt_tokens": 40, "completion_tokens": 0}
MID = b'{"usage":{"prompt_tokens":80,"completion_tokens":0}}'
MID_USAGE = {"prompt_tokens": 80, "completion_tokens": 0}
MID_COST = 0.000006
ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0}
ZERO_OBJECT = b'{"usage":{"prompt_tokens":0,"completion_tokens":0}}'
LOW_EVENT = _round33_event(SSE_LATER_USAGE)
MID_EVENT = _round33_event(MID)


def _chunks(body):
    return [body[index : index + 7] for index in range(0, len(body), 7)]


def _settle(tmp_path, body, reset, usage, cost, *, typed=False):
    status = "transport_error" if reset else 429
    if usage is None and reset:
        cost = CHEAP_HOLD
    _assert_429_settlement(
        tmp_path / "budget.jsonl", _chunks(body), reset, status, usage, cost, typed=typed
    )


def _usage_field(prefix, gap, tail):
    return prefix + gap + b"[" + SSE_LATER_USAGE + b"]" + gap + b"[west]: " + SSE_USAGE + tail


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "placeholder",
    [pytest.param(b'[{"usage":null}]', id="null"), pytest.param(b'[{"usage":{}}]', id="empty")],
)
@pytest.mark.parametrize("gap", [b" ", b"\t"], ids=["space", "tab"])
@pytest.mark.parametrize("with_sse", [False, True], ids=["array", "later-sse"])
def test_round38_placeholder_array_keeps_following_usage_array(
    tmp_path, reset, placeholder, gap, with_sse
):
    tail = b"\n" + (MID_EVENT if with_sse else b"")
    _settle(tmp_path, _usage_field(placeholder, gap, tail), reset, LOW_USAGE, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "placeholder",
    [pytest.param(b'[{"usage":null}]', id="null"), pytest.param(b'[{"usage":{}}]', id="empty")],
)
def test_round38_touching_placeholder_array_keeps_usage_array(tmp_path, reset, placeholder):
    body = placeholder + b"[" + SSE_LATER_USAGE + b"] [west]: " + SSE_USAGE + b"\n" + MID_EVENT
    _settle(tmp_path, body, reset, LOW_USAGE, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("label", [b"[null]", b"[trace]"], ids=["null-label", "trace"])
@pytest.mark.parametrize("with_sse", [False, True], ids=["field", "later-sse"])
def test_round38_plain_label_keeps_usage_bracket_in_the_name(tmp_path, reset, label, with_sse):
    tail = b"\n" + (MID_EVENT if with_sse else b"")
    usage = MID_USAGE if with_sse else None
    cost = MID_COST if with_sse else 0.0
    _settle(tmp_path, _usage_field(label, b" ", tail), reset, usage, cost)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param(b"[]", id="empty-array"),
        pytest.param(b"false", id="false"),
        pytest.param(b"0", id="zero"),
        pytest.param(b'""', id="empty-string"),
        pytest.param(b'{"prompt_tokens":40}', id="prompt-only"),
        pytest.param(b'{"prompt_tokens":0}', id="prompt-zero-only"),
        pytest.param(
            b'{"prompt_tokens":null,"completion_tokens":null}',
            id="null-tokens",
        ),
    ],
)
def test_round38_unpriceable_usage_lets_later_sse_charge(tmp_path, reset, value):
    body = b'[{"usage":' + value + b"}] [west]: " + SSE_USAGE + b"\n" + LOW_EVENT
    _settle(tmp_path, body, reset, LOW_USAGE, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize("value", [b"[]", b"false"], ids=["empty-array", "false"])
def test_round38_real_usage_after_unpriceable_value_still_prices(tmp_path, reset, value):
    body = b'[{"usage":' + value + b"}] " + SSE_LATER_USAGE + b"\n[west]: " + SSE_USAGE + MID_EVENT
    _settle(tmp_path, body, reset, LOW_USAGE, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
def test_round38_zero_token_object_after_placeholder_bounds(tmp_path, reset):
    body = b'[{"usage":null}] ' + ZERO_OBJECT + b"\n[west]: " + SSE_USAGE + MID_EVENT
    _settle(tmp_path, body, reset, ZERO_USAGE, 0.0)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
def test_round38_zero_token_array_bounds_before_later_sse(tmp_path, reset):
    body = b"[" + ZERO_OBJECT + b"] [west]: " + SSE_USAGE + b"\n" + LOW_EVENT
    _settle(tmp_path, body, reset, ZERO_USAGE, 0.0)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
def test_round38_unpriceable_array_then_usage_array(tmp_path, reset):
    body = _usage_field(b'[{"usage":[]}]', b" ", b"\n" + MID_EVENT)
    _settle(tmp_path, body, reset, LOW_USAGE, 0.000003)


@pytest.mark.parametrize("reset", [False, True], ids=["eof", "reset"])
@pytest.mark.parametrize(
    "body,typed,usage,cost",
    [
        pytest.param(
            b'[{"usage":null}] [' + SSE_LATER_USAGE + b"] [west]: " + SSE_USAGE + b"\n" + MID_EVENT,
            True,
            MID_USAGE,
            MID_COST,
            id="typed-glue-reads-sse",
        ),
        pytest.param(
            b'[{"usage":[]}] [west]: ' + SSE_USAGE + b"\n" + LOW_EVENT,
            True,
            LOW_USAGE,
            0.000003,
            id="typed-empty-list-reads-sse",
        ),
        pytest.param(
            b'[{"usage":null}]\n[' + SSE_LATER_USAGE + b"]\n[west]: " + SSE_USAGE + MID_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="newline-keeps-usage-array",
        ),
        pytest.param(
            b'[{"usage":null}] ' + SSE_LATER_USAGE + b"\n[west]: " + SSE_USAGE + MID_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="bare-object-after-placeholder",
        ),
        pytest.param(
            b"[" + SSE_LATER_USAGE + b"] [west]: " + SSE_USAGE + b"\n" + MID_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="leading-usage-array",
        ),
        pytest.param(
            b"[" + SSE_LATER_USAGE + b"][west]: " + SSE_USAGE + b"\n",
            False,
            None,
            0.0,
            id="touching-usage-array-is-a-field",
        ),
        pytest.param(
            b'[{"note":null}] [west]: ' + SSE_USAGE + b"\n" + LOW_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="note-placeholder",
        ),
        pytest.param(
            b'[{"usage":null}] [{"usage":{}}] [west]: ' + SSE_USAGE + b"\n" + LOW_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="second-placeholder",
        ),
        pytest.param(
            b'[{"usage":null}] [{"usage":{}}] [west]: ' + SSE_USAGE + b"\n",
            False,
            None,
            0.0,
            id="second-placeholder-without-sse",
        ),
        pytest.param(
            b'[{"usage":null}] [west]: ' + SSE_USAGE + b"\n" + LOW_EVENT,
            False,
            LOW_USAGE,
            0.000003,
            id="placeholder-then-field",
        ),
    ],
)
def test_round38_neighbors(tmp_path, reset, body, typed, usage, cost):
    _settle(tmp_path, body, reset, usage, cost, typed=typed)


@pytest.mark.parametrize(
    "value,placeholder",
    [
        (None, True),
        ({}, True),
        ([], True),
        (False, True),
        (0, True),
        ("", True),
        ({"prompt_tokens": 40}, True),
        ({"prompt_tokens": 0}, True),
        ({"prompt_tokens": None, "completion_tokens": None}, True),
        ({"prompt_tokens": 0, "completion_tokens": 0}, False),
        ({"prompt_tokens": 0, "completion_tokens": 0.0}, False),
        ({"prompt_tokens": 40, "completion_tokens": 0}, False),
        ({"cost": 0}, False),
        ({"cost": 0.000001}, False),
        ({"cost_in_usd_ticks": 1}, False),
    ],
)
def test_round38_placeholder_predicate(value, placeholder):
    assert _usage_placeholder(value) is placeholder
