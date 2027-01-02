"""Metered live study primitives. Secrets never enter the journal or report."""

import asyncio
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from codecs import BOM_UTF8, utf_8_decode
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any

import httpx

from certiroute.providers.openai_compat import (
    accepts_nonstream_completion,
    iter_json_document_spans,
    iter_json_documents,
    iter_json_objects,
    iter_sse_data_payloads,
    load_response_json,
)
from eval.decimal_amounts import (
    DecimalAmount,
    JSONFloat,
    exact_dollars,
    exceeds_cap,
    parse_json_int,
    total_as_float,
)
from eval.repeated import quantile
from eval.token_pricing import recorded_rate, token_dollars


def _whole_tokens(value: object) -> int | None:
    """Whole token counts, including JSON ``10.0``. Booleans and fractions stay unknown.

    Integers above the float maximum stay counts. Their dollar product is priced
    later and, when it overflows, stored as the largest finite dollar.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if not math.isfinite(value) or not value.is_integer() or value < 0 or value > 2**53:
        return None
    if isinstance(value, JSONFloat):
        exact = value.exact
        if exact.negative or exact.adjusted + 1 < len(exact.digits):
            return None
        count = int(exact.digits.ljust(exact.adjusted + 1, "0"))
        return count if count <= 2**53 else None
    return int(value)


def _settle_token_usage(
    usage: dict[str, Any], spec: dict[str, Any]
) -> tuple[float, str, dict[str, Any]] | None:
    """Price whole-number usage. A null cache count is the details-free upper bound.

    A cache count that is not a whole number, or is above the prompt, is not a
    split we can price. It still settles at the largest finite dollar when both
    the uncached and the fully cached readings overflow.
    """
    prompt = _whole_tokens(usage.get("prompt_tokens"))
    completion = _whole_tokens(usage.get("completion_tokens"))
    if prompt is None or completion is None:
        return None
    raw_details = usage.get("prompt_tokens_details", {})
    if raw_details is None:
        raw_details = {}
    if not isinstance(raw_details, dict):
        return None
    raw_cache = raw_details.get("cached_tokens")
    cached = _whole_tokens(raw_cache) if raw_cache is not None else 0
    if cached is not None and cached > prompt:
        cached = None
    rates = (spec["input"], spec.get("cached_input", spec["input"]), spec["output"])
    if any(isinstance(rate, float) and not math.isfinite(rate) for rate in rates):
        return None
    # Round only the final amount, as for the reservation.
    input_price, cached_price, output_price = map(recorded_rate, rates)
    basis = "uncached_input_upper_bound"
    output_product = completion * output_price
    if cached is None:
        # The cheapest cache split bounds every possible split from below.
        minimum_product = prompt * min(input_price, cached_price) + output_product
        if minimum_product <= int(sys.float_info.max) * 1_000_000:
            return None
        cost = sys.float_info.max
    else:
        if raw_cache is not None and "cached_input" in spec:
            basis = "actual_usage_times_recorded_cache_prices"
        product = (prompt - cached) * input_price + cached * cached_price + output_product
        try:
            cost = token_dollars(product, retain_exact=True)
        except OverflowError:
            return None
    stored = dict(usage)
    stored["prompt_tokens"] = prompt
    stored["completion_tokens"] = completion
    details = dict(raw_details)
    if raw_cache is not None and cached is not None:
        details["cached_tokens"] = cached
        stored["prompt_tokens_details"] = details
    else:
        details.pop("cached_tokens", None)
        if details:
            stored["prompt_tokens_details"] = details
        else:
            stored.pop("prompt_tokens_details", None)
    return cost, basis, stored


def charge_is_accounted(attempt: dict[str, Any]) -> bool:
    """True when the journal can explain the dollars held for this attempt.

    Interrupted attempts and rejected HTTP successes retain their reservation
    when there is no usage to price. An HTTP 429 with no priced usage is a
    known zero: the provider refused the request, so the hold is released.
    Other HTTP failures and successful completions with missing usage keep
    the reservation and stay unknown.
    """
    if attempt.get("cost_known"):
        return True
    status = attempt.get("status")
    reserved = attempt.get("reserved_usd")
    return (
        attempt.get("ok") is False
        and (status in ("timeout", "cancelled") or (type(status) is int and 200 <= status < 300))
        and attempt.get("usage") is None
        and reserved is not None
        and attempt.get("cost_usd") == reserved
    )


def reservation_usd(messages: object, max_tokens: int, prices: dict[str, Any]) -> float:
    """Conservative pre-call hold: UTF-8 message bytes plus 1024, times 1.10."""
    input_rate = prices["input"]
    output_rate = prices["output"]
    if not isinstance(input_rate, (int, float)) or not isinstance(output_rate, (int, float)):
        raise ValueError("Invalid reservation price")
    input_bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 1024
    if any(
        isinstance(rate, float) and not math.isfinite(rate) for rate in (input_rate, output_rate)
    ):
        return 1.10 * (input_bound * input_rate + max_tokens * output_rate) / 1e6
    # Retain the original decimal through admission and settlement.
    input_price = recorded_rate(input_rate)
    output_price = recorded_rate(output_rate)
    base = input_bound * input_price + max_tokens * output_price
    return exact_dollars(Fraction("1.10") * base / 1_000_000)


def _parse_metered_float(token: str) -> float:
    # The JSON token is finite even if its closest float overflows.
    return JSONFloat(token, saturate=True)


_parse_metered_int = partial(parse_json_int, saturate=True)
_metered_decoder = partial(
    json.JSONDecoder, parse_float=_parse_metered_float, parse_int=_parse_metered_int
)
_load_metered_json = partial(
    load_response_json, parse_float=_parse_metered_float, parse_int=_parse_metered_int
)
_metered_documents = partial(
    iter_json_documents, parse_float=_parse_metered_float, parse_int=_parse_metered_int
)
_metered_document_spans = partial(
    iter_json_document_spans, parse_float=_parse_metered_float, parse_int=_parse_metered_int
)


def _reported_dollars(value: object) -> float | None:
    """Finite, non-negative provider dollars.

    A positive number that overflows to float is billed at the largest finite dollar.
    Booleans, negatives, NaN, and infinities are not charges.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0:
        return None
    if isinstance(value, int):
        if value.bit_length() > sys.float_info.max_exp:
            return sys.float_info.max
        value = JSONFloat(str(value))
    if isinstance(value, JSONFloat):
        if value.overflowed:
            return sys.float_info.max
        # Keep the original decimal for settlement when the float view is in range.
        return None if value.exact.negative else value
    return value if math.isfinite(value) else None


def _xai_reported_dollars(ticks: object) -> float | None:
    if type(ticks) is int and 0 <= ticks <= 10**15:
        return ticks / 1e10
    return None


def _apply_usage_price(
    event: dict[str, Any],
    payload: dict[str, Any],
    spec: dict[str, Any],
    host: str | None,
) -> None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return
    priced = _settle_token_usage(usage, spec)
    if priced is not None:
        cost, basis, stored_usage = priced
        event.update(
            cost_usd=cost,
            cost_known=True,
            cost_basis=basis,
            usage=stored_usage,
            returned_model=payload.get("model"),
        )
    if host == "openrouter.ai":
        billed = _reported_dollars(usage.get("cost"))
        if billed is not None:
            event.update(
                cost_usd=billed,
                cost_known=True,
                cost_basis="provider_reported",
            )
            if event["usage"] is None:
                event["usage"] = dict(usage)
    if host == "api.x.ai":
        ticks = usage.get("cost_in_usd_ticks")
        billed = _xai_reported_dollars(ticks)
        if billed is not None:
            event.update(cost_usd=billed, cost_known=True, cost_basis="xai_reported_usd_ticks")
            if event["usage"] is None:
                event["cost_in_usd_ticks"] = ticks


def _price_embedded_usage(
    event: dict[str, Any],
    documents: list[object],
    spec: dict[str, Any],
    host: str | None,
    *,
    nested: bool = False,
) -> None:
    """Price usage from complete JSON values. HTTP 429 may nest that usage in a wrapper."""
    for value in reversed(documents):
        for payload in iter_json_objects(value, nested=nested):
            if isinstance(payload.get("usage"), dict):
                _apply_usage_price(event, payload, spec, host)
                if event.get("cost_known"):
                    return


def _record_sse_response(
    event: dict[str, Any],
    received: bytearray,
    spec: dict[str, Any],
    host: str | None,
    *,
    nested: bool = False,
    allow_eof: bool = False,
) -> bool:
    documents: list[object] = []
    has_data = False
    complete = False
    for data in iter_sse_data_payloads(received, allow_eof=allow_eof):
        # Field value after the one optional colon space. Only an exact [DONE] completes it.
        if data == b"[DONE]":
            complete = has_data
            continue
        try:
            text = data.decode("utf-8")
            has_data = has_data or bool(text)
            documents.append(_load_metered_json(text))
        except (ValueError, RecursionError):
            continue
    _price_embedded_usage(event, documents, spec, host, nested=nested)
    return complete


def _has_json_scalar_sequence(line: bytes | bytearray, *, json_follows: bool) -> bool:
    """Recognize leading scalars separated by spaces before a JSON document."""
    decoder = _metered_decoder()
    text = line.decode("utf-8").rstrip(" \t")
    separator = re.compile(r"[ \t]+")
    index = scalars = 0
    has_structure = False
    while index < len(text):
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            fragment = text[index:]
            if scalars and fragment.startswith("[") and _closed_bracket_label_end(fragment) is None:
                # An open array can still contain a complete structured document.
                return any(isinstance(item, (dict, list)) for item in _metered_documents(fragment))
            return False
        _load_metered_json(text[index:end])
        if isinstance(value, (dict, list)):
            has_structure = True
        else:
            scalars += 1
        if end == len(text):
            return has_structure or (scalars >= 2 and json_follows)
        gap = separator.match(text, end)
        if gap is None:
            return False
        index = gap.end()
    return False


def _closed_bracket_label_end(
    text: str,
    *,
    start: int = 0,
    plain: bool = False,
    allow_unterminated_string: bool = False,
    quoted_segment: bool = False,
) -> int | None:
    """Find the matching bracket, skipping quoted strings or requiring plain text.

    A plain name may still contain a double-quoted segment. Braces and line
    breaks outside that segment keep the name from being treated as a label.
    """
    quoted = r'"(?:[^"\\]|\\.)*"'
    if plain and quoted_segment:
        quoted = r'"(?:[^"\\\r\n]|\\[^\r\n])*"'
        pattern = quoted + r'|"|[\[\]{}\r\n]'
    elif plain:
        pattern = r'[\[\]{}"\r\n]'
    else:
        if allow_unterminated_string:
            quoted += "?"
        pattern = r"\[|\]|" + quoted
    tokens = re.compile(pattern)
    depth = 0
    for token in tokens.finditer(text, start):
        if token[0] == "[":
            depth += 1
        elif token[0] == "]":
            depth -= 1
            if depth == 0:
                return token.end()
        elif plain and not (quoted_segment and len(token[0]) > 1):
            return None
    return None


_OPEN_BRACKET_LABEL = re.compile(
    r"\[[ \t]*(?:[+-][ \t]*)?(?:[0-9]*[ \t]*\.[\w.-]*|"
    r"[0-9]+(?:[-_][\w.-]+|[^\W\d_][\w.-]*)?)"
    r"(?:[ \t]+[\w.-]+)*[ \t]*(?=:|[\r\n]|\Z)"
)
# A colon before any JSON member syntax can mark an extension field.
_SSE_EXTENSION_FIELD = re.compile(
    r'(?:\[[^\[\]{},"\r\n:]+\]?'
    r"|'(?:[^'\\\r\n]|\\[^\r\n])*'[ \t]*"
    r'|[^\[\]{},"\r\n:]+):'
)
_SSE_BRACKET_CONTINUATION = re.compile(r"[ \t]*(?=\[)")
_SSE_LINE_START = re.compile(r"[\r\n]+[ \t]*")


def _json_field_colon(text: str, start: int, end: int) -> int | None:
    """Find a separator after a JSON-shaped name on the same line."""
    colon = re.compile(r"[ \t]*:").match(text, end)
    if colon and "\n" not in text[start:end] and "\r" not in text[start:end]:
        return colon.end() - 1
    return None


def _sse_extension_colon(
    text: str, index: int, decoder: json.JSONDecoder, spec: dict[str, Any]
) -> int | None:
    if field := _SSE_EXTENSION_FIELD.match(text, index):
        return field.end() - 1
    first = text[index : index + 1]
    if first not in ('"', "[", "{"):
        return None
    end = index
    only_placeholders = True
    while True:
        document = None
        bracket_at = end
        if text.startswith("[", end):
            label_end = _closed_bracket_label_end(text, start=end, plain=True)
            if label_end is None:
                try:
                    document, label_end = decoder.raw_decode(text, end)
                except json.JSONDecodeError:
                    # A quoted segment in an otherwise non-JSON name is still a field.
                    label_end = _closed_bracket_label_end(
                        text, start=end, plain=True, quoted_segment=True
                    )
            if label_end is None:
                return None
            end = label_end
        else:
            try:
                document, end = decoder.raw_decode(text, end)
            except json.JSONDecodeError:
                return None
        gap = _SSE_BRACKET_CONTINUATION.match(text, end)
        if first != "[" or gap is None:
            return _json_field_colon(text, index, end)
        if (
            gap.end() != end
            and _has_usage_document(document, spec)
            and (bracket_at == index or only_placeholders)
        ):
            # Whitespace after a usage array starts a separate field when that
            # array leads the line or follows only placeholder arrays. A
            # usage-shaped bracket after a plain label stays in the field name.
            return None
        if not _placeholder_usage_array(document, spec):
            only_placeholders = False
        end = gap.end()


# Stand-in rates for checking usage shape without a provider spec.
_TOKEN_PRICE_PROBE: dict[str, Any] = {"input": 1, "output": 1}


def _provider_reported_charge(usage: dict[str, Any]) -> bool:
    """True for a cost ``_apply_usage_price`` can record without token counts."""
    if _reported_dollars(usage.get("cost")) is not None:
        return True
    return _xai_reported_dollars(usage.get("cost_in_usd_ticks")) is not None


def _usage_placeholder(value: object, spec: dict[str, Any] = _TOKEN_PRICE_PROBE) -> bool:
    """Usage with nothing to price must not bound recovery.

    Non-objects, null token fields, and objects ``_settle_token_usage`` cannot
    price are placeholders. Whole-number token fields, including zeros, are a
    real usage document. A provider cost or xAI tick count is one too.
    """
    if not isinstance(value, dict):
        return True
    if _settle_token_usage(value, spec) is not None:
        return False
    return not _provider_reported_charge(value)


def _placeholder_usage_array(document: object, spec: dict[str, Any]) -> bool:
    """An array whose usage members are all placeholders, and it has one."""
    if not isinstance(document, list):
        return False
    saw_usage = False
    for payload in iter_json_objects(document, nested=True):
        if "usage" not in payload:
            continue
        if not _usage_placeholder(payload["usage"], spec):
            return False
        saw_usage = True
    return saw_usage


def _has_usage_document(document: object, spec: dict[str, Any], *, nested: bool = True) -> bool:
    return any(
        "usage" in payload and not _usage_placeholder(payload["usage"], spec)
        for payload in iter_json_objects(document, nested=nested)
    )


def _bound_incomplete_429(
    fragment: str, decoder: json.JSONDecoder, error_pos: int, has_usage: bool, spec: dict[str, Any]
) -> tuple[int, bool] | None:
    """Find the first extension outside complete JSON documents."""
    documents = _metered_document_spans(fragment)
    document = None
    for line in _SSE_LINE_START.finditer(fragment):
        field_start = line.end()
        colon = _sse_extension_colon(fragment, field_start, decoder, spec)
        if colon is None:
            continue
        if document is None:
            document = next(documents, None)
        while document is not None and document[1] <= field_start:
            has_usage = has_usage or _has_usage_document(document[2], spec)
            document = next(documents, None)
        if document is not None and document[0] < field_start < document[1]:
            continue
        if fragment[field_start] == '"' and colon < error_pos and not has_usage:
            # A quoted name accepted by the unfinished object can be its first usage member.
            continue
        return line.start(), has_usage
    return None


def _classify_429_prefix(text: str, spec: dict[str, Any], *, framed: bool) -> bool | str | None:
    """Classify a prefix as SSE, raw JSON, bounded raw JSON, or still ambiguous."""
    text = text.rstrip(" \t\r\n")
    decoder = _metered_decoder()
    index = 0
    has_usage = False
    adjacent = False
    sse: bool | None = None
    while index < len(text):
        if not adjacent and _sse_extension_colon(text, index, decoder, spec) is not None:
            return text[:index] if has_usage else True
        try:
            value, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError as error:
            fragment = text[index:]
            label = _OPEN_BRACKET_LABEL.match(fragment)
            if label is not None:
                remainder = fragment[label.end() :]
                if remainder.startswith(":"):
                    return True if not adjacent else sse
                if not adjacent:
                    if not remainder:
                        return not has_usage
                    next_value = remainder.lstrip(" \t\r\n")
                    if not next_value.startswith((",", "]")):
                        # A bare label can precede SSE fields or standalone JSON.
                        sse = True
                        index = len(text) - len(next_value)
                        continue
            if fragment.startswith(("[", "{")) and (
                bound := _bound_incomplete_429(
                    fragment, decoder, error.pos - index, has_usage, spec
                )
            ):
                end, recovered_usage = bound
                return text[: index + end] if recovered_usage else True
            unterminated_string = error.msg == "Unterminated string starting at"
            cut_unicode_escape = (
                error.msg == r"Invalid \uXXXX escape"
                and re.fullmatch(r"u[0-9a-fA-F]{0,4}", text[error.pos :]) is not None
            ) or (
                # Python 3.13 reports a string cut after a complete \uXXXX
                # escape as an unterminated string, not an invalid escape.
                unterminated_string
                and re.fullmatch(r'"(?:[^"\\]|\\.)*\\u[0-9a-fA-F]{4}', fragment) is not None
            )
            container_boundary = not adjacent or text[index - 1] in "]}"
            # Brackets inside an unfinished string cannot close the array.
            array_prefix = text[index : error.pos] if unterminated_string else fragment
            if re.match(r'\{\s*(?:"|$)', fragment) or (
                fragment.startswith("[")
                and _closed_bracket_label_end(
                    array_prefix, allow_unterminated_string=cut_unicode_escape
                )
                is None
            ):
                # JSON recovery can still read a closed document inside an open container.
                if (has_usage and container_boundary) or any(
                    _has_usage_document(item, spec) for item in _metered_documents(fragment)
                ):
                    return False
                return True if framed else sse
            if (
                has_usage
                and (container_boundary or text[index - 1] == '"')
                and any(token.startswith(fragment) for token in ("true", "false", "null", "-"))
            ):
                return False
            if (
                has_usage
                and (not adjacent or (container_boundary and fragment.startswith('"')))
                and (unterminated_string or cut_unicode_escape)
            ):
                return False
            return sse
        _load_metered_json(text[index:end])
        has_usage = has_usage or _has_usage_document(value, spec)
        if end == len(text):
            return False if has_usage else sse
        index = end
        while text[index] in " \t\r\n":
            index += 1
        adjacent = end == index
        # Containers and quoted strings delimit adjacent JSON values.
        if adjacent and text[index] not in '[{"' and not isinstance(value, (dict, list, str)):
            if (
                has_usage
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and re.fullmatch(r"\.|[eE][+-]?", text[end:]) is not None
            ):
                return False
            return sse
    return sse


def _json_field_suffix(
    line: bytes | bytearray,
    json_start: bytes,
    spec: dict[str, Any],
    *,
    rate_limited: bool = False,
    include_json_colons: bool = True,
) -> tuple[str, set[str], bool]:
    """Read past JSON-looking prefixes and track separators in metadata."""
    name, colon, value = line.partition(b":")
    text = name.decode("utf-8") + (colon + value).decode("utf-8", "surrogateescape")
    decoder = _metered_decoder()
    suffix = text
    adjacent: set[str] = set()
    first = True
    bracket_label = False
    internal_colon = False
    has_usage = False
    while first or re.match(json_start, suffix.encode("utf-8", "surrogateescape")):
        try:
            document, end = decoder.raw_decode(suffix)
        except json.JSONDecodeError:
            label_end = None
            if suffix.startswith("[") and (colon or rate_limited):
                label_end = _closed_bracket_label_end(suffix)
                if rate_limited and label_end is None:
                    label = _OPEN_BRACKET_LABEL.match(suffix)
                    if label is not None:
                        label_end = label.end()
            if label_end is None:
                if bracket_label or (rate_limited and colon and not first and text.startswith("[")):
                    break
                raise
            end = label_end
            bracket_label = True
            if rate_limited and ":" in suffix[:end]:
                # A colon in a non-JSON label starts the field value.
                return suffix[end:].lstrip(" \t"), adjacent, True
            internal_colon = internal_colon or ":" in suffix[:end]
        else:
            if first:
                _load_metered_json(suffix[:end].encode("utf-8"))
            internal_colon = internal_colon or (
                include_json_colons and ":" in suffix[:end]
                if rate_limited
                else any(
                    ":" in string[0] for string in re.finditer(r'"(?:[^"\\]|\\.)*"', suffix[:end])
                )
            )
            has_usage = has_usage or _has_usage_document(document, spec, nested=rate_limited)
        if not first:
            adjacent.add(suffix[0])
        first = False
        suffix = suffix[end:].lstrip(" \t")
    return suffix, adjacent, internal_colon and not has_usage


def _classify_response_body(
    received: bytearray, spec: dict[str, Any], *, untyped: bool, rate_limited: bool
) -> bool | str:
    """Return True for SSE, False for raw JSON, or the raw prefix to recover."""
    start = received.removeprefix(BOM_UTF8).lstrip()
    field = rb":|(?:data|event|id|retry)(?:[:\r\n]|$)"
    if re.match(field, start):
        return True
    if not untyped:
        return False
    # A terminal bare field or prefix may be followed by empty lines.
    terminal_data = rb"(?:d|da|dat|data)[\r\n]*\Z"
    terminal_sibling = rb"(?:e|ev|eve|even|event|i|id|r|re|ret|retr|retry)[\r\n]*\Z"
    terminal_field = terminal_data + rb"|" + terminal_sibling
    framing = re.search(rb"[\r\n](?:" + field + rb"|" + terminal_field + rb")", start)
    prefix = start[: framing.start()] if framing else start
    if rate_limited:
        try:
            prefix_text, _ = utf_8_decode(prefix, "strict", False)
            classification = _classify_429_prefix(prefix_text, spec, framed=framing is not None)
            if classification is False and framing:
                # Raw recovery ends where SSE framing begins.
                return prefix_text
            if classification is not None:
                return classification
        except (ValueError, RecursionError):
            pass
    if framing is None:
        return False
    json_start = rb'(?:"|\{\s*["}]|\[\s*(?:[\[\]{"0-9-]|true\b|false\b|null\b))'
    first_line, *following = re.split(rb"[\r\n]+", prefix, maxsplit=1)
    scalar = rb"(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    spaced_scalar = scalar + rb"[ \t]+"
    json_after_scalars = rb"(?:" + scalar + rb"[ \t\r\n]+)*(?P<document>" + json_start + rb")"
    json_follows = bool(following and re.match(json_after_scalars, following[0].lstrip()))
    sibling = rb"[\r\n](?:(?:event|id|retry)(?:[:\r\n]|$)|" + terminal_sibling + rb")"
    comment_and_sibling = (
        rate_limited
        and re.search(rb"[\r\n]:", start) is not None
        and re.search(sibling, start) is not None
    )
    quoted_content = rb'(?:[^"\\]|\\.)*'
    quoted_value = rb'"' + quoted_content + rb'"'
    quoted_field = rb'"' + quoted_content + b":"
    if re.match(rb'(?:"|' + spaced_scalar + rb")", first_line):
        try:
            if _has_json_scalar_sequence(first_line, json_follows=json_follows) and not (
                comment_and_sibling
                and re.match(
                    rb"(?:" + spaced_scalar + rb"|" + quoted_value + rb"[ \t]+)*" + quoted_field,
                    first_line,
                )
            ):
                return False
        except (ValueError, RecursionError):
            pass
    if re.match(json_start, start) is None:
        if b":" in first_line or not json_follows:
            return True
        try:
            _load_metered_json(first_line)
        except (ValueError, RecursionError):
            return True
        if rate_limited and following:
            remainder = start[len(first_line) :].lstrip(b"\r\n")
            return _classify_response_body(remainder, spec, untyped=True, rate_limited=True)
        return False
    try:
        suffix, adjacent, metadata_colon = _json_field_suffix(
            first_line, json_start, spec, rate_limited=rate_limited
        )
    except (ValueError, RecursionError):
        return False
    leading_bracket = rate_limited and first_line.startswith(b"[")
    if ":" in suffix and (
        not adjacent or "[" in adjacent or leading_bracket or suffix.startswith(":")
    ):
        # Later SSE framing also corroborates a decorated extension with a value.
        return True
    data_field = rb"data(?:[:\r\n]|$)"
    data_framing = re.search(rb"[\r\n]" + data_field, start) is not None
    if rate_limited and metadata_colon:
        if data_framing or re.search(rb"[\r\n]" + terminal_data, start) or comment_and_sibling:
            return True
    ambiguous_prefix = bool(adjacent) or (not suffix and b":" in first_line)
    if ambiguous_prefix and not rate_limited:
        return metadata_colon and not json_follows and data_framing
    if following or rate_limited:
        # An extension after any number of bare lines can supply the separator.
        lookahead = start[len(first_line) :] if rate_limited else following[0]
        for line in lookahead.splitlines():
            line = line.lstrip()
            if rate_limited and re.match(data_field, line):
                break
            if not line or (rate_limited and (b":" not in line or re.match(field, line))):
                continue
            scalar_prefix = False
            if re.match(json_start, line) is None:
                if rate_limited and (structured := re.match(json_after_scalars, line)):
                    line = line[structured.start("document") :]
                    scalar_prefix = True
                elif b":" in line and (rate_limited or not re.match(spaced_scalar, line)):
                    return True
                else:
                    break
            try:
                next_suffix, next_adjacent, next_metadata_colon = _json_field_suffix(
                    line,
                    json_start,
                    spec,
                    rate_limited=rate_limited,
                    include_json_colons=not scalar_prefix,
                )
            except (ValueError, RecursionError) as error:
                fragment = (
                    error.doc.encode("utf-8", "surrogateescape")
                    if isinstance(error, json.JSONDecodeError)
                    else line
                )
                if (
                    rate_limited
                    and b":" in fragment
                    and re.fullmatch(rb'"' + quoted_content + rb'(?:"[ \t]*|\\?)', fragment)
                ):
                    # A quoted extension name can still be followed by a valued field.
                    continue
                break
            if ":" in next_suffix or (rate_limited and next_metadata_colon):
                return True
            if scalar_prefix and re.fullmatch(quoted_value + rb"[ \t]*", line):
                continue
            if scalar_prefix or next_adjacent or b":" in line:
                break
        if json_follows:
            return False
    if ambiguous_prefix:
        return metadata_colon and data_framing
    if suffix:
        data_field = rb"(?:" + data_field + rb"|" + terminal_field + rb")"
    return re.search(rb"[\r\n]" + data_field, start) is not None


def _record_response(
    event: dict[str, Any],
    response: httpx.Response,
    received: bytearray,
    spec: dict[str, Any],
    host: str | None,
    *,
    allow_eof: bool = False,
) -> bool:
    """Record usage and report whether a refusal body arrived complete."""
    content_type = response.headers.get("content-type", "")
    media_type = content_type.partition(";")[0].strip().lower()
    rate_limited = response.status_code == 429
    classification = media_type == "text/event-stream" or _classify_response_body(
        received, spec, untyped=not media_type, rate_limited=rate_limited
    )
    if classification is True:
        # A typed 429 can finish on a line break. The stream adapter dispatches
        # that event at clean EOF; a reset still requires a blank line. Usage
        # nested in the event is priced the same way as a raw 429 wrapper.
        return _record_sse_response(
            event,
            received,
            spec,
            host,
            nested=rate_limited,
            allow_eof=allow_eof and rate_limited and media_type == "text/event-stream",
        )
    # An interrupted read can still have received the entire JSON object.
    try:
        payload = _load_metered_json(received)
    except (ValueError, RecursionError):
        payload = None
        complete = False
    else:
        complete = True
    if isinstance(payload, dict):
        event["ok"] = (
            event["status"] == response.status_code
            and response.is_success
            and accepts_nonstream_completion(payload, response.headers.get("content-type"))
        )
        for field in ("id", "provider"):
            if isinstance(payload.get(field), str):
                event["upstream_" + field] = payload[field]
        documents: list[object] = [payload]
    else:
        try:
            if isinstance(classification, str):
                text = classification
            else:
                # Keep complete documents before either a partial or an invalid byte.
                try:
                    text, _ = utf_8_decode(received, "strict", False)
                except UnicodeDecodeError as exc:
                    text = received[: exc.start].decode("utf-8")
            documents = _metered_documents(text)
        except (ValueError, RecursionError):
            return complete
    _price_embedded_usage(event, documents, spec, host, nested=rate_limited)
    return complete


def _parse_journal_int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        # An integer past Python's digit limit cannot be a usable dollar amount.
        return None


class DuplicateKeyError(ValueError):
    """A JSON object repeats a key, so readers disagree on which value counts."""


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """`object_pairs_hook` that rejects repeated keys, which `json` resolves last-wins.

    Only repeats fail: these files come from `json.dumps` and may carry
    provider usage with any other JSON value, which must still load.
    """
    value = dict(pairs)
    if len(value) != len(pairs):
        raise DuplicateKeyError("Duplicate object key")
    return value


_UNREADABLE = object()


def _journal_value(line: bytes) -> object:
    """The JSON value on one journal line, or `_UNREADABLE`.

    A leading UTF-8 BOM is an editor's encoding marker, not part of the record.
    A repeated key raises: the writer never repeats one, so the line is corrupt
    rather than torn, and its charge would depend on the parser.
    """
    try:
        text = line.removeprefix(BOM_UTF8).decode("utf-8")
    except UnicodeDecodeError:
        return _UNREADABLE
    if not text.strip():
        return _UNREADABLE
    try:
        return json.loads(
            text,
            parse_int=_parse_journal_int,
            parse_float=JSONFloat,
            object_pairs_hook=unique_object,
        )
    except json.JSONDecodeError:
        return _UNREADABLE
    except DuplicateKeyError:
        raise ValueError(
            "Journal line repeats an object key; its charge would depend on the parser"
        ) from None


def _is_torn_tail(lines: list[bytes]) -> bool:
    """Whether the unreadable rest of a journal can only be an unfinished append.

    Each append is one ASCII `json.dumps` row, fsynced before the next, so only
    the last row can be torn: it has no line ending, starts with `{` and holds
    printable ASCII, possibly followed by NUL padding. Blank lines before it are
    harmless. A complete line that does not parse (another encoding, a raw
    control byte, invalid JSON) is corruption, not a tear.
    """
    *complete, last = lines
    if any(line.removeprefix(BOM_UTF8).strip() for line in complete):
        return False
    if last.endswith((b"\n", b"\r")):
        return not last.removeprefix(BOM_UTF8).strip()
    if _journal_value(last) is not _UNREADABLE:
        return False
    body = last.rstrip(b"\x00")
    return not body or (body.startswith(b"{") and all(0x20 <= byte < 0x7F for byte in body))


def _split_journal(raw: bytes) -> tuple[list[Any], int]:
    """Parse an intact JSONL prefix. A torn final append is everything after it.

    Any other unreadable line is corruption and raises, so a complete record
    that fails to parse is never quarantined out of the ledger. The returned
    length is the prefix to keep.
    """
    if not raw:
        return [], 0
    lines = raw.splitlines(keepends=True)
    events: list[Any] = []
    prefix_len = 0
    for index, line in enumerate(lines):
        event = _journal_value(line)
        if event is _UNREADABLE:
            if _is_torn_tail(lines[index:]):
                return events, prefix_len
            raise ValueError(
                f"Journal line {index + 1} is damaged; only a torn final append is skipped"
            )
        if not isinstance(event, dict):
            raise ValueError("Invalid journal event")
        events.append(event)
        prefix_len += len(line)
    return events, prefix_len


_ORPHAN_RECOVERY = "unsettled_reservation"


def _is_orphan_recovery(event: dict[str, Any]) -> bool:
    return event.get("recovered") == _ORPHAN_RECOVERY and event.get("orphan_recovery") is not False


def _journal_usd(value: object) -> DecimalAmount | None:
    """Finite, non-negative dollars. Booleans and other JSON types are not amounts."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        amount = float(value)
    except OverflowError:
        return None
    if not math.isfinite(amount) or amount < 0:
        return None
    if isinstance(value, JSONFloat):
        if value.overflowed:
            return None
        exact = value.exact
    else:
        exact = DecimalAmount(str(value))
    return None if exact.negative else exact


def _quarantine_torn_tail(path: Path, raw: bytes, prefix_len: int) -> None:
    """Copy the unreadable suffix aside, then leave the intact prefix in place."""
    torn = raw[prefix_len:]
    if not torn:
        return
    quarantine = path.with_name(path.name + ".quarantine")
    digest = hashlib.sha256(torn).hexdigest()
    record = json.dumps(
        {
            "quarantined_at": datetime.now(UTC).isoformat(),
            "sha256": digest,
            "text": torn.decode("utf-8", errors="replace"),
        },
        allow_nan=False,
    )
    quarantine.parent.mkdir(parents=True, exist_ok=True)
    prior = quarantine.read_text(encoding="utf-8") if quarantine.exists() else ""
    if f'"sha256": "{digest}"' not in prior:
        with quarantine.open("a", encoding="utf-8") as stream:
            stream.write(record + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    temporary = path.with_name(path.name + ".prefix")
    with temporary.open("wb") as stream:
        stream.write(raw[:prefix_len])
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class Budget:
    """Append-only journal. A torn final line is quarantined, not fatal.

    Unpriced interruptions retain their reservation. A reserve that has no
    settle when the journal is opened again is closed at that reservation, so
    a crash between reserve and settle cannot leave an invisible hold. A later
    line cannot lower a charge that is already settled. An orphan-recovery
    settle can be replaced by a later actual settlement from the process that
    still held the id. On replay, skip objects with missing or invalid
    event kinds, ids, or amounts, and settlements without a prior reserve.
    A line that repeats a key fails the replay instead of keeping its last value.
    The command takes a process lock. One study on a single event loop owns
    the ledger, including any overlapping requests. Reserve, settle, journal
    appends and totals also hold a thread lock, so threads that share one
    budget cannot pass the cap between the check and the append.
    """

    def __init__(self, path: Path, limit: float, run_limit: float | None = None) -> None:
        self._lock = threading.RLock()
        if not math.isfinite(limit) or not 0 < limit <= 2.5:
            raise ValueError(
                "API budget must be positive and at most $2.50 (retain $0.49 for fees)"
            )
        if run_limit is not None and (not math.isfinite(run_limit) or not 0 < run_limit <= limit):
            raise ValueError("Invalid per-run budget")
        self.run_limit = run_limit
        self.path, self.limit = path, limit
        self.entries: dict[str, float] = {}
        self._exact_entries: dict[str, DecimalAmount] = {}
        self.settled: set[str] = set()
        self.halted = False
        self._reserves: dict[str, tuple[DecimalAmount, dict[str, Any]]] = {}
        self._settle_event: dict[str, dict[str, Any]] = {}
        if path.exists():
            raw = path.read_bytes()
            events, prefix_len = _split_journal(raw)
            if prefix_len != len(raw):
                _quarantine_torn_tail(path, raw, prefix_len)
            replayed = self._exact_entries
            for event in events:
                kind = event.get("event")
                if kind not in ("reserve", "settle"):
                    continue
                ident = event.get("id")
                if not isinstance(ident, str) or not ident.strip():
                    continue
                usd = _journal_usd(event.get("usd"))
                if usd is None:
                    continue
                if kind == "reserve":
                    self._note_reserve(replayed, ident, usd, event)
                elif ident in replayed:
                    self._note_settle(replayed, ident, usd, event)
            self.entries = {ident: float(usd) for ident, usd in replayed.items()}
            self._settle_orphans()
        self.initial_charged = self.charged
        self._opening_ids = frozenset(self._exact_entries)

    def _note_reserve(
        self,
        replayed: dict[str, DecimalAmount],
        ident: str,
        usd: DecimalAmount,
        event: dict[str, Any],
    ) -> None:
        """Record a hold. A later line cannot replace a settled charge with less.

        Exact zero is not a hold. A positive token that underflows to float zero
        still anchors a later settlement, which may itself be above the hold.
        """
        if not usd.digits:
            return
        if ident in self.settled:
            if usd > replayed[ident]:
                replayed[ident] = usd
            return
        current = replayed.get(ident)
        if current is None or usd > current:
            replayed[ident] = usd
            self._reserves[ident] = (usd, event)

    def _note_settle(
        self,
        replayed: dict[str, DecimalAmount],
        ident: str,
        usd: DecimalAmount,
        event: dict[str, Any],
    ) -> None:
        """Apply the first settlement. Do not let a later object lower it.

        An orphan recovery is provisional until the first actual settlement,
        which can be lower than the hold, including zero.
        """
        previous = self._settle_event.get(ident)
        recovery = _is_orphan_recovery(event)
        if previous is None or (_is_orphan_recovery(previous) and not recovery):
            self.settled.add(ident)
        elif usd > replayed[ident]:
            self.halted = self.halted or event.get("reservation_exceeded") is True
        else:
            return
        hold, _ = self._reserves[ident]
        self.halted = self.halted or usd > hold
        replayed[ident] = usd
        # A later recovery can raise the charge. Keep the actual settlement
        # as the replay marker once one has been applied.
        if previous is None or not recovery:
            self._settle_event[ident] = event

    def _settle_orphans(self) -> None:
        """Close crash leftovers at the reserved amount. Do not drop the hold."""
        for ident in list(self.entries):
            if ident in self.settled:
                continue
            hold, source = self._reserves[ident]
            metadata = {
                key: source[key] for key in ("tier", "model", "calibration_id") if key in source
            }
            event = {
                **metadata,
                "event": "settle",
                "id": ident,
                "reservation_exceeded": False,
                "recovered": _ORPHAN_RECOVERY,
            }
            # Write the exact hold as a JSON number so recovery cannot introduce an overage.
            self._append_amount(event, hold.token.upper())
            self.settled.add(ident)
            self._settle_event[ident] = {**event, "usd": hold}

    @property
    def charged(self) -> float:
        with self._lock:
            return total_as_float(self._exact_entries.values())

    def recorded_charge(self, ident: str) -> float:
        """Return the journal charge with its exact decimal token attached."""
        return JSONFloat(self._exact_entries[ident].token)

    def can_afford(self, usd: float, limit: float) -> bool:
        """Check additional recorded dollars against the exact journal total."""
        amount = _journal_usd(usd)
        with self._lock:
            return amount is not None and not exceeds_cap(
                chain(self._exact_entries.values(), (amount,)), limit
            )

    def _run_charges(self) -> Iterator[DecimalAmount]:
        for ident, charge in self._exact_entries.items():
            if ident not in self._opening_ids:
                yield charge

    @property
    def run_charged(self) -> float:
        """Charges and active holds for entries opened by this budget instance."""
        with self._lock:
            return total_as_float(self._run_charges())

    def append(self, event: dict[str, Any]) -> None:
        self._append_line(json.dumps(event, allow_nan=False))

    def _append_amount(self, event: dict[str, Any], token: str) -> None:
        fields = json.dumps(
            {key: value for key, value in event.items() if key != "usd"}, allow_nan=False
        )
        self._append_line(f'{fields[:-1]}, "usd": {token}}}')

    def _append_line(self, line: str) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            row = (line + "\n").encode("utf-8")
            with self.path.open("ab+") as stream:
                if stream.tell():
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) not in (b"\n", b"\r"):
                        row = b"\n" + row
                stream.write(row)
                stream.flush()
                os.fsync(stream.fileno())

    def reserve(self, usd: float, metadata: dict[str, Any]) -> str:
        with self._lock:
            return self._reserve(usd, metadata)

    def _reserve(self, usd: float, metadata: dict[str, Any]) -> str:
        if self.halted:
            raise ValueError("Live budget halted after an unexpected provider charge")
        amount = _journal_usd(usd)
        if amount is None or not amount.digits:
            raise ValueError("Invalid reservation")
        if exceeds_cap(chain(self._exact_entries.values(), (amount,)), self.limit):
            raise ValueError("Live budget exhausted before sending request")
        if self.run_limit is not None and exceeds_cap(
            chain(self._run_charges(), (amount,)), self.run_limit
        ):
            raise ValueError("Pilot budget exhausted before sending request")
        ident = uuid.uuid4().hex
        event = {**metadata, "event": "reserve", "id": ident, "usd": usd}
        if isinstance(usd, JSONFloat):
            self._append_amount(event, amount.token)
        else:
            self.append(event)
        self._exact_entries[ident] = amount
        self.entries[ident] = float(amount)
        return ident

    def settle(self, ident: str, usd: float, metadata: dict[str, Any]) -> None:
        with self._lock:
            self._settle(ident, usd, metadata)

    def _settle(self, ident: str, usd: float, metadata: dict[str, Any]) -> None:
        amount = _journal_usd(usd)
        if ident not in self.entries or ident in self.settled or amount is None:
            raise ValueError("Invalid settlement")
        exceeded = amount > self._exact_entries[ident]
        if metadata.get("recovered") == _ORPHAN_RECOVERY:
            metadata = {**metadata, "orphan_recovery": False}
        self._append_amount(
            {
                **metadata,
                "event": "settle",
                "id": ident,
                "reservation_exceeded": exceeded,
            },
            amount.token,
        )
        self._exact_entries[ident] = amount
        self.entries[ident] = float(amount)
        self.settled.add(ident)
        if exceeded:
            self.halted = True
            raise ValueError("Provider charge exceeded its reservation; study halted")


class MeteredTransport(httpx.AsyncBaseTransport):
    """Non-streaming study transport; measures and pays for every fallback attempt."""

    def __init__(
        self,
        upstream: httpx.AsyncBaseTransport,
        budget: Budget,
        providers: dict[str, dict[str, Any]],
    ) -> None:
        self.upstream, self.budget, self.providers = upstream, budget, providers
        self.calls: list[dict[str, Any]] = []
        self.calibration_id: str | None = None
        self._attempts: ContextVar[list[dict[str, Any]] | None] = ContextVar(
            "metered_attempts", default=None
        )

    @contextmanager
    def capture_attempts(self) -> Iterator[list[dict[str, Any]]]:
        """Collect the upstream attempts for one logical request, including fallback."""
        attempts: list[dict[str, Any]] = []
        token = self._attempts.set(attempts)
        try:
            yield attempts
        finally:
            self._attempts.reset(token)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        spec = self.providers[host]
        body = json.loads(request.content)
        if body.get("model") != spec["model"] or body.get("stream"):
            raise ValueError("Unmetered model or streaming request forbidden")
        maximum = body.get("max_tokens")
        # The gateway keeps an in-scope `256.0 == 256` and forwards the float as sent.
        # JSON `true` is an int subclass, not a token bound.
        if type(maximum) is float and maximum.is_integer():
            maximum = int(maximum)
        if type(maximum) is not int or not 0 < maximum <= 1024:
            raise ValueError("Bounded max_tokens required")
        if host == "api.x.ai":
            if body["model"] != "grok-4.20-0309-non-reasoning":
                raise ValueError("Budgeted xAI study requires the fixed non-reasoning model")
            body["max_completion_tokens"] = body.pop("max_tokens")
            headers = request.headers.copy()
            headers.pop("content-length", None)
            request = httpx.Request(
                request.method,
                request.url,
                headers=headers,
                json=body,
                extensions=request.extensions,
            )
        if host == "openrouter.ai":
            # Apply equally to direct strong calls and gateway upstream calls, without
            # adding a provider-specific option to the calibrated gateway request scope.
            body["provider"] = {
                "max_price": {"prompt": spec["input"], "completion": spec["output"]},
                "require_parameters": True,
            }
            headers = request.headers.copy()
            headers.pop("content-length", None)
            request = httpx.Request(
                request.method,
                request.url,
                headers=headers,
                json=body,
                extensions=request.extensions,
            )
        # UTF-8 bytes upper bound ordinary tokenizer input, plus generous chat framing.
        # No tools, images or hidden tool calls are permitted in this study.
        reserve = reservation_usd(body["messages"], maximum, spec)
        metadata: dict[str, Any] = {"tier": spec["tier"], "model": spec["model"]}
        if self.calibration_id is not None:
            metadata["calibration_id"] = self.calibration_id
        ident = self.budget.reserve(reserve, metadata)
        start = time.perf_counter()
        event: dict[str, Any] = {
            "id": ident,
            "tier": spec["tier"],
            "ok": False,
            "status": "transport_error",
            "cost_usd": reserve,
            "reserved_usd": reserve,
            "cost_known": False,
            "usage": None,
            "started_at": datetime.now(UTC).isoformat(),
            "provider_controls": body.get("provider"),
        }
        if self.calibration_id is not None:
            event["calibration_id"] = self.calibration_id
        response = None
        received = bytearray()
        attempts = self._attempts.get()
        read_reset = False
        read_finished = False
        try:
            response = await self.upstream.handle_async_request(request)
            # Allowlist numeric Retry-After only. Never persist raw response headers.
            try:
                retry_after = float(response.headers.get("retry-after", ""))
                if math.isfinite(retry_after) and retry_after >= 0:
                    event["retry_after_seconds"] = retry_after
            except ValueError:
                pass
            try:
                async for chunk in response.aiter_bytes():
                    received.extend(chunk)
            finally:
                await response.aclose()
            event["status"] = response.status_code
            read_finished = True
            # HTTPX has already decoded the body. Attach the upstream headers after
            # buffering so a Content-Encoding header cannot trigger a second decode.
            buffered = httpx.Response(
                response.status_code,
                content=bytes(received),
                extensions=response.extensions,
                default_encoding=response.default_encoding,
            )
            buffered.headers = response.headers
            return buffered
        except asyncio.CancelledError:
            event["status"] = "cancelled"
            raise
        except (httpx.TimeoutException, TimeoutError):
            event["status"] = "timeout"
            raise
        except httpx.ReadError:
            read_reset = True
            raise
        finally:
            try:
                if response is not None:
                    if event["status"] != response.status_code:
                        event["http_status"] = response.status_code
                    complete_body = _record_response(
                        event, response, received, spec, host, allow_eof=read_finished
                    )
                    # Acquisition can retry a complete refusal after a reset.
                    # A priced attempt keeps both the reset and its settled usage.
                    if read_reset and response.status_code == 429 and complete_body:
                        if event["cost_known"]:
                            event["complete_rate_limit"] = True
                        else:
                            event["status"] = 429
                    # A refusal with no billable usage must not hold the ceiling.
                    # Keeping it can make the strong fallback's reserve exceed the cap.
                    if event["status"] == 429 and not event["cost_known"]:
                        event["cost_usd"] = 0.0
                        event["cost_known"] = True
                        event["cost_basis"] = "rate_limit_without_usage"
            finally:
                event["latency_ms"] = 1000 * (time.perf_counter() - start)
                self.calls.append(event)
                if attempts is not None:
                    attempts.append(event)
                self.budget.settle(ident, event["cost_usd"], event)

    async def aclose(self) -> None:
        await self.upstream.aclose()


def sum_call_costs(calls: list[dict[str, Any]]) -> float:
    """Add attempt charges at their recorded precision and round the total once."""
    amounts = []
    for call in calls:
        amount = _journal_usd(call["cost_usd"])
        if amount is None:
            raise ValueError("Invalid call cost")
        amounts.append(amount)
    return total_as_float(amounts)


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    if not calls:
        return {"requests": 0, "status": "not_run"}
    latencies = [c["latency_ms"] for c in calls]
    attempts = [a for c in calls for a in c.get("attempts", [c])]
    known_usage = []
    for attempt in attempts:
        usage = attempt.get("usage")
        if not isinstance(usage, dict):
            continue
        prompt = _whole_tokens(usage.get("prompt_tokens"))
        completion = _whole_tokens(usage.get("completion_tokens"))
        if prompt is not None and completion is not None:
            known_usage.append((prompt, completion))
    return {
        "requests": len(calls),
        "error_rate": sum(not c["ok"] for c in calls) / len(calls),
        "latency_p50_ms": quantile(latencies, 0.5),
        "latency_p95_ms": quantile(latencies, 0.95),
        "cost_usd": sum_call_costs(attempts),
        "unknown_cost_requests": sum(not c["cost_known"] for c in calls),
        "known_prompt_tokens": sum(prompt for prompt, _ in known_usage),
        "known_completion_tokens": sum(completion for _, completion in known_usage),
        "attempts_without_usage": len(attempts) - len(known_usage),
    }
