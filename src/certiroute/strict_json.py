"""Strict JSON decoding for inputs whose meaning must not depend on the parser.

Python's ``json`` keeps the last of two duplicate object keys, accepts the
non-standard ``NaN`` and ``Infinity`` tokens, turns an oversized exponent into
an infinite float, and decodes a ``\\uD800`` escape into a string that cannot be
encoded as UTF-8. Another parser can read the same bytes differently (first key
wins, or a case-insensitive client merges ``Choices`` into ``choices``), or fail
later when the value is re-encoded. These loaders reject those inputs instead.
"""

import json
import math
from collections.abc import Callable
from functools import partial
from json import JSONDecodeError

__all__ = ["JSONDecodeError", "check_strings", "folded_key", "loads", "strict_decoder"]


def folded_key(key: str) -> str:
    """Case-, spacing- and punctuation-insensitive form of an object key.

    ``Tool_Calls``, ``tool-calls``, ``TOOL CALLS`` and ``tool_calls`` (with a
    zero-width space) all fold to ``toolcalls``.
    """
    return "".join(char for char in key.casefold() if char.isalnum())


def _reject_constant(token: str) -> float:
    raise JSONDecodeError("Non-finite number", token, 0)


def _finite_float(token: str, parse_float: Callable[[str], float]) -> float:
    value = parse_float(token)
    if not math.isfinite(value):
        raise JSONDecodeError("Non-finite number", token, 0)
    return value


def _check_text(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise JSONDecodeError("Unpaired UTF-16 surrogate", text, exc.start) from exc


def _unique_pairs(
    pairs: list[tuple[str, object]], fold: Callable[[str], str] | None
) -> dict[str, object]:
    result: dict[str, object] = {}
    seen: set[str] = set()
    for key, value in pairs:
        _check_text(key)
        marker = fold(key) if fold is not None else key
        if marker in seen:
            raise JSONDecodeError("Duplicate object key", key, 0)
        seen.add(marker)
        result[key] = value
    return result


def check_strings(value: object) -> None:
    """Raise ``JSONDecodeError`` if any string in a decoded value is not valid UTF-8 text."""
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            _check_text(item)
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())


def strict_decoder(
    *,
    fold_keys: bool = False,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int | float] = int,
) -> json.JSONDecoder:
    """Decoder that rejects duplicate keys, non-finite numbers and lone-surrogate keys.

    With ``fold_keys``, keys that differ only in case, spacing or punctuation are
    duplicates too. String values are not checked here; ``loads`` runs
    ``check_strings`` on the decoded value.
    """
    return json.JSONDecoder(
        object_pairs_hook=partial(_unique_pairs, fold=folded_key if fold_keys else None),
        parse_float=partial(_finite_float, parse_float=parse_float),
        parse_int=parse_int,
        parse_constant=_reject_constant,
    )


def loads(
    text: str | bytes | bytearray,
    *,
    fold_keys: bool = False,
    parse_float: Callable[[str], float] = float,
    parse_int: Callable[[str], int | float] = int,
) -> object:
    """Parse one JSON document strictly. Raises ``JSONDecodeError`` (a ``ValueError``).

    Bytes must be UTF-8; a UTF-8 byte order mark is rejected as in ``json.loads``.
    """
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise JSONDecodeError("Invalid UTF-8", "", exc.start) from exc
    if text.startswith("\ufeff"):
        raise JSONDecodeError("Unexpected UTF-8 BOM", text, 0)
    decoder = strict_decoder(fold_keys=fold_keys, parse_float=parse_float, parse_int=parse_int)
    value = decoder.decode(text)
    check_strings(value)
    return value
