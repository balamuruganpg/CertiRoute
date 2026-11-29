"""Stable identities and prompt fingerprints shared by training and calibration."""

import hashlib
import json
import math
import re
import sys
import unicodedata
from collections.abc import Callable
from functools import lru_cache
from inspect import getsource
from types import CodeType

from certiroute.config import GatewayConfig

# Captured at import. Later assignments to json.dumps or hashlib.sha256 do not
# retarget the callables these functions actually run.
_dumps = json.dumps
_sha256 = hashlib.sha256


def _json_text(value: object, *, _dumps: Callable[..., str] = _dumps) -> str:
    return _dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hex_from(
    hashed: object,
    *,
    _getattr: Callable[..., object] = getattr,
    _callable: Callable[[object], bool] = callable,
    _isinstance: Callable[..., bool] = isinstance,
    _str: type[str] = str,
    _error: type[TypeError] = TypeError,
) -> str:
    """Read a hex digest. The checkers are bound at definition, not looked up."""
    method = _getattr(hashed, "hexdigest", None)
    if not _callable(method):
        raise _error("Content hash did not return a digest.")
    text = method()  # type: ignore[operator]
    if not _isinstance(text, _str):
        raise _error("Content hash did not return a digest.")
    return text  # type: ignore[no-any-return]


def _hexdigest(
    data: bytes,
    *,
    _sha256: Callable[..., object] = _sha256,
    _hex_from: Callable[..., str] = _hex_from,
) -> str:
    return _hex_from(_sha256(data))


def content_hash(
    value: object,
    *,
    _dumps: Callable[..., str] = _dumps,
    _sha256: Callable[..., object] = _sha256,
    _hex_from: Callable[..., str] = _hex_from,
) -> str:
    """Canonical SHA-256 of JSON. The hash objects are bound at definition."""
    payload = _dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return _hex_from(_sha256(payload.encode()))


def _json_constants(value: object, seen: set[int] | None = None) -> object:
    """JSON view of code constants, including nested names.

    ``code.replace(co_names=...)`` keeps ``co_code`` and still retargets
    ``LOAD_ATTR`` / ``LOAD_GLOBAL``. Nested code objects live in ``co_consts``,
    so their names have to be part of the digest too.
    """
    active = set() if seen is None else seen
    if isinstance(value, tuple):
        return [_json_constants(item, active) for item in value]
    if isinstance(value, frozenset):
        items = [_json_constants(item, active) for item in value]
        return sorted(items, key=repr)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"nonfinite": repr(value)}
        return value
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, CodeType):
        identity = id(value)
        if identity in active:
            return {"code": value.co_name, "cycle": True}
        active.add(identity)
        return {
            "bytecode": value.co_code.hex(),
            "constants": _json_constants(value.co_consts, active),
            "name": value.co_name,
            "names": list(value.co_names),
        }
    return {"type": type(value).__name__, "repr": repr(value)}


def _callable_fingerprint(fn: object, seen: set[int] | None = None) -> dict[str, object]:
    active = set() if seen is None else seen
    identity = id(fn)
    if identity in active:
        return {"kind": "cycle"}
    code = getattr(fn, "__code__", None)
    module = getattr(fn, "__module__", None)
    name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
    if isinstance(code, CodeType):
        active.add(identity)
        owner = sys.modules.get(module) if isinstance(module, str) else None
        module_globals = getattr(owner, "__dict__", None)
        return {
            "kind": "python",
            "module": module,
            "name": name,
            "bytecode": code.co_code.hex(),
            "names": list(code.co_names),
            "module_globals": getattr(fn, "__globals__", None) is module_globals,
            # Defaults of a bound helper are part of the live call. Replacing
            # them must move this fingerprint even though the caller's code did not.
            "bindings": _binding_fingerprint(fn, active),
        }
    return {"kind": type(fn).__name__, "module": module, "name": name}


def _binding_fingerprint(function: object, seen: set[int] | None = None) -> list[object]:
    """Fingerprint the defaults the function will call, not the module dict."""
    active = set() if seen is None else seen
    defaults = getattr(function, "__defaults__", None) or ()
    kwdefaults = getattr(function, "__kwdefaults__", None) or {}
    if not isinstance(defaults, tuple):
        defaults = ()
    if not isinstance(kwdefaults, dict):
        kwdefaults = {}
    recorded: list[object] = [_callable_fingerprint(item, active) for item in defaults]
    for key in sorted(kwdefaults, key=str):
        recorded.append(
            {"keyword": str(key), "value": _callable_fingerprint(kwdefaults[key], active)}
        )
    return recorded


def digest_function(function: object, label: str, extra: dict[str, object] | None = None) -> str:
    """Digest the live function, including names, constants, and bound callables.

    The cache key is the code object plus those bindings. Assigning ``__code__``
    or replacing a default misses the warm entry. A module-global assignment
    does not, because the function does not look those names up at call time.
    """
    code = getattr(function, "__code__", None)
    if not isinstance(code, CodeType):
        raise ValueError(f"Cannot identify the {label}.")
    binding = _json_text(_binding_fingerprint(function))
    extra_text = _json_text(extra or {})
    return _digest_cached(code, binding, extra_text, label)


@lru_cache(maxsize=16)
def _digest_cached(code: CodeType, binding: str, extra: str, label: str) -> str:
    try:
        source = getsource(code)
    except (OSError, TypeError) as exc:
        raise ValueError(f"Cannot identify the {label}.") from exc
    payload = _json_text(
        {
            "binding": binding,
            "bytecode": code.co_code.hex(),
            "cellvars": list(code.co_cellvars),
            "constants": _json_constants(code.co_consts),
            "extra": extra,
            "freevars": list(code.co_freevars),
            "names": list(code.co_names),
            "source": source,
        }
    )
    return _hexdigest(payload.encode())


def implementation_digest(function: object) -> str:
    """Digest the live function. The cache key is its code object and bindings."""
    return digest_function(function, "implementation")


def model_identity(config: GatewayConfig) -> dict[str, str]:
    return {
        tier: f"{str(provider.base_url).rstrip('/')}::{provider.model}"
        for tier, provider in (("cheap", config.models.cheap), ("strong", config.models.strong))
    }


def _fingerprint_text(text: str) -> str:
    """Fold width variants and drop invisible format characters before tokenization."""
    folded = unicodedata.normalize("NFKC", text)
    return "".join(character for character in folded if unicodedata.category(character) != "Cf")


def prompt_signature(request: dict[str, object], prefix: str = "") -> frozenset[str]:
    """Hashed token trigrams for lexical (not semantic) near-duplicate checking."""
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Expected messages.")
    words = []
    stripped = not prefix
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Expected text messages.")
        content = message["content"]
        if prefix and message.get("role") == "user":
            if not content.startswith(prefix):
                raise ValueError("Prompt does not match the bound signature prefix.")
            content = content[len(prefix) :]
            stripped = True
        words.extend(
            [
                str(message.get("role")),
                *re.findall(r"\w+|[+*/=-]", _fingerprint_text(content).lower()),
            ]
        )
    if not stripped:
        raise ValueError("Missing user question for the bound signature prefix.")
    if len(words) < 3:
        return frozenset([content_hash(words)])
    return frozenset(content_hash(words[i : i + 3]) for i in range(len(words) - 2))


def overlaps(left: frozenset[str], right: frozenset[str]) -> bool:
    return bool(left and right) and len(left & right) / len(left | right) >= 0.9
