"""Small local prompt features; never uses outputs, labels or provider calls."""

from collections.abc import Callable
from functools import lru_cache
from inspect import getsource
from types import CodeType

from certiroute.provenance import content_hash

FEATURE_NAMES = (
    "characters",
    "words",
    "digit_fraction",
    "plus_signs",
    "multiply_signs",
    "code_markers",
    "lines",
)


def extract_features(request: dict[str, object]) -> list[float]:
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages list.")
    texts = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Features require text-only messages.")
        texts.append(message["content"])
    length = sum(map(len, texts))
    text = "\n".join(texts)
    return [
        float(length),
        float(len(text.split())),
        sum(c.isdigit() for c in text) / max(length, 1),
        float(text.count("+")),
        float(text.count("*")),
        float(sum(text.count(marker) for marker in (chr(96) * 3, "def ", "class ", "import "))),
        float(sum(t.count("\n") + 1 for t in texts)),
    ]


def extractor_digest(extractor: Callable[[dict[str, object]], list[float]]) -> str:
    """Bind the feature schema to the live extractor, not a startup snapshot.

    The cache key is the code object. Assigning ``__code__`` after the first
    call misses that entry and hashes the bytecode that will actually run.
    """
    code = getattr(extractor, "__code__", None)
    if not isinstance(code, CodeType):
        raise ValueError("Cannot identify the feature extractor implementation.")
    return _extractor_digest_for_code(code)


@lru_cache(maxsize=4)
def _extractor_digest_for_code(code: CodeType) -> str:
    try:
        source = getsource(code)
    except (OSError, TypeError) as exc:
        raise ValueError("Cannot identify the feature extractor implementation.") from exc
    return content_hash(
        {"names": FEATURE_NAMES, "source": source, "bytecode": code.co_code.hex()}
    )
