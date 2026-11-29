"""Small local prompt features; never uses outputs, labels or provider calls."""

from collections.abc import Callable

from certiroute.provenance import digest_function

FEATURE_NAMES = (
    "characters",
    "words",
    "digit_fraction",
    "plus_signs",
    "multiply_signs",
    "code_markers",
    "lines",
)


def extract_features(
    request: dict[str, object],
    *,
    _sum: Callable[..., object] = sum,
    _map: Callable[..., object] = map,
    _len: Callable[..., int] = len,
    _isinstance: Callable[..., bool] = isinstance,
    _float: Callable[..., float] = float,
    _max: Callable[..., object] = max,
    _chr: Callable[[int], str] = chr,
    _list: type[list[object]] = list,
    _dict: type[dict[object, object]] = dict,
    _str: type[str] = str,
    _error: type[ValueError] = ValueError,
) -> list[float]:
    """Count the live prompt.

    Arithmetic and type checks are default arguments, bound when this function
    was defined. A later assignment to ``sum`` or ``len`` on this module, or
    on ``builtins``, is not what the call runs.
    """
    raw_messages = request.get("messages")
    if not _isinstance(raw_messages, _list) or not raw_messages:
        raise _error("Expected a nonempty messages list.")
    texts: list[str] = []
    # The bound checkers are what actually run. mypy does not treat them as
    # isinstance, so the ignores below are the narrowing it will not do itself.
    for message in raw_messages:  # type: ignore[attr-defined]
        if not _isinstance(message, _dict):
            raise _error("Features require text-only messages.")
        content = message.get("content")
        if not _isinstance(content, _str):
            raise _error("Features require text-only messages.")
        texts.append(content)
    length = _sum(_map(_len, texts))
    text = "\n".join(texts)
    digits = _sum(character.isdigit() for character in text)
    markers = _sum(text.count(marker) for marker in (_chr(96) * 3, "def ", "class ", "import "))
    lines = _sum(item.count("\n") + 1 for item in texts)
    return [
        _float(length),
        _float(_len(text.split())),
        digits / _max(length, 1),  # type: ignore[operator]
        _float(text.count("+")),
        _float(text.count("*")),
        _float(markers),
        _float(lines),
    ]


def extractor_digest(extractor: Callable[[dict[str, object]], list[float]]) -> str:
    """Bind the feature schema to the live extractor and its bound callables.

    The cache key is the code object plus those bindings. Assigning ``__code__``
    or replacing a default misses the warm entry and is hashed again. Renaming
    a global in ``co_names`` changes the digest, so the stored certificate misses.
    """
    return digest_function(
        extractor,
        "feature extractor implementation",
        {"schema": list(FEATURE_NAMES)},
    )
