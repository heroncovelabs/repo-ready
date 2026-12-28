"""Serialize nested JSON-compatible values into canonical bytes (variant d28c-229).

``canonicalize`` turns a tree of dicts, lists/tuples, strings, integers,
finite floats, booleans and ``None`` into deterministic UTF-8 JSON bytes:

- object keys are sorted by Unicode code point;
- no insignificant whitespace (``","`` and ``":"`` separators);
- non-ASCII text is emitted as UTF-8, never as ``\\u`` escapes.

Equal inputs therefore always yield byte-identical output, so
``canonical_digest`` (the SHA-256 of those bytes) can be used as a stable
content fingerprint.  Validation is strict: only the exact built-in types above
are accepted (no subclasses), object keys must be strings, NaN and infinities
are rejected, strings must be encodable as UTF-8 (no lone surrogates), and
reference cycles are refused.  Every failure raises ``CanonicalJSONError``
whose ``path`` locates the offending value, e.g. ``$.items[2].price``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

JSONValue = (
    None
    | bool
    | int
    | float
    | str
    | list["JSONValue"]
    | tuple["JSONValue", ...]
    | dict[str, "JSONValue"]
)

ROOT_PATH = "$"


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their lowercase hex SHA-256 digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        """The canonical JSON decoded as a ``str``."""
        return self.data.decode("utf-8")


def canonicalize(value: JSONValue) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``."""
    _validate(value, ROOT_PATH, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: JSONValue) -> str:
    """Return the lowercase hex SHA-256 digest of ``canonicalize(value)``."""
    return hashlib.sha256(canonicalize(value)).hexdigest()


def encode(value: JSONValue) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` and their SHA-256 digest."""
    data = canonicalize(value)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(value: object, path: str, active: set[int]) -> None:
    kind = type(value)
    if kind is str:
        _check_text(value, path)  # type: ignore[arg-type]
        return
    if kind is type(None) or kind is bool:
        return
    if kind is int:
        try:
            repr(value)
        except ValueError as exc:  # exceeds sys.get_int_max_str_digits()
            raise CanonicalJSONError(path, "integer has too many digits") from exc
        return
    if kind is float:
        if not math.isfinite(value):  # type: ignore[arg-type]
            raise CanonicalJSONError(path, f"non-finite float {value!r} is not allowed")
        return
    if kind is dict or kind is list or kind is tuple:
        if id(value) in active:
            raise CanonicalJSONError(path, "reference cycle detected")
        active.add(id(value))
        if kind is dict:
            for key, item in value.items():  # type: ignore[attr-defined]
                if type(key) is not str:
                    raise CanonicalJSONError(path, f"object key must be str, got {type(key).__name__}")
                _check_text(key, path)
                _validate(item, f"{path}.{key}", active)
        else:
            for index, item in enumerate(value):  # type: ignore[call-overload]
                _validate(item, f"{path}[{index}]", active)
        active.discard(id(value))
        return
    raise CanonicalJSONError(path, f"unsupported type {kind.__name__}")


def _check_text(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(path, "string is not valid UTF-8 (lone surrogate)") from exc
