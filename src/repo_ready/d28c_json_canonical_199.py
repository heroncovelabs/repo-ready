"""Serialize nested JSON-compatible values into canonical bytes (variant d28c-199).

``canonicalize`` validates a value built from ``dict``, ``list``, ``tuple``,
``str``, ``int``, ``float``, ``bool`` and ``None`` and encodes it as compact
UTF-8 JSON with object keys sorted, so equal inputs always yield identical
bytes regardless of dict insertion order.  ``canonical_digest`` returns the
SHA-256 hex digest of those bytes and ``canonicalize_with_digest`` returns both
as a ``CanonicalJson`` record.

Validation is strict: non-string keys, NaN or infinite floats, strings that
cannot be encoded as UTF-8 (lone surrogates), unsupported types, reference
cycles and nesting deeper than ``max_depth`` raise ``CanonicalJsonError``
naming the offending location as a JSON-pointer-like path.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

DEFAULT_MAX_DEPTH = 64

JsonValue = dict[str, "JsonValue"] | list["JsonValue"] | tuple["JsonValue", ...] | str | int | float | bool | None


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized as canonical JSON."""


@dataclass(frozen=True)
class CanonicalJson:
    """Canonical JSON encoding of a value and the SHA-256 hex digest of it."""

    data: bytes
    sha256: str


def canonicalize(value: JsonValue, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise CanonicalJsonError("max_depth must be a non-negative integer")
    _validate(value, "$", 0, max_depth, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        check_circular=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: JsonValue, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def canonicalize_with_digest(value: JsonValue, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalJson:
    """Return the canonical encoding of ``value`` together with its digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalJson(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(value: object, path: str, depth: int, max_depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: NaN and Infinity are not allowed")
        return
    if isinstance(value, str):
        _check_utf8(value, path)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJsonError(f"{path}: unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJsonError(f"{path}: nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise CanonicalJsonError(f"{path}: reference cycle detected")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(f"{path}: object keys must be str, got {type(key).__name__}")
            _check_utf8(key, path)
            _validate(item, f"{path}/{key}", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}/{index}", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_utf8(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise CanonicalJsonError(f"{path}: string is not valid UTF-8") from None
