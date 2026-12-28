"""Canonical, deterministic JSON serialization with SHA-256 digests (variant d28c-129).

``canonical_json_bytes`` turns a nested structure of dicts, lists, tuples,
strings, integers, finite floats, booleans and ``None`` into UTF-8 JSON bytes
with object keys sorted by code point, no insignificant whitespace and no
ASCII escaping of non-ASCII text.  Equal inputs therefore always yield
byte-identical output, regardless of dict insertion order.

The input is validated strictly before serialization: object keys must be
strings, floats must be finite (NaN and Infinity are rejected), strings must
be encodable as UTF-8 (no lone surrogates), containers may not be nested
deeper than :data:`MAX_DEPTH` and may not reference themselves.  Every
problem is reported as a :class:`CanonicalJSONError` naming the offending
location as a JSON-pointer-like path.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "CanonicalDocument",
    "CanonicalJSONError",
    "canonical_digest",
    "canonical_json_bytes",
    "canonicalize",
]

MAX_DEPTH = 128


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
        """The canonical JSON as a ``str``."""
        return self.data.decode("utf-8")


def _child_path(path: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


def _validate(value: object, path: str, depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(path, f"non-finite float {value!r} is not allowed")
        return
    if isinstance(value, str):
        _validate_text(value, path, "string")
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJSONError(path, f"unsupported type {type(value).__name__}")

    if depth >= MAX_DEPTH:
        raise CanonicalJSONError(path, f"nesting exceeds maximum depth of {MAX_DEPTH}")
    if id(value) in active:
        raise CanonicalJSONError(path, "circular reference detected")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJSONError(
                    path, f"object key {key!r} must be str, not {type(key).__name__}"
                )
            child = _child_path(path, key)
            _validate_text(key, child, "object key")
            _validate(item, child, depth + 1, active)
    else:
        for index, item in enumerate(value):
            _validate(item, _child_path(path, index), depth + 1, active)
    active.remove(id(value))


def _validate_text(text: str, path: str, kind: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(path, f"{kind} is not valid UTF-8 text") from exc


def canonical_json_bytes(value: object) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises :class:`CanonicalJSONError` when ``value`` is not representable.
    """
    _validate(value, "", 0, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: object) -> str:
    """Return the lowercase hex SHA-256 digest of ``value``'s canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def canonicalize(value: object) -> CanonicalDocument:
    """Return the canonical JSON bytes of ``value`` with their SHA-256 digest."""
    data = canonical_json_bytes(value)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())
