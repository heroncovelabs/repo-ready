"""Canonical, deterministic JSON serialisation with SHA-256 digests (d28c-039).

Pure standard library.  :func:`canonical_json_bytes` turns nested Python
values into a single canonical byte string:

- mapping keys must be strings and are emitted in sorted order;
- lists and tuples become JSON arrays, in their given order;
- separators carry no whitespace and non-ASCII text is escaped, so the same
  logical value always yields the same bytes;
- ``NaN``, ``Infinity`` and ``-Infinity`` are rejected, and ``-0.0`` is
  normalised to ``0.0``;
- only ``None``, ``bool``, ``int``, finite ``float``, ``str``, ``dict``,
  ``list`` and ``tuple`` are accepted; anything else (sets, bytes, objects)
  raises :class:`TypeError`;
- cyclic structures and nesting deeper than :data:`MAX_DEPTH` raise
  :class:`ValueError`.

:func:`canonicalize` wraps the bytes and their SHA-256 hex digest in the
frozen :class:`CanonicalJson` dataclass.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "CanonicalJson",
    "canonical_json_bytes",
    "canonicalize",
    "sha256_hex",
]

MAX_DEPTH = 128


@dataclass(frozen=True)
class CanonicalJson:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("data must be bytes")
        if not isinstance(self.sha256, str):
            raise TypeError("sha256 must be a str")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("sha256 must be 64 lowercase hex characters")


def _normalise(value: Any, depth: int, stack: set[int]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN and Infinity are not allowed in canonical JSON")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, (dict, list, tuple)):
        marker = id(value)
        if marker in stack:
            raise ValueError("cyclic structures are not allowed in canonical JSON")
        stack.add(marker)
        try:
            if isinstance(value, dict):
                result: dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"mapping keys must be str, got {type(key).__name__}"
                        )
                    result[str(key)] = _normalise(item, depth + 1, stack)
                return result
            return [_normalise(item, depth + 1, stack) for item in value]
        finally:
            stack.discard(marker)
    raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises :class:`TypeError` for unsupported types or non-string keys and
    :class:`ValueError` for non-finite floats, cycles, excessive nesting or
    integers too large to convert to text.
    """
    normalised = _normalise(value, 0, set())
    try:
        text = json.dumps(
            normalised,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except ValueError as exc:
        raise ValueError(f"value cannot be serialised canonically: {exc}") from exc
    return text.encode("ascii")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")
    return hashlib.sha256(bytes(data)).hexdigest()


def canonicalize(value: Any) -> CanonicalJson:
    """Serialise ``value`` canonically and return bytes plus SHA-256 digest."""
    data = canonical_json_bytes(value)
    return CanonicalJson(data=data, sha256=sha256_hex(data))
