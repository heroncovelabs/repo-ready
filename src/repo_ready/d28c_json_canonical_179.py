"""Canonical JSON serialization with SHA-256 digests (variant d28c-179).

Pure standard library.  :func:`canonical_bytes` turns a nested structure of
``dict`` / ``list`` / ``tuple`` / ``str`` / ``int`` / ``float`` / ``bool`` /
``None`` values into deterministic UTF-8 JSON bytes:

- object keys are sorted by code point and must all be ``str``;
- no insignificant whitespace; non-ASCII text is escaped (``ensure_ascii``);
- floats must be finite (``NaN`` and infinities are rejected) and ``-0.0``
  is written as ``0.0`` so equal values always produce equal bytes;
- containers that refer back to themselves, and nesting deeper than
  ``max_depth``, are rejected.

:func:`canonical_document` returns a :class:`CanonicalDocument` holding the
bytes and their SHA-256 hex digest.

Errors:

- :class:`CanonicalJSONError` (a ``ValueError``) for values that are the
  right type but not representable: non-finite floats, cycles, excessive
  depth, oversized integers.
- ``TypeError`` for unsupported value types, non-``str`` keys, and wrong
  argument types.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "MAX_DEPTH_LIMIT",
    "CanonicalDocument",
    "CanonicalJSONError",
    "canonical_bytes",
    "canonical_document",
    "canonical_sha256",
    "canonical_text",
]

DEFAULT_MAX_DEPTH = 64
MAX_DEPTH_LIMIT = 200

_HEX64 = re.compile(r"[0-9a-f]{64}")


class CanonicalJSONError(ValueError):
    """A value has a supported type but cannot be canonicalized."""


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise TypeError("CanonicalDocument.data must be bytes")
        if type(self.sha256) is not str:
            raise TypeError("CanonicalDocument.sha256 must be str")
        if not _HEX64.fullmatch(self.sha256):
            raise ValueError("CanonicalDocument.sha256 must be 64 lowercase hex digits")
        if hashlib.sha256(self.data).hexdigest() != self.sha256:
            raise ValueError("CanonicalDocument.sha256 does not match data")


def _check_max_depth(max_depth: Any) -> int:
    if type(max_depth) is not int:
        raise TypeError("max_depth must be an int")
    if not 1 <= max_depth <= MAX_DEPTH_LIMIT:
        raise ValueError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")
    return max_depth


def _encode_float(value: float) -> str:
    if not math.isfinite(value):
        raise CanonicalJSONError(f"non-finite float is not allowed: {value!r}")
    if value == 0.0:
        return "0.0"
    return repr(float(value))


def _encode(value: Any, depth: int, max_depth: int, active: set[int], out: list[str]) -> None:
    if value is None:
        out.append("null")
    elif value is True:
        out.append("true")
    elif value is False:
        out.append("false")
    elif isinstance(value, int):
        try:
            out.append(int.__repr__(int(value)))
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise CanonicalJSONError(f"integer cannot be serialized: {exc}") from None
    elif isinstance(value, float):
        out.append(_encode_float(value))
    elif isinstance(value, str):
        out.append(json.dumps(str(value), ensure_ascii=True))
    elif isinstance(value, dict):
        _encode_dict(value, depth, max_depth, active, out)
    elif isinstance(value, (list, tuple)):
        _encode_list(value, depth, max_depth, active, out)
    else:
        raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def _enter(value: Any, depth: int, max_depth: int, active: set[int]) -> None:
    if depth + 1 > max_depth:
        raise CanonicalJSONError(f"nesting deeper than max_depth={max_depth}")
    if id(value) in active:
        raise CanonicalJSONError("circular reference is not allowed")
    active.add(id(value))


def _encode_dict(value: dict, depth: int, max_depth: int, active: set[int], out: list[str]) -> None:
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"object keys must be str, got {type(key).__name__}")
    _enter(value, depth, max_depth, active)
    out.append("{")
    for index, key in enumerate(sorted(value)):
        if index:
            out.append(",")
        out.append(json.dumps(str(key), ensure_ascii=True))
        out.append(":")
        _encode(value[key], depth + 1, max_depth, active, out)
    out.append("}")
    active.discard(id(value))


def _encode_list(value: list | tuple, depth: int, max_depth: int, active: set[int], out: list[str]) -> None:
    _enter(value, depth, max_depth, active)
    out.append("[")
    for index, item in enumerate(value):
        if index:
            out.append(",")
        _encode(item, depth + 1, max_depth, active, out)
    out.append("]")
    active.discard(id(value))


def canonical_text(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the canonical JSON text for ``value``."""
    depth_limit = _check_max_depth(max_depth)
    out: list[str] = []
    _encode(value, 0, depth_limit, set(), out)
    return "".join(out)


def canonical_bytes(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes."""
    return canonical_text(value, max_depth=max_depth).encode("utf-8")


def canonical_sha256(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical bytes of ``value``."""
    return hashlib.sha256(canonical_bytes(value, max_depth=max_depth)).hexdigest()


def canonical_document(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` with their SHA-256 digest."""
    data = canonical_bytes(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())
