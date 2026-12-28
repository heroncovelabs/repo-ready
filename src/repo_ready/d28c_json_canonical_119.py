"""Serialize nested Python data into canonical, deterministic JSON bytes.

Pure standard library (variant d28c-119).  :func:`canonicalize` accepts JSON
compatible values built from:

- ``dict`` with ``str`` keys (emitted sorted by key code point);
- ``list`` or ``tuple`` (emitted as JSON arrays in their given order);
- ``str``, ``int``, ``bool`` and ``None``;
- finite ``float`` (``NaN`` and ``Infinity`` are rejected, ``-0.0`` becomes ``0.0``).

The output is compact UTF-8 JSON with no insignificant whitespace, so equal
inputs always produce identical bytes and therefore identical SHA-256 digests.
Anything else (non-string keys, sets, bytes, cycles, lone surrogates or nesting
deeper than ``max_depth``) raises :class:`CanonicalJSONError` naming the path
of the offending value, e.g. ``$.items[2]``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalDocument",
    "CanonicalJSONError",
    "canonical_digest",
    "canonical_document",
    "canonicalize",
]

#: Maximum container nesting accepted unless overridden.
DEFAULT_MAX_DEPTH = 64


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise CanonicalJSONError(f"max_depth must be a non-negative int, got {max_depth!r}")
    normalized = _normalize(value, "$", 0, max_depth, set())
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def canonical_document(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDocument:
    """Return the canonical encoding of ``value`` and its SHA-256 digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _normalize(value: Any, path: str, depth: int, max_depth: int, active: set[int]) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(f"{path}: non-finite float {value!r} is not allowed")
        return value + 0.0  # folds -0.0 into 0.0
    if isinstance(value, str):
        _check_encodable(value, path)
        return value
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJSONError(f"{path}: unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJSONError(f"{path}: nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise CanonicalJSONError(f"{path}: circular reference")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise CanonicalJSONError(f"{path}: key {key!r} is not a str")
                _check_encodable(key, path)
                result[key] = _normalize(item, f"{path}.{key}", depth + 1, max_depth, active)
            return result
        return [
            _normalize(item, f"{path}[{index}]", depth + 1, max_depth, active)
            for index, item in enumerate(value)
        ]
    finally:
        active.discard(id(value))


def _check_encodable(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(f"{path}: string is not valid UTF-8 ({exc.reason})") from None
