"""Canonical deterministic JSON serialization with SHA-256 digests (variant d28c-049).

``canonical_json_bytes`` turns nested dicts and lists into a single byte string
that depends only on the data, never on insertion order: object keys are sorted
by code point, separators carry no whitespace, and strings are emitted as UTF-8
without ``\\u`` escapes for non-ASCII text.  ``NaN`` and infinite floats are
rejected, as are integers outside the I-JSON safe range (``|n| <= 2**53 - 1``),
so that every conforming reader reads the same value back.

Accepted value types are exact instances of ``dict`` (string keys only),
``list``/``tuple`` (encoded as arrays), ``str``, ``int``, ``float``, ``bool``
and ``None``.  Subclasses are refused rather than silently coerced.  Cyclic
structures and nesting deeper than ``max_depth`` are rejected.

Wrong types raise :class:`TypeError`; wrong values (non-finite floats, unsafe
integers, lone surrogates, cycles, excessive depth, bad ``max_depth``) raise
:class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "MAX_SAFE_INTEGER",
    "CanonicalDocument",
    "canonical_document",
    "canonical_json_bytes",
    "canonical_json_sha256",
]

MAX_SAFE_INTEGER = 2**53 - 1
DEFAULT_MAX_DEPTH = 64
_MAX_DEPTH_LIMIT = 1000


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    payload: bytes
    sha256: str


def _check_max_depth(max_depth: Any) -> int:
    if type(max_depth) is not int:
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if not 1 <= max_depth <= _MAX_DEPTH_LIMIT:
        raise ValueError(f"max_depth must be between 1 and {_MAX_DEPTH_LIMIT}")
    return max_depth


def _check_text(text: str, where: str) -> None:
    for ch in text:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            raise ValueError(f"{where} contains a lone surrogate, which is not valid Unicode")


def _normalize(value: Any, depth: int, max_depth: int, active: set[int]) -> Any:
    if depth > max_depth:
        raise ValueError(f"value nested deeper than max_depth={max_depth}")
    kind = type(value)
    if value is None or kind is bool or kind is str:
        if kind is str:
            _check_text(value, "string")
        return value
    if kind is int:
        if not -MAX_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER:
            raise ValueError("integer outside the safe range -(2**53-1)..(2**53-1)")
        return value
    if kind is float:
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("NaN and infinity are not allowed in canonical JSON")
        return 0.0 if value == 0.0 else value  # -0.0 and 0.0 are the same value
    if kind is list or kind is tuple:
        marker = id(value)
        if marker in active:
            raise ValueError("cyclic structure cannot be serialized")
        active.add(marker)
        try:
            return [_normalize(item, depth + 1, max_depth, active) for item in value]
        finally:
            active.discard(marker)
    if kind is dict:
        marker = id(value)
        if marker in active:
            raise ValueError("cyclic structure cannot be serialized")
        active.add(marker)
        try:
            out: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise TypeError(f"object keys must be str, not {type(key).__name__}")
                _check_text(key, "object key")
                out[key] = _normalize(item, depth + 1, max_depth, active)
            return out
        finally:
            active.discard(marker)
    raise TypeError(f"unsupported type for canonical JSON: {kind.__name__}")


def canonical_json_bytes(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Serialize ``value`` to canonical UTF-8 JSON bytes.

    Identical data always yields identical bytes: keys are sorted, there is no
    insignificant whitespace, and ``-0.0`` is written as ``0.0``.
    """
    limit = _check_max_depth(max_depth)
    normalized = _normalize(value, 1, limit, set())
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_document(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` together with their SHA-256 digest."""
    payload = canonical_json_bytes(value, max_depth=max_depth)
    return CanonicalDocument(payload=payload, sha256=hashlib.sha256(payload).hexdigest())


def canonical_json_sha256(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical JSON of ``value``."""
    return canonical_document(value, max_depth=max_depth).sha256
