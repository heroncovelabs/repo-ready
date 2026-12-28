"""Canonical, deterministic JSON serialization with SHA-256 digests (d28c-069).

``canonicalize`` turns a nested structure of ``dict`` / ``list`` / ``str`` /
``int`` / ``float`` / ``bool`` / ``None`` values into canonical UTF-8 JSON
bytes:

* object keys are sorted by code point and must be ``str``;
* separators are ``,`` and ``:`` with no insignificant whitespace;
* non-ASCII text is escaped (``\\uXXXX``), so the output is pure ASCII;
* floats must be finite; ``NaN``, ``Infinity`` and ``-Infinity`` are rejected;
  ``-0.0`` is written as ``0.0``;
* integers are written exactly (never converted to float).

Malformed input is rejected with :class:`TypeError` for values of the wrong
type and :class:`ValueError` for values of the right type that cannot be
represented canonically (non-finite floats, lone surrogates, reference cycles,
nesting deeper than :data:`MAX_DEPTH`).  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "CanonicalJSON",
    "canonical_json_bytes",
    "canonical_sha256",
    "canonicalize",
]

#: Maximum nesting depth of dicts and lists accepted by the serializer.
MAX_DEPTH = 100

_HEX_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CanonicalJSON:
    """Canonical JSON payload together with its SHA-256 hex digest."""

    data: bytes
    sha256: str

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise TypeError("CanonicalJSON.data must be bytes")
        if type(self.sha256) is not str or not _HEX_DIGEST_RE.fullmatch(self.sha256):
            raise ValueError("CanonicalJSON.sha256 must be 64 lowercase hex characters")
        if hashlib.sha256(self.data).hexdigest() != self.sha256:
            raise ValueError("CanonicalJSON.sha256 does not match data")


def _normalize(value: Any, depth: int, stack: set[int]) -> Any:
    """Return a plain-typed copy of ``value`` after validating every node."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float is not allowed in canonical JSON")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("string contains lone surrogate code points") from exc
        return str(value)
    if isinstance(value, (dict, list)):
        marker = id(value)
        if marker in stack:
            raise ValueError("reference cycle is not allowed in canonical JSON")
        if depth >= MAX_DEPTH:
            raise ValueError(f"nesting deeper than {MAX_DEPTH} levels")
        stack.add(marker)
        try:
            if isinstance(value, dict):
                result: dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"object keys must be str, got {type(key).__name__}"
                        )
                    normalized_key = _normalize(key, depth + 1, stack)
                    result[normalized_key] = _normalize(item, depth + 1, stack)
                return result
            return [_normalize(item, depth + 1, stack) for item in value]
        finally:
            stack.discard(marker)
    raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize ``value`` to canonical UTF-8 (ASCII) JSON bytes.

    Raises:
        TypeError: a value or object key has an unsupported type.
        ValueError: a value cannot be represented canonically.
    """
    normalized = _normalize(value, 0, set())
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return text.encode("ascii")


def canonicalize(value: Any) -> CanonicalJSON:
    """Return the canonical bytes of ``value`` and their SHA-256 digest."""
    data = canonical_json_bytes(value)
    return CanonicalJSON(data=data, sha256=hashlib.sha256(data).hexdigest())


def canonical_sha256(value: Any) -> str:
    """Return the lowercase SHA-256 hex digest of the canonical form of ``value``."""
    return canonicalize(value).sha256
