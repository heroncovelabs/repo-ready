"""Canonical, deterministic JSON serialization with SHA-256 digests (variant d28c-109).

:func:`canonicalize` turns a nested structure of dicts, lists, tuples,
strings, integers, finite floats, booleans and ``None`` into a
:class:`CanonicalJSON` value: UTF-8/ASCII JSON bytes with sorted object keys,
no insignificant whitespace, and the SHA-256 hex digest of those bytes.

Inputs are validated strictly. Subclasses of the accepted types (for example
``IntEnum`` or ``str`` subclasses), non-string mapping keys, ``NaN``,
``Infinity``, lone surrogates, sets, bytes and other objects are rejected with
:class:`CanonicalJSONError`. Reference cycles and nesting deeper than
``max_depth`` are rejected as well. The module uses only the standard library.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalJSON",
    "CanonicalJSONError",
    "canonical_bytes",
    "canonicalize",
    "sha256_hex",
]

DEFAULT_MAX_DEPTH = 64
"""Default maximum nesting depth of containers."""

_SCALAR_TYPES = (str, int, float, bool, type(None))


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalJSON:
    """Canonical JSON payload together with its SHA-256 digest."""

    payload: bytes
    sha256: str

    def __post_init__(self) -> None:
        if type(self.payload) is not bytes:
            raise CanonicalJSONError("payload must be bytes")
        if type(self.sha256) is not str or len(self.sha256) != 64:
            raise CanonicalJSONError("sha256 must be a 64-character hex string")
        if self.sha256 != sha256_hex(self.payload):
            raise CanonicalJSONError("sha256 does not match payload")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of ``data``."""
    if type(data) is not bytes:
        raise CanonicalJSONError("data must be bytes")
    return hashlib.sha256(data).hexdigest()


def _check_max_depth(max_depth: Any) -> int:
    if type(max_depth) is not int:
        raise CanonicalJSONError("max_depth must be an int")
    if max_depth < 0:
        raise CanonicalJSONError("max_depth must be non-negative")
    return max_depth


def _normalize(value: Any, depth: int, max_depth: int, stack: set[int]) -> Any:
    kind = type(value)
    if value is None or kind is bool or kind is str or kind is int:
        if kind is str:
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CanonicalJSONError("string is not valid Unicode") from exc
        return value
    if kind is float:
        if not math.isfinite(value):
            raise CanonicalJSONError("NaN and Infinity are not allowed")
        # Normalize negative zero so that equal values serialize identically.
        return 0.0 if value == 0.0 else value
    if kind is dict or kind is list or kind is tuple:
        if depth >= max_depth:
            raise CanonicalJSONError(f"nesting depth exceeds {max_depth}")
        ident = id(value)
        if ident in stack:
            raise CanonicalJSONError("reference cycle detected")
        stack.add(ident)
        try:
            if kind is dict:
                out: dict[str, Any] = {}
                for key, item in value.items():
                    if type(key) is not str:
                        raise CanonicalJSONError(
                            f"object keys must be str, not {type(key).__name__}"
                        )
                    _normalize(key, depth + 1, max_depth, stack)
                    out[key] = _normalize(item, depth + 1, max_depth, stack)
                return out
            return [_normalize(item, depth + 1, max_depth, stack) for item in value]
        finally:
            stack.discard(ident)
    raise CanonicalJSONError(f"unsupported type: {kind.__name__}")


def canonical_bytes(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Serialize ``value`` to canonical JSON bytes.

    Object keys are sorted by code point, separators carry no whitespace and
    non-ASCII characters are escaped, so the output is ASCII and depends only
    on the value. Raises :class:`CanonicalJSONError` for invalid input.
    """
    limit = _check_max_depth(max_depth)
    normalized = _normalize(value, 0, limit, set())
    try:
        text = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (ValueError, OverflowError, RecursionError, TypeError) as exc:
        raise CanonicalJSONError(f"cannot serialize value: {exc}") from exc
    return text.encode("ascii")


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalJSON:
    """Return the canonical JSON payload of ``value`` and its SHA-256 digest."""
    payload = canonical_bytes(value, max_depth=max_depth)
    return CanonicalJSON(payload=payload, sha256=sha256_hex(payload))
