"""Canonical deterministic JSON serialization with SHA-256 digests (variant d28c-019).

Standard library only. Accepted values: ``dict`` (with ``str`` keys), ``list`` and
``tuple`` (both encoded as arrays), ``str``, ``int``, finite ``float``, ``bool`` and
``None``. Anything else is rejected with ``TypeError``; NaN, infinities, cycles,
over-deep nesting and integers too large for the JSON codec are rejected with
``CanonicalJSONError`` (a ``ValueError``).

Canonical form: object keys sorted by code point, no insignificant whitespace,
ASCII-only output (non-ASCII escaped), ``-0.0`` normalised to ``0.0``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalJSONError",
    "CanonicalDigest",
    "canonical_dumps",
    "canonical_sha256",
    "build_canonical",
]

DEFAULT_MAX_DEPTH = 64


class CanonicalJSONError(ValueError):
    """Raised for values that cannot be canonicalised (non-finite floats, cycles, depth)."""


@dataclass(frozen=True)
class CanonicalDigest:
    """Canonical JSON bytes together with their lowercase hex SHA-256 digest."""

    canonical_json: bytes
    sha256_hex: str

    def __post_init__(self) -> None:
        if type(self.canonical_json) is not bytes:
            raise TypeError("canonical_json must be bytes")
        if type(self.sha256_hex) is not str:
            raise TypeError("sha256_hex must be str")
        if len(self.sha256_hex) != 64 or any(c not in "0123456789abcdef" for c in self.sha256_hex):
            raise ValueError("sha256_hex must be 64 lowercase hex characters")


def _check_max_depth(max_depth: Any) -> int:
    if type(max_depth) is not int:
        raise TypeError("max_depth must be an int")
    if max_depth < 1:
        raise ValueError("max_depth must be >= 1")
    return max_depth


def _normalise(value: Any, depth: int, max_depth: int, stack: set[int]) -> Any:
    """Return a copy of ``value`` built only from JSON-safe types, validating every node."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(f"non-finite float is not allowed: {value!r}")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, (dict, list, tuple)):
        if depth >= max_depth:
            raise CanonicalJSONError(f"nesting depth exceeds max_depth={max_depth}")
        ident = id(value)
        if ident in stack:
            raise CanonicalJSONError("cyclic reference is not allowed")
        stack.add(ident)
        try:
            if isinstance(value, dict):
                out: dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError(f"object keys must be str, got {type(key).__name__}")
                    out[str(key)] = _normalise(item, depth + 1, max_depth, stack)
                return out
            return [_normalise(item, depth + 1, max_depth, stack) for item in value]
        finally:
            stack.discard(ident)
    raise TypeError(f"unsupported type for canonical JSON: {type(value).__name__}")


def canonical_dumps(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Serialize ``value`` to canonical UTF-8 (ASCII) JSON bytes.

    Raises ``TypeError`` for unsupported types or non-str object keys, and
    ``CanonicalJSONError`` for NaN/Infinity, cycles, depth above ``max_depth``
    or integers the JSON codec refuses to render.
    """
    limit = _check_max_depth(max_depth)
    normalised = _normalise(value, 0, limit, set())
    try:
        text = json.dumps(
            normalised,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except ValueError as exc:  # e.g. int exceeding the interpreter's digit limit
        raise CanonicalJSONError(f"value cannot be rendered as JSON: {exc}") from exc
    return text.encode("ascii")


def build_canonical(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDigest:
    """Return the canonical bytes of ``value`` together with their SHA-256 hex digest."""
    payload = canonical_dumps(value, max_depth=max_depth)
    return CanonicalDigest(canonical_json=payload, sha256_hex=hashlib.sha256(payload).hexdigest())


def canonical_sha256(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical JSON of ``value``."""
    return build_canonical(value, max_depth=max_depth).sha256_hex
