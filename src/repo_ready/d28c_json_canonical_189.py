"""Canonical deterministic JSON serialization with SHA-256 digests (variant d28c-189).

Nested Python values built from ``dict`` (string keys only), ``list`` /
``tuple``, ``str``, ``int``, ``float``, ``bool`` and ``None`` are encoded to a
single byte sequence that does not depend on insertion order, whitespace or
the Python version:

* object keys are sorted by Unicode code point;
* separators are ``,`` and ``:`` with no whitespace;
* strings are escaped with ``ensure_ascii`` so the output is pure ASCII;
* ``NaN``, ``Infinity`` and ``-Infinity`` are rejected;
* integers must lie within the I-JSON safe range ``[-(2**53 - 1), 2**53 - 1]``
  so every conforming JSON parser reads them back exactly.

Only the standard library is used.  Validation errors name the problem but
never echo the offending value.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

VARIANT = "d28c-189"

MAX_DEPTH = 64
MAX_SAFE_INTEGER = 2**53 - 1
MIN_SAFE_INTEGER = -(2**53 - 1)

_HEX64_RE = re.compile(r"[0-9a-f]{64}")


def _validate(value: Any, depth: int, active: set[int]) -> None:
    """Check ``value`` recursively; raise TypeError or ValueError on bad input."""
    if depth > MAX_DEPTH:
        raise ValueError(f"nesting depth exceeds {MAX_DEPTH}")
    kind = type(value)
    if kind is bool or value is None or kind is str:
        return
    if kind is int:
        if not MIN_SAFE_INTEGER <= value <= MAX_SAFE_INTEGER:
            raise ValueError("integer outside the I-JSON safe range")
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite float (NaN or Infinity) is not allowed")
        return
    if kind is dict or kind is list or kind is tuple:
        marker = id(value)
        if marker in active:
            raise ValueError("circular reference is not allowed")
        active.add(marker)
        try:
            if kind is dict:
                for key in value:
                    if type(key) is not str:
                        raise TypeError(
                            f"object keys must be str, got {type(key).__name__}"
                        )
                for item in value.values():
                    _validate(item, depth + 1, active)
            else:
                for item in value:
                    _validate(item, depth + 1, active)
        finally:
            active.discard(marker)
        return
    raise TypeError(f"unsupported type for canonical JSON: {kind.__name__}")


def canonical_dumps(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises:
        TypeError: a value or object key has an unsupported type.
        ValueError: a float is NaN/Infinity, an integer is outside the safe
            range, the nesting is deeper than ``MAX_DEPTH``, or the structure
            is circular.
    """
    _validate(value, 0, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return text.encode("ascii")


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data`` bytes."""
    if type(data) is not bytes:
        raise TypeError("data must be bytes")
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(value: Any) -> str:
    """Return the SHA-256 hex digest of the canonical encoding of ``value``."""
    return sha256_hex(canonical_dumps(value))


@dataclass(frozen=True)
class CanonicalDocument:
    """A canonical JSON payload together with its SHA-256 digest."""

    payload: bytes
    sha256: str

    def __post_init__(self) -> None:
        if type(self.payload) is not bytes:
            raise TypeError("payload must be bytes")
        if type(self.sha256) is not str:
            raise TypeError("sha256 must be str")
        if _HEX64_RE.fullmatch(self.sha256) is None:
            raise ValueError("sha256 must be 64 lowercase hex characters")
        if sha256_hex(self.payload) != self.sha256:
            raise ValueError("sha256 does not match payload")

    def verify(self) -> bool:
        """Return True when the stored digest matches the payload."""
        return sha256_hex(self.payload) == self.sha256


def canonicalize(value: Any) -> CanonicalDocument:
    """Encode ``value`` canonically and bundle the payload with its digest."""
    payload = canonical_dumps(value)
    return CanonicalDocument(payload=payload, sha256=sha256_hex(payload))


def verify_digest(value: Any, expected_sha256: str) -> bool:
    """Return True when ``value`` canonically hashes to ``expected_sha256``.

    Raises:
        TypeError: ``expected_sha256`` is not a str.
        ValueError: ``expected_sha256`` is not 64 lowercase hex characters,
            or ``value`` is not canonically serializable.
    """
    if type(expected_sha256) is not str:
        raise TypeError("expected_sha256 must be str")
    if _HEX64_RE.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be 64 lowercase hex characters")
    return canonical_sha256(value) == expected_sha256


__all__ = [
    "MAX_DEPTH",
    "MAX_SAFE_INTEGER",
    "MIN_SAFE_INTEGER",
    "VARIANT",
    "CanonicalDocument",
    "canonical_dumps",
    "canonical_sha256",
    "canonicalize",
    "sha256_hex",
    "verify_digest",
]
