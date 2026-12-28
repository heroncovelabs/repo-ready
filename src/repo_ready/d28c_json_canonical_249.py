"""Canonical, deterministic JSON bytes and SHA-256 digests (variant d28c-249).

``canonicalize`` serializes a tree of JSON-compatible Python values into
compact UTF-8 JSON: object keys sorted by code point, no insignificant
whitespace and non-ASCII text emitted as-is.  Equal inputs therefore always
yield byte-identical output, whatever the insertion order of their dicts.
``canonical_digest`` pairs those bytes with their SHA-256 hex digest.

Validation is strict: only ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys are accepted.  NaN and
infinities, other container types, non-string keys, strings that are not
valid Unicode (lone surrogates), reference cycles and nesting deeper than
:data:`MAX_DEPTH` raise :class:`CanonicalJSONError`.  Only the standard library
is used.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "CanonicalDigest",
    "CanonicalJSONError",
    "canonical_digest",
    "canonicalize",
]

MAX_DEPTH = 64


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""


@dataclass(frozen=True)
class CanonicalDigest:
    """Canonical JSON bytes of a value together with their SHA-256 hex digest."""

    canonical: bytes
    sha256: str


def _validate(value: object, path: str, depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise CanonicalJSONError(f"{path}: string is not valid Unicode") from None
        return
    if not isinstance(value, (list, dict)):
        raise CanonicalJSONError(f"{path}: unsupported type {type(value).__name__}")
    if depth >= MAX_DEPTH:
        raise CanonicalJSONError(f"{path}: nesting exceeds MAX_DEPTH ({MAX_DEPTH})")
    if id(value) in active:
        raise CanonicalJSONError(f"{path}: reference cycle detected")
    active.add(id(value))
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, active)
    else:
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJSONError(
                    f"{path}: object key {key!r} must be str, not {type(key).__name__}"
                )
            _validate(key, f"{path}.<key>", depth + 1, active)
            _validate(item, f"{path}[{key!r}]", depth + 1, active)
    active.remove(id(value))


def canonicalize(value: object) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises :class:`CanonicalJSONError` when ``value`` is not strictly
    JSON-compatible.
    """
    _validate(value, "$", 0, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: object) -> CanonicalDigest:
    """Return the canonical bytes of ``value`` and their SHA-256 hex digest."""
    canonical = canonicalize(value)
    return CanonicalDigest(canonical=canonical, sha256=hashlib.sha256(canonical).hexdigest())
