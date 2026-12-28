"""Serialize nested Python data into canonical, deterministic JSON bytes.

Pure standard library (variant d28c-139).  :func:`canonicalize` accepts JSON
compatible values only:

- ``None``, ``bool``, ``int``, ``str`` and finite ``float`` scalars;
- ``list`` or ``tuple`` arrays;
- mappings whose keys are all ``str``.

Anything else is rejected with :class:`CanonicalJSONError`, including
``NaN``/``Infinity``, non-string keys, strings that are not valid Unicode
(lone surrogates), self-referencing containers and nesting deeper than
``max_depth``.

The output is UTF-8 encoded JSON with object keys sorted by code point, no
insignificant whitespace and non-ASCII characters left unescaped, so equal
inputs always produce identical bytes and identical SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalDigest",
    "CanonicalJSONError",
    "canonical_digest",
    "canonicalize",
    "sha256_hexdigest",
]

#: Maximum container nesting accepted unless the caller overrides it.
DEFAULT_MAX_DEPTH = 64


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalDigest:
    """Canonical JSON bytes of a value together with their SHA-256 digest."""

    canonical: bytes
    sha256: str


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise CanonicalJSONError(f"max_depth must be a non-negative int, got {max_depth!r}")
    normalized = _normalize(value, "$", 0, max_depth, set())
    text = json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return text.encode("utf-8")


def sha256_hexdigest(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the hex SHA-256 digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def canonical_digest(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDigest:
    """Return the canonical bytes of ``value`` and their SHA-256 digest."""
    canonical = canonicalize(value, max_depth=max_depth)
    return CanonicalDigest(canonical=canonical, sha256=hashlib.sha256(canonical).hexdigest())


def _normalize(value: Any, path: str, depth: int, max_depth: int, active: set[int]) -> Any:
    """Validate ``value`` and convert it to plain ``dict``/``list`` containers."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(f"{path}: non-finite float {value!r} is not allowed")
        return value
    if isinstance(value, str):
        _check_text(value, path)
        return value
    if not isinstance(value, (Mapping, list, tuple)):
        raise CanonicalJSONError(f"{path}: unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJSONError(f"{path}: nesting exceeds max_depth {max_depth}")
    marker = id(value)
    if marker in active:
        raise CanonicalJSONError(f"{path}: circular reference detected")
    active.add(marker)
    try:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise CanonicalJSONError(
                        f"{path}: object key {key!r} must be str, got {type(key).__name__}"
                    )
                _check_text(key, path)
                result[key] = _normalize(item, f"{path}.{key}", depth + 1, max_depth, active)
            return result
        return [
            _normalize(item, f"{path}[{index}]", depth + 1, max_depth, active)
            for index, item in enumerate(value)
        ]
    finally:
        active.discard(marker)


def _check_text(text: str, path: str) -> None:
    """Reject strings that cannot be encoded as UTF-8, such as lone surrogates."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(f"{path}: string is not valid Unicode") from exc
