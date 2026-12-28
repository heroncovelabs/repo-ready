"""Canonical, deterministic JSON serialization (variant d28c-089).

Serializes nested dicts/lists of JSON-compatible scalars into canonical UTF-8
bytes: object keys sorted by code point, no insignificant whitespace, non-ASCII
characters emitted verbatim, and NaN/Infinity rejected. The same logical value
always yields the same bytes and therefore the same SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_DEPTH = 64

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalJson",
    "CanonicalJsonError",
    "canonicalize",
    "canonical_digest",
    "encode",
]


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""


@dataclass(frozen=True)
class CanonicalJson:
    """Canonical JSON bytes paired with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


def _validate(value: Any, path: str, depth: int, max_depth: int, seen: set[int]) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise CanonicalJsonError(f"{path}: string is not valid UTF-8") from exc
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJsonError(f"{path}: unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJsonError(f"{path}: nesting exceeds max depth {max_depth}")
    if id(value) in seen:
        raise CanonicalJsonError(f"{path}: circular reference detected")
    seen.add(id(value))
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise CanonicalJsonError(
                        f"{path}: object key {key!r} must be str, got {type(key).__name__}"
                    )
                _validate(key, f"{path}.{key}", depth + 1, max_depth, seen)
                _validate(item, f"{path}.{key}", depth + 1, max_depth, seen)
        else:
            for index, item in enumerate(value):
                _validate(item, f"{path}[{index}]", depth + 1, max_depth, seen)
    finally:
        seen.discard(id(value))


def encode(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes.

    Raises :class:`CanonicalJsonError` for non-str object keys, unsupported
    types, NaN/Infinity, circular references, or nesting deeper than
    ``max_depth`` containers.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise CanonicalJsonError(f"max_depth must be a positive int, got {max_depth!r}")
    _validate(value, "$", 0, max_depth, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(encode(value, max_depth=max_depth)).hexdigest()


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalJson:
    """Return the canonical bytes of ``value`` together with their digest."""
    data = encode(value, max_depth=max_depth)
    return CanonicalJson(data=data, sha256=hashlib.sha256(data).hexdigest())
