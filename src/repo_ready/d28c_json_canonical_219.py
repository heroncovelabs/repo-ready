"""Canonical, deterministic JSON serialization (variant d28c-219).

Nested dicts/lists of JSON-compatible scalars are serialized to UTF-8 bytes
with object keys sorted by code point, no insignificant whitespace, and
non-ASCII characters emitted verbatim. NaN and +/-Infinity are rejected, as
are non-string keys, unsupported types, cycles and excessive nesting. The
SHA-256 digest of the canonical bytes is a stable fingerprint of the value.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_DEPTH = 64


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized canonically."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


def _validate(value: Any, path: str, depth: int, max_depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(path, f"non-finite float {value!r} is not allowed")
        return
    if isinstance(value, Mapping):
        children = []
        for key, child in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(path, f"object key {key!r} must be a str")
            children.append((f"{path}[{json.dumps(key, ensure_ascii=False)}]", child))
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        children = [(f"{path}[{index}]", child) for index, child in enumerate(value)]
    else:
        raise CanonicalJsonError(path, f"unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJsonError(path, f"nesting exceeds max_depth={max_depth}")
    if id(value) in active:
        raise CanonicalJsonError(path, "circular reference detected")
    active.add(id(value))
    for child_path, child in children:
        _validate(child, child_path, depth + 1, max_depth, active)
    active.remove(id(value))


def _normalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _normalize(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str):
        return [_normalize(child) for child in value]
    return value


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Serialize ``value`` to canonical JSON bytes.

    Raises ``CanonicalJsonError`` for malformed input and ``ValueError`` for
    an invalid ``max_depth``.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError(f"max_depth must be a positive int, got {max_depth!r}")
    _validate(value, "$", 0, max_depth, set())
    text = json.dumps(
        _normalize(value),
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
    """Return the canonical bytes of ``value`` with their SHA-256 digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())
