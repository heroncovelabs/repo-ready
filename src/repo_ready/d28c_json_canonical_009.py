"""Canonical deterministic JSON bytes and SHA-256 digests (variant d28c-009).

Nested dicts/lists of None, bool, int, finite float and str are serialized
with sorted keys, no whitespace and UTF-8 output.  NaN/Infinity, non-string
keys, unsupported types, lone surrogates, cycles and excessive depth raise
``ValueError``.  Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["MAX_DEPTH", "CanonicalJson", "canonical_bytes", "canonical_digest", "canonicalize"]

MAX_DEPTH = 64


@dataclass(frozen=True)
class CanonicalJson:
    data: bytes
    sha256: str


def _check_str(text: str, what: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{what} is not valid unicode text") from exc


def _validate(value: Any, depth: int, active: set[int], path: str) -> None:
    if depth > MAX_DEPTH:
        raise ValueError(f"nesting deeper than {MAX_DEPTH} at {path}")
    if value is None or isinstance(value, bool):
        return
    if type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}")
        return
    if type(value) is str:
        _check_str(value, f"string at {path}")
        return
    if type(value) in (dict, list):
        if id(value) in active:
            raise ValueError(f"circular reference at {path}")
        active.add(id(value))
        try:
            if type(value) is dict:
                for key, item in value.items():
                    if type(key) is not str:
                        raise ValueError(f"non-string key {key!r} at {path}")
                    _check_str(key, f"key at {path}")
                    _validate(item, depth + 1, active, f"{path}.{key}")
            else:
                for index, item in enumerate(value):
                    _validate(item, depth + 1, active, f"{path}[{index}]")
        finally:
            active.discard(id(value))
        return
    raise ValueError(f"unsupported type {type(value).__name__} at {path}")


def canonical_bytes(value: Any) -> bytes:
    """Return canonical JSON bytes for ``value`` or raise ``ValueError``."""
    _validate(value, 0, set(), "$")
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: Any) -> str:
    """Return the lowercase hex SHA-256 of the canonical bytes."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def canonicalize(value: Any) -> CanonicalJson:
    """Return canonical bytes together with their SHA-256 digest."""
    data = canonical_bytes(value)
    return CanonicalJson(data=data, sha256=hashlib.sha256(data).hexdigest())
