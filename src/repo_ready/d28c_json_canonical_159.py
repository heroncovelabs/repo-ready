"""Canonical, deterministic JSON serialization with SHA-256 digests (d28c-159).

Pure standard library.  :func:`canonicalize` turns a nested value built from
``dict`` (string keys only), ``list`` or ``tuple``, ``str``, ``int``, ``float``,
``bool`` and ``None`` into a :class:`CanonicalJson` holding:

- ``payload``: UTF-8 JSON bytes with sorted object keys, no insignificant
  whitespace and ASCII-only escaping, so equal values give equal bytes;
- ``sha256``: the lowercase hex SHA-256 digest of ``payload``.

Invalid input raises :class:`CanonicalJsonError` (a ``ValueError``): NaN and
infinite floats, non-string keys, unsupported types (including subclasses of
the supported containers and scalars), reference cycles and nesting deeper
than :data:`MAX_DEPTH`.  Lists and tuples both serialize as JSON arrays.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "CanonicalJson",
    "CanonicalJsonError",
    "canonical_json_bytes",
    "canonical_sha256",
    "canonicalize",
]

MAX_DEPTH: Final[int] = 128


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalJson:
    """Canonical serialization of a value together with its digest."""

    payload: bytes
    sha256: str


def _validate(value: Any, depth: int, active: set[int], path: str) -> None:
    if depth > MAX_DEPTH:
        raise CanonicalJsonError(f"nesting deeper than {MAX_DEPTH} at {path}")
    kind = type(value)
    if value is None or kind is bool or kind is str or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise CanonicalJsonError(f"non-finite float at {path}")
        return
    if kind is dict:
        marker = id(value)
        if marker in active:
            raise CanonicalJsonError(f"reference cycle at {path}")
        active.add(marker)
        try:
            for key, item in value.items():
                if type(key) is not str:
                    raise CanonicalJsonError(
                        f"object key must be str, got {type(key).__name__} at {path}"
                    )
                _validate(item, depth + 1, active, f"{path}.{key}")
        finally:
            active.discard(marker)
        return
    if kind is list or kind is tuple:
        marker = id(value)
        if marker in active:
            raise CanonicalJsonError(f"reference cycle at {path}")
        active.add(marker)
        try:
            for index, item in enumerate(value):
                _validate(item, depth + 1, active, f"{path}[{index}]")
        finally:
            active.discard(marker)
        return
    raise CanonicalJsonError(f"unsupported type {kind.__name__} at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises:
        CanonicalJsonError: if ``value`` contains anything not serializable
            canonically (see the module docstring).
    """
    _validate(value, 0, set(), "$")
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (ValueError, RecursionError, OverflowError) as exc:
        raise CanonicalJsonError(f"cannot serialize value: {exc}") from exc
    return text.encode("ascii")


def canonicalize(value: Any) -> CanonicalJson:
    """Serialize ``value`` canonically and attach its SHA-256 digest.

    Raises:
        CanonicalJsonError: if ``value`` cannot be serialized canonically.
    """
    payload = canonical_json_bytes(value)
    return CanonicalJson(payload=payload, sha256=hashlib.sha256(payload).hexdigest())


def canonical_sha256(value: Any) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical encoding."""
    return canonicalize(value).sha256
