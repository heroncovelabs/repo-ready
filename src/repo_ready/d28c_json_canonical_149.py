"""Canonical, deterministic JSON serialization with SHA-256 digests (d28c-149).

``canonicalize`` turns a nested structure of ``dict``/``list``/``tuple`` values
with ``str`` keys and JSON scalars (``None``, ``bool``, ``int``, finite
``float``, ``str``) into compact UTF-8 JSON bytes with sorted object keys,
no insignificant whitespace, ASCII-only escaping and ``-0.0`` normalized to
``0.0``.  Identical input always yields byte-identical output.

Anything that cannot be represented faithfully is rejected with
:class:`CanonicalJSONError` (a ``ValueError``): NaN and infinities, unsupported
types, non-string keys, lone surrogates, cyclic containers, nesting deeper than
the configured limit and integers wider than :data:`MAX_INT_BITS`.  Only the
standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "CanonicalDocument",
    "CanonicalJSONError",
    "DEFAULT_MAX_DEPTH",
    "MAX_INT_BITS",
    "canonical_digest",
    "canonicalize",
]

JSONScalar = Union[None, bool, int, float, str]

DEFAULT_MAX_DEPTH: Final[int] = 64
"""Default maximum container nesting depth (the top-level value is depth 1)."""

MAX_INT_BITS: Final[int] = 4096
"""Largest accepted integer magnitude in bits (keeps decimal conversion safe)."""


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    payload: bytes
    sha256: str


def _check_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise CanonicalJSONError(
            f"max_depth must be an int, got {type(max_depth).__name__}"
        )
    if max_depth < 1:
        raise CanonicalJSONError(f"max_depth must be >= 1, got {max_depth}")
    return max_depth


def _check_text(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError("string contains lone surrogate code point") from exc


def _normalize(value: Any, depth: int, max_depth: int, stack: set[int]) -> Any:
    """Validate ``value`` recursively and return a JSON-ready copy."""
    if value is None or isinstance(value, bool):
        return value
    kind = type(value)
    if kind is str:
        _check_text(value)
        return value
    if kind is int:
        if abs(value).bit_length() > MAX_INT_BITS:
            raise CanonicalJSONError(
                f"integer exceeds {MAX_INT_BITS} bits of magnitude"
            )
        return value
    if kind is float:
        if not math.isfinite(value):
            raise CanonicalJSONError(f"non-finite float is not allowed: {value!r}")
        return 0.0 if value == 0.0 else value
    if kind in (dict, list, tuple):
        if depth + 1 > max_depth:
            raise CanonicalJSONError(f"nesting exceeds max_depth={max_depth}")
        marker = id(value)
        if marker in stack:
            raise CanonicalJSONError("cyclic container is not serializable")
        stack.add(marker)
        try:
            if kind is dict:
                out: dict[str, Any] = {}
                for key, item in value.items():
                    if type(key) is not str:
                        raise CanonicalJSONError(
                            f"object keys must be str, got {type(key).__name__}"
                        )
                    _check_text(key)
                    if key in out:
                        raise CanonicalJSONError(f"duplicate object key: {key!r}")
                    out[key] = _normalize(item, depth + 1, max_depth, stack)
                return out
            return [_normalize(item, depth + 1, max_depth, stack) for item in value]
        finally:
            stack.discard(marker)
    raise CanonicalJSONError(f"unsupported type for canonical JSON: {kind.__name__}")


def canonicalize(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDocument:
    """Serialize ``value`` to canonical JSON bytes and return them with SHA-256.

    ``value`` may be any supported JSON-like value; ``dict`` keys must be
    ``str``. ``max_depth`` bounds container nesting and must be a positive int.
    Raises :class:`CanonicalJSONError` for any invalid input.
    """
    limit = _check_max_depth(max_depth)
    normalized = _normalize(value, 0, limit, set())
    text = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    payload = text.encode("ascii")
    return CanonicalDocument(payload=payload, sha256=hashlib.sha256(payload).hexdigest())


def canonical_digest(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the lowercase SHA-256 hex digest of the canonical JSON of ``value``."""
    return canonicalize(value, max_depth=max_depth).sha256
