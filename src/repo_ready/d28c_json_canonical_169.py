"""Canonical, deterministic JSON serialization with SHA-256 digests (variant d28c-169).

``canonicalize`` turns a tree of plain Python values into UTF-8 JSON bytes
that depend only on the data, never on dict insertion order or formatting:

* object keys are sorted by Unicode code point and must be ``str``;
* no insignificant whitespace is emitted;
* non-ASCII text is escaped (``ensure_ascii``), so the output is pure ASCII;
* ``NaN``, ``Infinity`` and ``-Infinity`` are rejected, and ``-0.0`` is written
  as ``0.0`` so that equal numbers always serialize the same way.

Accepted values are ``None``, ``bool``, ``int`` (not ``bool``), finite ``float``,
``str``, ``dict`` and ``list``/``tuple`` (both become JSON arrays), nested to at
most :data:`MAX_DEPTH` levels.  Subclasses of the accepted types, cycles, lone
surrogates, sets, bytes and any other object are rejected with
:class:`CanonicalJsonError`, a subclass of ``ValueError``.

Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "CanonicalDocument",
    "CanonicalJsonError",
    "canonical_digest",
    "canonicalize",
    "make_document",
    "verify_digest",
]

MAX_DEPTH = 256

_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    payload: bytes
    sha256: str

    def __post_init__(self) -> None:
        if type(self.payload) is not bytes:
            raise CanonicalJsonError("payload must be bytes")
        if type(self.sha256) is not str or _SHA256_HEX_RE.fullmatch(self.sha256) is None:
            raise CanonicalJsonError("sha256 must be 64 lowercase hex characters")
        if hashlib.sha256(self.payload).hexdigest() != self.sha256:
            raise CanonicalJsonError("sha256 does not match payload")


def _check_str(text: str, what: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJsonError(f"{what} is not valid Unicode text") from exc


def _validate(value: Any, depth: int, active: set[int]) -> Any:
    """Check ``value`` recursively and return a JSON-ready copy of it."""
    if value is None or type(value) is bool or type(value) is str:
        if type(value) is str:
            _check_str(value, "string value")
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise CanonicalJsonError(f"non-finite float is not allowed: {value!r}")
        return 0.0 if value == 0.0 else value
    if type(value) not in (dict, list, tuple):
        raise CanonicalJsonError(f"unsupported type: {type(value).__name__}")
    if depth >= MAX_DEPTH:
        raise CanonicalJsonError(f"nesting deeper than {MAX_DEPTH} levels")
    if id(value) in active:
        raise CanonicalJsonError("cyclic reference is not allowed")
    active.add(id(value))
    try:
        if type(value) is dict:
            out: dict[str, Any] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise CanonicalJsonError(
                        f"object keys must be str, got {type(key).__name__}"
                    )
                _check_str(key, "object key")
                out[key] = _validate(item, depth + 1, active)
            return out
        return [_validate(item, depth + 1, active) for item in value]
    finally:
        active.discard(id(value))


def canonicalize(value: Any) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``value``.

    Raises :class:`CanonicalJsonError` for unsupported types, non-finite
    floats, non-string keys, invalid Unicode, cycles or excessive depth.
    """
    checked = _validate(value, 0, set())
    try:
        text = json.dumps(
            checked,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (ValueError, RecursionError) as exc:
        raise CanonicalJsonError(f"cannot serialize value: {exc}") from exc
    return text.encode("ascii")


def make_document(value: Any) -> CanonicalDocument:
    """Serialize ``value`` and pair the bytes with their SHA-256 digest."""
    payload = canonicalize(value)
    return CanonicalDocument(payload=payload, sha256=hashlib.sha256(payload).hexdigest())


def canonical_digest(value: Any) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical encoding."""
    return hashlib.sha256(canonicalize(value)).hexdigest()


def verify_digest(value: Any, expected: str) -> bool:
    """Return whether ``value`` hashes to ``expected``.

    ``expected`` must be exactly 64 lowercase hex characters; anything else
    raises :class:`CanonicalJsonError` instead of silently returning ``False``.
    """
    if type(expected) is not str or _SHA256_HEX_RE.fullmatch(expected) is None:
        raise CanonicalJsonError("expected digest must be 64 lowercase hex characters")
    return canonical_digest(value) == expected
