"""Serialize nested Python data into canonical, deterministic JSON bytes.

Pure standard library.  :func:`canonicalize` accepts JSON-compatible values:

- ``None``, ``bool``, ``int`` and finite ``float``;
- ``str`` (must be encodable as UTF-8, so lone surrogates are rejected);
- ``list`` and ``tuple`` (both emitted as JSON arrays);
- ``dict`` with ``str`` keys only.

The output is UTF-8 with no insignificant whitespace, object keys sorted by
code point and non-ASCII characters emitted as-is, so equal inputs always
yield identical bytes.  ``NaN`` and the infinities, non-string keys, cycles,
nesting deeper than ``max_depth`` and any other type raise
:class:`CanonicalJsonError` with a ``$``-rooted path to the offending value.

:func:`canonical_digest` and :func:`canonical_document` add the SHA-256 hex
digest of the canonical bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalDocument",
    "CanonicalJsonError",
    "canonical_digest",
    "canonical_document",
    "canonicalize",
]

#: Maximum container nesting accepted unless the caller overrides it.
DEFAULT_MAX_DEPTH = 64


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized canonically."""


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes together with their SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        """The canonical JSON decoded as a string."""
        return self.data.decode("utf-8")


def canonicalize(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an int")
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    _validate(value, "$", 0, max_depth, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_digest(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the SHA-256 hex digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def canonical_document(
    value: object, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` and their SHA-256 digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(
    value: object, path: str, depth: int, max_depth: int, active: set[int]
) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: non-finite float {value!r}")
        return
    if isinstance(value, str):
        _check_utf8(value, path)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJsonError(
            f"{path}: unsupported type {type(value).__name__}"
        )
    if depth >= max_depth:
        raise CanonicalJsonError(f"{path}: nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise CanonicalJsonError(f"{path}: circular reference")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(
                    f"{path}: object key {key!r} is not a str"
                )
            _check_utf8(key, path)
            _validate(item, f"{path}.{key}", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_utf8(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJsonError(f"{path}: string is not valid UTF-8") from exc
