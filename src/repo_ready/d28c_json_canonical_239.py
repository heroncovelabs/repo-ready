"""Serialize nested JSON-compatible values into canonical, deterministic bytes.

Pure standard library.  :func:`canonicalize` accepts a tree built from:

- ``dict`` with ``str`` keys (objects);
- ``list`` or ``tuple`` (arrays);
- ``str``, ``int``, ``float``, ``bool`` and ``None`` (scalars).

The canonical form is UTF-8 JSON with object keys sorted by code point, no
insignificant whitespace (``,`` and ``:`` separators) and non-ASCII text kept
as-is rather than ``\\u`` escaped, so equal inputs always yield equal bytes.

Anything else is rejected with :class:`CanonicalJSONError`, whose ``path``
names the offending location (for example ``$.items[2]``): non-``str`` keys,
unsupported types, ``NaN``/``Infinity``, strings that are not valid Unicode
(lone surrogates), self-referencing containers and trees nested deeper than
``max_depth``.

:func:`canonical_digest` returns the SHA-256 hex digest of the canonical
bytes and :func:`canonical_document` bundles both in a
:class:`CanonicalDocument`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalDocument",
    "CanonicalJSONError",
    "canonical_digest",
    "canonical_document",
    "canonicalize",
]

#: Default limit on container nesting; the root container is depth 1.
DEFAULT_MAX_DEPTH = 64


class CanonicalJSONError(ValueError):
    """Raised when a value cannot be serialized canonically."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


@dataclass(frozen=True)
class CanonicalDocument:
    """Canonical JSON bytes of a value and their SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        """The canonical JSON decoded as text."""
        return self.data.decode("utf-8")


def canonicalize(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical UTF-8 JSON bytes of ``value``."""
    if type(max_depth) is not int or max_depth < 1:
        raise ValueError(f"max_depth must be a positive int, got {max_depth!r}")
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
    """Return the SHA-256 hex digest of the canonical bytes of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def canonical_document(
    value: object, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` together with their digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(
    value: object, path: str, depth: int, max_depth: int, active: set[int]
) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(path, f"non-finite float {value!r}")
        return
    if isinstance(value, str):
        _check_text(value, path)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJSONError(path, f"unsupported type {type(value).__name__}")

    if depth + 1 > max_depth:
        raise CanonicalJSONError(path, f"nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise CanonicalJSONError(path, "circular reference")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJSONError(
                    path, f"object key {key!r} is {type(key).__name__}, not str"
                )
            _check_text(key, path)
            _validate(item, f"{path}.{key}", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_text(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(path, "string is not valid Unicode") from exc
