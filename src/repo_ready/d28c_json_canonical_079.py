"""Serialize nested Python data into canonical, deterministic JSON bytes.

Pure standard library.  :func:`canonicalize` accepts a JSON-compatible value
built from ``dict`` (string keys only), ``list``/``tuple``, ``str``, ``int``,
``float``, ``bool`` and ``None`` and returns UTF-8 bytes with:

- object keys sorted by code point;
- no insignificant whitespace (``,`` and ``:`` separators);
- non-ASCII characters emitted as UTF-8 rather than ``\\u`` escapes.

Equal inputs therefore always produce identical bytes, and
:func:`canonical_digest` gives a stable SHA-256 hex digest of them.

Input is validated before serialization; :class:`CanonicalJSONError` is
raised, naming the offending path, for NaN or infinite floats, non-string
keys, unsupported types, strings that are not valid Unicode (lone
surrogates), circular references and nesting deeper than ``max_depth``.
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
    "canonicalize",
    "canonicalize_document",
]

#: Default maximum number of nested containers (``0`` allows scalars only).
DEFAULT_MAX_DEPTH = 256


class CanonicalJSONError(ValueError):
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


def canonicalize_document(
    value: object, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> CanonicalDocument:
    """Return the canonical encoding of ``value`` and its SHA-256 digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(
    value: object, path: str, depth: int, max_depth: int, active: set[int]
) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJSONError(f"{path}: non-finite float {value!r}")
        return
    if isinstance(value, str):
        _check_unicode(value, path)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJSONError(
            f"{path}: unsupported type {type(value).__name__}"
        )

    if depth >= max_depth:
        raise CanonicalJSONError(f"{path}: nesting exceeds max_depth {max_depth}")
    marker = id(value)
    if marker in active:
        raise CanonicalJSONError(f"{path}: circular reference")
    active.add(marker)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJSONError(
                    f"{path}: object key {key!r} is not a string"
                )
            _check_unicode(key, path)
            _validate(item, f"{path}[{key!r}]", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(marker)


def _check_unicode(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJSONError(f"{path}: string is not valid Unicode") from exc
