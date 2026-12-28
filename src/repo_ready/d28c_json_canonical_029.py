"""Serialize nested JSON-compatible values into canonical, deterministic bytes.

``canonicalize`` turns a tree of dicts, lists/tuples, strings, integers,
finite floats, booleans and ``None`` into compact UTF-8 JSON bytes:

- object keys are sorted by Unicode code point;
- no insignificant whitespace (``,`` and ``:`` separators only);
- non-ASCII characters are emitted as UTF-8 rather than ``\\u`` escapes;
- tuples are serialized exactly like lists.

Equal inputs therefore always produce identical bytes, and ``canonical_digest``
returns the SHA-256 hex digest of those bytes.  Anything that has no single
unambiguous JSON form is rejected with ``CanonicalJsonError`` naming the
offending location (for example ``$['items'][2]``): NaN and infinities,
non-string object keys, strings containing lone surrogates, unsupported types,
reference cycles and nesting deeper than ``max_depth``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

DEFAULT_MAX_DEPTH = 64


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""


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
    """Return the canonical JSON encoding of ``value`` as UTF-8 bytes.

    ``max_depth`` bounds how many containers may be nested; a scalar has depth
    0 and ``[[1]]`` has depth 2.  Raises ``CanonicalJsonError`` for invalid
    input and ``ValueError`` if ``max_depth`` is negative.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError("max_depth must be a non-negative integer")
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
    """Return the SHA-256 hex digest of ``canonicalize(value)``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def encode_document(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDocument:
    """Return the canonical bytes of ``value`` paired with their digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalDocument(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(value: object, path: str, depth: int, max_depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: NaN and Infinity are not allowed")
        return
    if isinstance(value, str):
        _check_string(value, path)
        return
    if not isinstance(value, dict | list | tuple):
        raise CanonicalJsonError(f"{path}: unsupported type {type(value).__name__}")

    if depth >= max_depth:
        raise CanonicalJsonError(f"{path}: nesting exceeds max_depth={max_depth}")
    if id(value) in active:
        raise CanonicalJsonError(f"{path}: reference cycle detected")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(f"{path}: object key {key!r} is not a string")
            child = f"{path}[{key!r}]"
            _check_string(key, child)
            _validate(item, child, depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_string(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise CanonicalJsonError(f"{path}: string contains a lone surrogate") from None
