"""Serialize nested JSON-like values into canonical, deterministic bytes.

``canonicalize`` turns a tree of ``dict``/``list``/``tuple``/``str``/``int``/
``float``/``bool``/``None`` values into compact UTF-8 JSON bytes:

- object keys are sorted by Unicode code point;
- no insignificant whitespace (``,`` and ``:`` separators);
- non-ASCII text is emitted as raw UTF-8 rather than ``\\u`` escapes;
- tuples serialize exactly like lists.

Equal inputs therefore always produce identical bytes and identical SHA-256
digests, regardless of dict insertion order.  Input is validated before
encoding: non-string keys, unsupported types, NaN/Infinity, strings that are
not encodable as UTF-8 (lone surrogates), reference cycles, and nesting deeper
than ``max_depth`` all raise ``CanonicalJsonError`` naming the offending path.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_DEPTH = 256

_SCALARS = (str, int, float, bool, type(None))


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized as canonical JSON."""


@dataclass(frozen=True)
class CanonicalJson:
    """Canonical encoding of a value together with its SHA-256 hex digest."""

    data: bytes
    sha256: str

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


def canonicalize(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return the canonical JSON bytes for ``value``."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise CanonicalJsonError("max_depth must be a non-negative integer")
    _validate(value, "$", 0, max_depth, set())
    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        check_circular=False,
    )
    return text.encode("utf-8")


def sha256_digest(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> str:
    """Return the hex SHA-256 digest of the canonical encoding of ``value``."""
    return hashlib.sha256(canonicalize(value, max_depth=max_depth)).hexdigest()


def encode(value: Any, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalJson:
    """Return the canonical bytes of ``value`` and their SHA-256 digest."""
    data = canonicalize(value, max_depth=max_depth)
    return CanonicalJson(data=data, sha256=hashlib.sha256(data).hexdigest())


def _validate(value: Any, path: str, depth: int, max_depth: int, active: set[int]) -> None:
    if isinstance(value, _SCALARS):
        if isinstance(value, float) and not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: NaN and Infinity are not allowed")
        if isinstance(value, str):
            _check_utf8(value, path)
        return
    if not isinstance(value, (dict, list, tuple)):
        raise CanonicalJsonError(f"{path}: unsupported type {type(value).__name__}")
    if depth >= max_depth:
        raise CanonicalJsonError(f"{path}: nesting exceeds max_depth {max_depth}")
    if id(value) in active:
        raise CanonicalJsonError(f"{path}: reference cycle detected")
    active.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(
                    f"{path}: object key must be str, got {type(key).__name__}"
                )
            _check_utf8(key, path)
            _validate(item, f"{path}[{key!r}]", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_utf8(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise CanonicalJsonError(f"{path}: string is not valid UTF-8") from None
