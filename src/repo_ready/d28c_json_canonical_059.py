"""Serialize nested JSON-like data into canonical bytes and SHA-256 digests.

Pure standard library.  :func:`canonical_json` turns a value built from
``dict``, ``list``/``tuple``, ``str``, ``int``, ``float``, ``bool`` and
``None`` into deterministic UTF-8 JSON bytes:

- object keys are sorted by code point, at every nesting level;
- no insignificant whitespace (``","`` and ``":"`` separators);
- non-ASCII text is emitted as UTF-8 rather than ``\\u`` escapes.

Input is validated before serialization.  Non-string keys, unsupported types,
``NaN``/``Infinity``, unencodable strings (lone surrogates), reference cycles
and nesting deeper than ``max_depth`` raise :class:`CanonicalJsonError`, whose
message names the offending location as a path such as ``$.items[2]``.

:func:`canonical_digest` pairs the canonical bytes with their SHA-256 digest,
so equal data always hashes equally regardless of key insertion order.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CanonicalDigest",
    "CanonicalJsonError",
    "canonical_digest",
    "canonical_json",
]

#: Default limit on container nesting; the top-level value is depth 0.
DEFAULT_MAX_DEPTH = 64


class CanonicalJsonError(ValueError):
    """Raised when a value cannot be serialized as canonical JSON."""


@dataclass(frozen=True)
class CanonicalDigest:
    """Canonical JSON bytes and their SHA-256 hex digest."""

    payload: bytes
    sha256: str


def canonical_json(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> bytes:
    """Return ``value`` as canonical UTF-8 JSON bytes.

    Raises :class:`CanonicalJsonError` if ``value`` holds anything that has no
    single canonical JSON form, and :class:`ValueError` if ``max_depth`` is
    not a non-negative integer.
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
        raise ValueError(f"max_depth must be a non-negative integer, got {max_depth!r}")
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


def canonical_digest(value: object, *, max_depth: int = DEFAULT_MAX_DEPTH) -> CanonicalDigest:
    """Return the canonical JSON bytes of ``value`` with their SHA-256 digest."""
    payload = canonical_json(value, max_depth=max_depth)
    return CanonicalDigest(payload=payload, sha256=hashlib.sha256(payload).hexdigest())


def _validate(value: object, path: str, depth: int, max_depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalJsonError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if isinstance(value, str):
        _check_encodable(value, path)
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
                raise CanonicalJsonError(f"{path}: object key {key!r} must be a string")
            _check_encodable(key, path)
            _validate(item, f"{path}.{key}", depth + 1, max_depth, active)
    else:
        for index, item in enumerate(value):
            _validate(item, f"{path}[{index}]", depth + 1, max_depth, active)
    active.discard(id(value))


def _check_encodable(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalJsonError(f"{path}: string is not valid UTF-8 text") from exc
