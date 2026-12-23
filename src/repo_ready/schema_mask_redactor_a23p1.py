"""Recursive redaction of sensitive fields in nested JSON-like data.

``redact`` returns a new structure in which the values of selected fields are
replaced by a mask string.  A field is selected in one of two ways:

- by **key name**: any object key equal (case-sensitively) to one of ``keys``
  is redacted wherever it appears, at any depth;
- by **dotted path**: ``"user.password"`` redacts only the ``password`` key of
  the object found at ``user`` from the document root.  Arrays are transparent
  to paths, so ``"users.password"`` redacts ``password`` in every element of the
  ``users`` array.

A redacted value is replaced entirely by ``mask`` whatever its original type
(including ``None``, numbers and nested objects or arrays) and is not descended
into.  The input is never modified.

Invalid input raises ``TypeError`` (wrong types, non-string object keys,
unsupported value types) or ``ValueError`` (empty key names, empty dotted-path
segments).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

REDACTED = "***"
PATH_SEPARATOR = "."

_SCALARS = (str, int, float, bool, type(None))


def redact(
    data: Any,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    mask: str = REDACTED,
) -> Any:
    """Return a copy of ``data`` with fields named in ``keys`` or ``paths`` masked.

    ``data`` may be a dict, list, tuple or scalar (``str``, ``int``, ``float``,
    ``bool`` or ``None``), nested to any depth.  Tuples are returned as lists.

    Raises ``TypeError`` if ``keys``/``paths`` are a bare string or contain
    non-strings, if ``mask`` is not a string, or if ``data`` contains an
    unsupported value or a non-string object key.  Raises ``ValueError`` if a
    key name is empty or a dotted path has an empty segment.
    """
    key_set = _normalise_keys(keys)
    path_set = _normalise_paths(paths)
    if not isinstance(mask, str):
        raise TypeError(f"mask must be a str, got {type(mask).__name__}")
    return _walk(data, key_set, path_set, mask, ())


def _normalise_keys(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, (str, bytes)):
        raise TypeError("keys must be an iterable of strings, not a single string")
    result: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"key names must be str, got {type(key).__name__}")
        if not key:
            raise ValueError("key names must not be empty")
        result.add(key)
    return frozenset(result)


def _normalise_paths(paths: Iterable[str]) -> frozenset[tuple[str, ...]]:
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of strings, not a single string")
    result: set[tuple[str, ...]] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError(f"dotted paths must be str, got {type(path).__name__}")
        segments = tuple(path.split(PATH_SEPARATOR))
        if not path or any(not segment for segment in segments):
            raise ValueError(f"dotted path has an empty segment: {path!r}")
        result.add(segments)
    return frozenset(result)


def _walk(
    value: Any,
    keys: frozenset[str],
    paths: frozenset[tuple[str, ...]],
    mask: str,
    trail: tuple[str, ...],
) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"object keys must be str, got {type(key).__name__} at {_location(trail)}"
                )
            full = (*trail, key)
            if key in keys or full in paths:
                result[key] = mask
            else:
                result[key] = _walk(item, keys, paths, mask, full)
        return result
    if isinstance(value, (list, tuple)):
        return [_walk(item, keys, paths, mask, trail) for item in value]
    if isinstance(value, _SCALARS):
        return value
    raise TypeError(f"unsupported value type {type(value).__name__} at {_location(trail)}")


def _location(trail: tuple[str, ...]) -> str:
    return PATH_SEPARATOR.join(trail) if trail else "<root>"
