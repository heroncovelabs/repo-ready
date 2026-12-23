"""Mask sensitive fields in nested JSON structures.

``redact(data, keys=..., paths=...)`` returns a copy of ``data`` in which the
whole value of every selected field is replaced by ``mask``. A field is
selected when either:

- its name is in ``keys``, at any depth; or
- its location from the root equals one of the dotted ``paths``, such as
  ``user.password``.

Matching is exact and case-sensitive, with no wildcards. Lists are transparent
to paths: ``users.token`` selects ``token`` in every element of ``users`` (and
also works when the document itself is a list). Paths therefore cannot name a
list index, and a key that contains a ``.`` can only be selected through
``keys``.

The input is never modified, key and item order are preserved, and the result
shares no dictionaries or lists with the input. Anything that is not JSON data
raises ``TypeError`` or ``ValueError``; error messages never include field
values or key names. The contents of a redacted value are discarded without
being inspected.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = ["MAX_DEPTH", "REDACTED", "redact"]

REDACTED = "[REDACTED]"

# Maximum number of nested dictionaries and lists that will be traversed.
MAX_DEPTH = 500

JSONValue = dict[str, "JSONValue"] | list["JSONValue"] | str | int | float | bool | None


def _names(values: Iterable[str], label: str) -> frozenset[str]:
    """Validate a collection of non-empty strings."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{label} must be an iterable of strings")
    items = list(values)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{label} must contain only strings")
    if not all(items):
        raise ValueError(f"{label} must not contain empty strings")
    return frozenset(items)


def _split_paths(paths: Iterable[str]) -> frozenset[tuple[str, ...]]:
    split = frozenset(tuple(path.split(".")) for path in _names(paths, "paths"))
    if not all(all(segments) for segments in split):
        raise ValueError("paths must not contain empty segments")
    return split


def redact(
    data: JSONValue,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    mask: str = REDACTED,
) -> JSONValue:
    """Return a copy of ``data`` with every selected field replaced by ``mask``.

    With neither ``keys`` nor ``paths`` the result is an unmasked deep copy.

    Raises ``TypeError`` for a value that is not a JSON type, a non-string
    object key, a non-string ``mask``, or ``keys``/``paths`` that are not
    iterables of strings. Raises ``ValueError`` for an empty key or path, an
    empty path segment, a non-finite number, a circular reference, or nesting
    deeper than ``MAX_DEPTH``.
    """
    if not isinstance(mask, str):
        raise TypeError("mask must be a string")
    key_set = _names(keys, "keys")
    path_set = _split_paths(paths)
    active: set[int] = set()  # ids of the containers on the current branch

    def walk(value: JSONValue, location: tuple[str, ...], depth: int) -> JSONValue:
        if value is None or isinstance(value, (str, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("data must not contain NaN or infinite numbers")
            return value
        if not isinstance(value, (dict, list)):
            raise TypeError(f"data contains a non-JSON value of type {type(value).__name__}")
        if id(value) in active:
            raise ValueError("data must not contain circular references")
        if depth >= MAX_DEPTH:
            raise ValueError(f"data is nested deeper than {MAX_DEPTH} levels")

        active.add(id(value))
        result: JSONValue
        if isinstance(value, list):
            result = [walk(item, location, depth + 1) for item in value]
        else:
            result = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("data object keys must be strings")
                child = (*location, key)
                if key in key_set or child in path_set:
                    result[key] = mask
                else:
                    result[key] = walk(item, child, depth + 1)
        active.remove(id(value))
        return result

    return walk(data, (), 0)
