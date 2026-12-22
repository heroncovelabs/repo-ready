"""Recursively redact sensitive fields from nested JSON-like structures.

``redact_fields(value, keys=..., paths=...)`` returns a new structure in which
every object member selected by either rule is replaced with ``REDACTED``:

- ``keys`` are exact member names. A name matches at any depth, in any object,
  so ``"password"`` redacts ``{"db": {"password": ...}}`` and
  ``{"users": [{"password": ...}]}`` alike. Key names are literal: a name that
  contains dots is matched as-is and is not treated as a path.
- ``paths`` are dotted paths anchored at the root, such as ``"db.password"``.
  Each segment names one object member. Lists are transparent, so
  ``"users.token"`` redacts ``token`` in every element of the ``users`` list
  and no list indexes appear in a path.

Redaction is non-mutating and deterministic: member order is preserved and the
input is never modified. Invalid configuration or input raises ``TypeError``
or ``ValueError`` instead of being silently ignored. Only the Python standard
library is used.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeAlias

__all__ = ["REDACTED", "JsonValue", "redact_fields"]

REDACTED = "[REDACTED]"

JsonValue: TypeAlias = "None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]"

# A path still to be matched, as the remaining segments below the current object.
_Suffixes: TypeAlias = frozenset[tuple[str, ...]]


def redact_fields(
    value: object,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
) -> JsonValue:
    """Return a copy of ``value`` with matching object members replaced.

    Raises ``TypeError`` for a ``str`` passed as ``keys`` or ``paths``, for
    non-string key names, and for values that are not JSON-compatible. Raises
    ``ValueError`` for empty key names, malformed dotted paths, non-finite
    floats, and cyclic containers.
    """
    key_names = _normalize_keys(keys)
    root_paths = _normalize_paths(paths)
    return _redact(value, key_names, root_paths, frozenset())


def _normalize_keys(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, str):
        raise TypeError("keys must be an iterable of strings, not a single string")
    names: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"key names must be strings, not {type(key).__name__}")
        if not key:
            raise ValueError("key names must be non-empty")
        names.add(key)
    return frozenset(names)


def _normalize_paths(paths: Iterable[str]) -> _Suffixes:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of strings, not a single string")
    segments_list: set[tuple[str, ...]] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError(f"paths must be strings, not {type(path).__name__}")
        segments = tuple(path.split("."))
        if not all(segments):
            raise ValueError(f"malformed dotted path: {path!r}")
        segments_list.add(segments)
    return frozenset(segments_list)


def _redact(
    value: object,
    key_names: frozenset[str],
    paths: _Suffixes,
    active_ids: frozenset[int],
) -> JsonValue:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite floats are not JSON-compatible")
        return value
    if isinstance(value, Mapping):
        return _redact_mapping(value, key_names, paths, _enter(value, active_ids))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return _redact_sequence(value, key_names, paths, _enter(value, active_ids))
    raise TypeError(f"value of type {type(value).__name__} is not JSON-compatible")


def _enter(value: object, active_ids: frozenset[int]) -> frozenset[int]:
    if id(value) in active_ids:
        raise ValueError("cyclic structures are not supported")
    return active_ids | {id(value)}


def _redact_mapping(
    value: Mapping[object, object],
    key_names: frozenset[str],
    paths: _Suffixes,
    active_ids: frozenset[int],
) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for member, member_value in value.items():
        if not isinstance(member, str):
            raise TypeError(f"object member names must be strings, not {type(member).__name__}")
        if member in key_names or (member,) in paths:
            result[member] = REDACTED
            continue
        child_paths = frozenset(suffix[1:] for suffix in paths if len(suffix) > 1 and suffix[0] == member)
        result[member] = _redact(member_value, key_names, child_paths, active_ids)
    return result


def _redact_sequence(
    value: Sequence[object],
    key_names: frozenset[str],
    paths: _Suffixes,
    active_ids: frozenset[int],
) -> list[JsonValue]:
    # Lists do not consume path segments, so the same paths apply to every element.
    return [_redact(item, key_names, paths, active_ids) for item in value]
