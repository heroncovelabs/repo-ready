"""Recursively redact sensitive fields in nested JSON-like structures.

``redact_fields(data, keys=..., paths=...)`` returns a new structure in which:

- every mapping entry whose key is in ``keys`` is replaced at any depth;
- every mapping entry whose dotted path is in ``paths`` is replaced only at
  that exact location: ``"user.password"`` matches ``{"user": {"password": ...}}``
  but neither ``{"password": ...}`` nor ``{"x": {"user": {"password": ...}}}``.

Key names are matched exactly (case-sensitive). Lists and tuples are traversed
transparently, so a path never contains list indices. The input is never
mutated, key order is preserved and the output is fully deterministic. Only the
Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["REDACTED", "redact_fields"]

REDACTED = "[REDACTED]"

_SCALARS = (str, int, float, bool, type(None))
_ROOT_LABEL = "<root>"

_KeyPath = tuple[str, ...]


def redact_fields(
    data: Any,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    replacement: str = REDACTED,
) -> Any:
    """Return a copy of ``data`` with sensitive fields replaced by ``replacement``.

    ``keys`` are key names redacted at any depth. ``paths`` are dotted key paths
    (``"a.b.c"``) redacted only at that location. A matched entry is replaced as
    a whole, whatever its value type, and is not descended into.

    Raises ``TypeError`` for a non-string key name, path or replacement, for a
    bare string passed as ``keys``/``paths``, and for unsupported value types
    (anything other than mappings, lists, tuples and JSON scalars). Raises
    ``ValueError`` for an empty key name, an empty path or a path with an empty
    segment, and for cyclic structures.
    """
    if not isinstance(replacement, str):
        raise TypeError(f"replacement must be str, not {type(replacement).__name__}")
    key_names = _normalize_keys(keys)
    key_paths = _normalize_paths(paths)
    return _redact(data, key_names, key_paths, replacement, (), set())


def _normalize_keys(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, str):
        raise TypeError("keys must be an iterable of str, not a single str")
    names: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"key names must be str, not {type(key).__name__}")
        if not key:
            raise ValueError("key names must be non-empty")
        names.add(key)
    return frozenset(names)


def _normalize_paths(paths: Iterable[str]) -> frozenset[_KeyPath]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of str, not a single str")
    key_paths: set[_KeyPath] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError(f"paths must be str, not {type(path).__name__}")
        segments = tuple(path.split("."))
        if not all(segments):
            raise ValueError(f"invalid path {path!r}: paths must be non-empty with no empty segments")
        key_paths.add(segments)
    return frozenset(key_paths)


def _redact(
    value: Any,
    key_names: frozenset[str],
    key_paths: frozenset[_KeyPath],
    replacement: str,
    location: _KeyPath,
    active: set[int],
) -> Any:
    if isinstance(value, Mapping):
        return _redact_mapping(value, key_names, key_paths, replacement, location, active)
    if isinstance(value, (list, tuple)):
        return _redact_sequence(value, key_names, key_paths, replacement, location, active)
    if isinstance(value, _SCALARS):
        return value
    label = ".".join(location) or _ROOT_LABEL
    raise TypeError(f"unsupported value type at {label}: {type(value).__name__}")


def _redact_mapping(
    value: Mapping[Any, Any],
    key_names: frozenset[str],
    key_paths: frozenset[_KeyPath],
    replacement: str,
    location: _KeyPath,
    active: set[int],
) -> dict[str, Any]:
    marker = _enter(value, active)
    try:
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                label = ".".join(location) or _ROOT_LABEL
                raise TypeError(f"mapping keys must be str at {label}, not {type(key).__name__}")
            child = (*location, key)
            if key in key_names or child in key_paths:
                result[key] = replacement
            else:
                result[key] = _redact(item, key_names, key_paths, replacement, child, active)
        return result
    finally:
        active.discard(marker)


def _redact_sequence(
    value: list[Any] | tuple[Any, ...],
    key_names: frozenset[str],
    key_paths: frozenset[_KeyPath],
    replacement: str,
    location: _KeyPath,
    active: set[int],
) -> list[Any] | tuple[Any, ...]:
    marker = _enter(value, active)
    try:
        items = [_redact(item, key_names, key_paths, replacement, location, active) for item in value]
    finally:
        active.discard(marker)
    return tuple(items) if isinstance(value, tuple) else items


def _enter(value: object, active: set[int]) -> int:
    marker = id(value)
    if marker in active:
        raise ValueError("cyclic structures cannot be redacted")
    active.add(marker)
    return marker
