"""Recursively redact sensitive fields in nested JSON structures.

Fields are selected in two ways:

* ``keys``: bare key names redacted wherever they appear, at any depth.
* ``paths``: dotted paths from the document root, e.g. ``"db.password"``.
  Lists are transparent for path matching, so ``"users.token"`` matches the
  ``token`` key of every object inside a ``users`` list.

The input is never mutated; a new structure is returned with dict key order
preserved, so output is deterministic for a given input.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEFAULT_PLACEHOLDER = "[REDACTED]"

_SCALAR_TYPES = (str, int, float, bool, type(None))


def _normalize_names(values: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{label} must be an iterable of strings, not {type(values).__name__}")
    names: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{label} entries must be strings, got {type(value).__name__}")
        if not value:
            raise ValueError(f"{label} entries must be non-empty strings")
        names.add(value)
    return frozenset(names)


def _normalize_paths(paths: Iterable[str]) -> frozenset[tuple[str, ...]]:
    parsed: set[tuple[str, ...]] = set()
    for path in _normalize_names(paths, "paths"):
        segments = tuple(path.split("."))
        if any(not segment for segment in segments):
            raise ValueError(f"invalid dotted path {path!r}: empty segment")
        parsed.add(segments)
    return frozenset(parsed)


def _location(trail: tuple[str, ...]) -> str:
    return ".".join(trail) or "<root>"


def _redact(
    value: Any,
    trail: tuple[str, ...],
    keys: frozenset[str],
    paths: frozenset[tuple[str, ...]],
    placeholder: str,
) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"non-string key {key!r} at {_location(trail)}; JSON object keys must be strings"
                )
            child_trail = trail + (key,)
            if key in keys or child_trail in paths:
                result[key] = placeholder
            else:
                result[key] = _redact(child, child_trail, keys, paths, placeholder)
        return result
    if isinstance(value, list):
        return [_redact(item, trail, keys, paths, placeholder) for item in value]
    if isinstance(value, _SCALAR_TYPES):
        return value
    raise TypeError(f"unsupported value of type {type(value).__name__} at {_location(trail)}")


def redact(
    data: Any,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    placeholder: str = DEFAULT_PLACEHOLDER,
) -> Any:
    """Return a copy of ``data`` with matching fields replaced by ``placeholder``.

    ``data`` must be JSON-compatible: dicts with string keys, lists, strings,
    numbers, booleans and ``None``. Matching is case-sensitive and exact.

    Raises:
        TypeError: if ``keys``/``paths`` are not iterables of strings, if
            ``placeholder`` is not a string, or if ``data`` contains a value or
            key that is not JSON-compatible.
        ValueError: if a key or path is empty, or a path has an empty segment.
    """
    key_set = _normalize_names(keys, "keys")
    path_set = _normalize_paths(paths)
    if not isinstance(placeholder, str):
        raise TypeError(f"placeholder must be a string, not {type(placeholder).__name__}")
    return _redact(data, (), key_set, path_set, placeholder)
