"""Recursively redact sensitive fields in nested JSON-like structures.

A field is redacted when either

* its key name is listed in ``keys`` (matched exactly, case-sensitively, at
  any depth), or
* its full dotted path from the root is listed in ``paths`` (for example
  ``"user.password"`` matches only ``{"user": {"password": ...}}``).

Lists are traversed transparently and do not contribute a path segment, so
``"items.secret"`` redacts ``secret`` inside every element of a top-level
``items`` list.  Dotted paths are split on ``"."``; a key whose name contains
a dot can therefore only be targeted through ``keys``.

The redactor never mutates its input.  It returns a new structure with the
same shape and key order, which makes its output deterministic.  Only the
Python standard library is used.
"""

from collections.abc import Iterable, Mapping
from typing import Any, Final

__all__ = ["DEFAULT_MASK", "redact"]

DEFAULT_MASK: Final[str] = "***"

_Path = tuple[str, ...]


def redact(
    value: Any,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    mask: Any = DEFAULT_MASK,
) -> Any:
    """Return a copy of ``value`` with every matching field replaced by ``mask``.

    Args:
        value: A JSON-like value: ``dict`` (with ``str`` keys), ``list``,
            ``tuple``, ``str``, ``int``, ``float``, ``bool`` or ``None``.
        keys: Key names to redact at any depth.
        paths: Dotted paths from the root to redact.
        mask: Replacement value for each redacted field.

    Returns:
        A new structure of the same shape as ``value``.  Lists stay lists and
        tuples stay tuples.

    Raises:
        TypeError: If ``keys`` or ``paths`` is a bare string or contains
            non-string items, or if ``value`` holds an unsupported type or a
            mapping with non-string keys.
        ValueError: If a key or path is empty, a path has an empty segment,
            or ``value`` contains a reference cycle.
    """
    key_set = _normalize_keys(keys)
    path_set = _normalize_paths(paths)
    return _redact(value, (), key_set, path_set, mask, set())


def _normalize_keys(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, str):
        raise TypeError("keys must be an iterable of strings, not a single string")
    normalized: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"key names must be str, got {type(key).__name__}")
        if not key:
            raise ValueError("key names must not be empty")
        normalized.add(key)
    return frozenset(normalized)


def _normalize_paths(paths: Iterable[str]) -> frozenset[_Path]:
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of strings, not a single string")
    normalized: set[_Path] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError(f"paths must be str, got {type(path).__name__}")
        segments = tuple(path.split("."))
        if not path or any(not segment for segment in segments):
            raise ValueError(f"invalid dotted path: {path!r}")
        normalized.add(segments)
    return frozenset(normalized)


def _redact(
    value: Any,
    prefix: _Path,
    keys: frozenset[str],
    paths: frozenset[_Path],
    mask: Any,
    active: set[int],
) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (Mapping, list, tuple)):
        container_id = id(value)
        if container_id in active:
            raise ValueError("cannot redact a structure containing a reference cycle")
        active.add(container_id)
        try:
            if isinstance(value, Mapping):
                return _redact_mapping(value, prefix, keys, paths, mask, active)
            items = [_redact(item, prefix, keys, paths, mask, active) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        finally:
            active.discard(container_id)
    raise TypeError(f"unsupported value type: {type(value).__name__}")


def _redact_mapping(
    value: Mapping[Any, Any],
    prefix: _Path,
    keys: frozenset[str],
    paths: frozenset[_Path],
    mask: Any,
    active: set[int],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"mapping keys must be str, got {type(key).__name__}")
        path = (*prefix, key)
        if key in keys or path in paths:
            result[key] = mask
        else:
            result[key] = _redact(item, path, keys, paths, mask, active)
    return result
