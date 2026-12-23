"""Recursively redact sensitive fields in nested JSON structures.

Fields are selected by an explicit set of key names (matched at any depth)
and/or dotted paths (matched from the root). Lists are transparent for path
matching, so ``"users.password"`` redacts the ``password`` key of every object
in a ``users`` list. The input is never mutated and key order is preserved, so
output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

DEFAULT_MASK = "[REDACTED]"

_SCALAR_TYPES = (str, int, float, bool, type(None))


def _normalize_keys(keys: Iterable[str], case_sensitive: bool) -> frozenset[str]:
    if isinstance(keys, (str, bytes)):
        raise TypeError("keys must be an iterable of strings, not a single string")
    normalized: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise TypeError(f"key names must be strings, got {type(key).__name__}")
        if not key:
            raise ValueError("key names must be non-empty")
        normalized.add(key if case_sensitive else key.casefold())
    return frozenset(normalized)


def _normalize_paths(
    paths: Iterable[str], case_sensitive: bool
) -> frozenset[tuple[str, ...]]:
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of strings, not a single string")
    normalized: set[tuple[str, ...]] = set()
    for path in paths:
        if not isinstance(path, str):
            raise TypeError(f"paths must be strings, got {type(path).__name__}")
        segments = tuple(path.split("."))
        if any(not segment for segment in segments):
            raise ValueError(f"invalid dotted path {path!r}: empty segment")
        if not case_sensitive:
            segments = tuple(segment.casefold() for segment in segments)
        normalized.add(segments)
    return frozenset(normalized)


def redact(
    data: Any,
    *,
    keys: Iterable[str] = (),
    paths: Iterable[str] = (),
    mask: Any = DEFAULT_MASK,
    case_sensitive: bool = True,
) -> Any:
    """Return a copy of ``data`` with matching fields replaced by ``mask``.

    ``data`` must consist only of JSON types: ``dict`` with ``str`` keys,
    ``list``, ``str``, ``int``, ``float``, ``bool`` and ``None``.

    Raises:
        TypeError: if ``data`` holds non-JSON values, or if ``keys``/``paths``
            are not iterables of strings, ``mask`` is not a JSON scalar, or
            ``case_sensitive`` is not a bool.
        ValueError: if a key name is empty, a path has an empty segment, no
            selector is given, or ``data`` contains a reference cycle.
    """
    if not isinstance(case_sensitive, bool):
        raise TypeError("case_sensitive must be a bool")
    if not isinstance(mask, _SCALAR_TYPES):
        raise TypeError(f"mask must be a JSON scalar, got {type(mask).__name__}")
    key_set = _normalize_keys(keys, case_sensitive)
    path_set = _normalize_paths(paths, case_sensitive)
    if not key_set and not path_set:
        raise ValueError("at least one key name or dotted path is required")

    active: set[int] = set()

    def walk(node: Any, path: tuple[str, ...]) -> Any:
        if isinstance(node, _SCALAR_TYPES):
            return node
        if not isinstance(node, (dict, list)):
            raise TypeError(f"unsupported JSON value type: {type(node).__name__}")
        if id(node) in active:
            raise ValueError("data contains a reference cycle")
        active.add(id(node))
        try:
            if isinstance(node, list):
                return [walk(item, path) for item in node]
            result: dict[str, Any] = {}
            for key, value in node.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"object keys must be strings, got {type(key).__name__}"
                    )
                match_key = key if case_sensitive else key.casefold()
                child_path = (*path, match_key)
                if match_key in key_set or child_path in path_set:
                    result[key] = mask
                else:
                    result[key] = walk(value, child_path)
            return result
        finally:
            active.discard(id(node))

    return walk(data, ())
