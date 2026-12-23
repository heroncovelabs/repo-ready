"""Recursively redact sensitive fields in nested JSON structures.

Sensitive fields are selected by an explicit set of key names (matched at any
depth) or dotted paths (matched from the root). Lists are traversed
transparently: they do not consume a path segment.
"""

from __future__ import annotations

from typing import Any, Iterable

DEFAULT_MASK = "***REDACTED***"


class RedactionError(ValueError):
    """Raised for invalid redaction configuration or input data."""


def _validate_names(items: Iterable[str] | None, label: str, dotted: bool) -> frozenset[str]:
    if items is None:
        return frozenset()
    if isinstance(items, (str, bytes)):
        raise RedactionError(f"{label} must be an iterable of strings, not a single string")
    out: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise RedactionError(f"{label} entries must be strings: {item!r}")
        if item == "":
            raise RedactionError(f"{label} entries must not be empty")
        if dotted:
            if any(part == "" for part in item.split(".")):
                raise RedactionError(f"{label} entry has an empty segment: {item!r}")
        elif "." in item:
            raise RedactionError(f"{label} entry must not contain '.': {item!r}")
        out.add(item)
    return frozenset(out)


def redact(
    data: Any,
    keys: Iterable[str] | None = None,
    paths: Iterable[str] | None = None,
    mask: Any = DEFAULT_MASK,
) -> Any:
    """Return a deep copy of ``data`` with matching fields replaced by ``mask``.

    ``keys`` are key names redacted at any depth; ``paths`` are dotted paths
    from the root. Input is never mutated. Raises RedactionError for invalid
    configuration, non-string dict keys, or non-JSON values.
    """
    key_set = _validate_names(keys, "keys", dotted=False)
    path_set = frozenset(tuple(p.split(".")) for p in _validate_names(paths, "paths", dotted=True))
    if not key_set and not path_set:
        raise RedactionError("at least one key or path must be given")
    return _walk(data, key_set, path_set, mask, ())


def _walk(
    node: Any,
    keys: frozenset[str],
    paths: frozenset[tuple[str, ...]],
    mask: Any,
    trail: tuple[str, ...],
) -> Any:
    if isinstance(node, dict):
        result: dict[str, Any] = {}
        for k, v in node.items():
            if not isinstance(k, str):
                raise RedactionError(f"object keys must be strings: {k!r}")
            here = trail + (k,)
            if k in keys or here in paths:
                result[k] = mask
            else:
                result[k] = _walk(v, keys, paths, mask, here)
        return result
    if isinstance(node, (list, tuple)):
        return [_walk(item, keys, paths, mask, trail) for item in node]
    if node is None or isinstance(node, (str, int, float, bool)):
        return node
    raise RedactionError(f"unsupported value type: {type(node).__name__}")
