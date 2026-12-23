"""Flatten nested JSON objects into dotted path keys and unflatten them back.

``flatten`` turns a JSON object into a single-level ``dict`` whose keys are
paths joined by a separator (``"."`` by default) and whose values are JSON
scalars or empty containers. List items use their decimal index as the path
segment, so ``{"a": [{"b": 1}]}`` becomes ``{"a.0.b": 1}``.

``unflatten`` reverses the transformation. The round trip is lossless because
both directions reject anything that would make a path ambiguous:

- object keys must be non-empty, must not contain the separator and must not
  consist only of ASCII digits (those segments denote list indices);
- list indices must be canonical (no leading zeros) and contiguous from 0;
- a path may not be both a leaf and a prefix of another path, and a container
  may not mix index and key segments (key collisions).

Output is deterministic: object keys are emitted in sorted order and list
items in index order, independent of the input's insertion order. All
invalid input raises ``FlattenError`` (a ``ValueError``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

DEFAULT_SEPARATOR = "."

_INDEX_LIKE = re.compile(r"[0-9]+")
_CANONICAL_INDEX = re.compile(r"0|[1-9][0-9]*")


class FlattenError(ValueError):
    """Raised for input that cannot be flattened or unflattened losslessly."""


def flatten(data: Mapping[str, Any], sep: str = DEFAULT_SEPARATOR) -> dict[str, Any]:
    """Return ``data`` flattened into ``{dotted_path: leaf_value}``.

    Leaf values are ``None``, ``bool``, ``int``, finite ``float``, ``str`` or an
    empty ``dict``/``list``. An empty root object flattens to ``{}``.
    """
    _check_separator(sep)
    if not isinstance(data, Mapping):
        raise FlattenError(f"root must be a JSON object, got {type(data).__name__}")
    flat: dict[str, Any] = {}
    _flatten_into(flat, data, (), sep)
    return flat


def unflatten(flat: Mapping[str, Any], sep: str = DEFAULT_SEPARATOR) -> dict[str, Any]:
    """Rebuild the nested JSON object described by ``flat``.

    Raises ``FlattenError`` on malformed paths, invalid leaf values, key
    collisions, mixed index/key segments or non-contiguous list indices.
    """
    _check_separator(sep)
    if not isinstance(flat, Mapping):
        raise FlattenError(f"flat input must be a mapping, got {type(flat).__name__}")
    for key in flat:
        if not isinstance(key, str):
            raise FlattenError(f"flat keys must be strings, got {type(key).__name__}")
    root = _Branch()
    for key in sorted(flat):
        _insert(root, key, flat[key], sep)
    result = _build(root, "", sep)
    if not isinstance(result, dict):
        raise FlattenError("root must be a JSON object, but top-level segments are list indices")
    return result


class _Branch:
    """Intermediate node of the path tree built by ``unflatten``."""

    __slots__ = ("children",)

    def __init__(self) -> None:
        self.children: dict[str, Any] = {}


def _check_separator(sep: str) -> None:
    if not isinstance(sep, str) or not sep:
        raise FlattenError("separator must be a non-empty string")
    if any(char.isdigit() for char in sep):
        raise FlattenError(f"separator must not contain digits: {sep!r}")


def _check_scalar(value: Any, path: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FlattenError(f"non-finite float at {path!r}")
        return
    raise FlattenError(f"unsupported value type {type(value).__name__} at {path!r}")


def _check_leaf(value: Any, path: str) -> None:
    if isinstance(value, (dict, list)):
        if value:
            raise FlattenError(f"non-empty container at {path!r}; flat values must be leaves")
        return
    _check_scalar(value, path)


def _flatten_into(flat: dict[str, Any], node: Any, prefix: tuple[str, ...], sep: str) -> None:
    path = sep.join(prefix)
    if isinstance(node, Mapping):
        if not node and prefix:
            flat[path] = {}
            return
        for key in node:
            if not isinstance(key, str):
                raise FlattenError(f"object keys must be strings, got {type(key).__name__} at {path!r}")
            if not key:
                raise FlattenError(f"empty object key at {path!r}")
            if sep in key:
                raise FlattenError(f"object key {key!r} contains separator {sep!r}")
            if _INDEX_LIKE.fullmatch(key):
                raise FlattenError(f"object key {key!r} is ambiguous with a list index")
        for key in sorted(node):
            _flatten_into(flat, node[key], (*prefix, key), sep)
    elif isinstance(node, list):
        if not node:
            flat[path] = []
            return
        for index, item in enumerate(node):
            _flatten_into(flat, item, (*prefix, str(index)), sep)
    else:
        _check_scalar(node, path)
        flat[path] = node


def _insert(root: _Branch, key: str, value: Any, sep: str) -> None:
    segments = key.split(sep)
    for segment in segments:
        if not segment:
            raise FlattenError(f"empty path segment in {key!r}")
        if _INDEX_LIKE.fullmatch(segment) and not _CANONICAL_INDEX.fullmatch(segment):
            raise FlattenError(f"non-canonical list index {segment!r} in {key!r}")
    _check_leaf(value, key)
    node = root
    for depth, segment in enumerate(segments[:-1]):
        child = node.children.get(segment)
        if child is None:
            child = node.children[segment] = _Branch()
        elif not isinstance(child, _Branch):
            prefix = sep.join(segments[: depth + 1])
            raise FlattenError(f"key collision: {key!r} extends leaf {prefix!r}")
        node = child
    last = segments[-1]
    if last in node.children:
        raise FlattenError(f"key collision: {key!r} is both a leaf and a prefix")
    # Fresh empty containers keep the result from aliasing the caller's input.
    node.children[last] = type(value)() if isinstance(value, (dict, list)) else value


def _build(node: Any, path: str, sep: str) -> Any:
    if not isinstance(node, _Branch):
        return node
    segments = list(node.children)
    index_flags = {bool(_INDEX_LIKE.fullmatch(segment)) for segment in segments}
    if len(index_flags) > 1:
        raise FlattenError(f"key collision: mixed list indices and object keys under {path!r}")

    def child_path(segment: str) -> str:
        return f"{path}{sep}{segment}" if path else segment

    if index_flags == {True}:
        indices = sorted(int(segment) for segment in segments)
        if indices != list(range(len(indices))):
            raise FlattenError(f"list indices under {path!r} are not contiguous from 0: {indices}")
        return [_build(node.children[str(index)], child_path(str(index)), sep) for index in indices]
    return {segment: _build(node.children[segment], child_path(segment), sep) for segment in sorted(segments)}
