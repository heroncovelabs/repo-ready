"""Flatten nested JSON values into dotted path keys and unflatten them back.

:func:`flatten_json` turns a JSON object or array into a flat ``dict`` that
maps dotted paths to leaf values; :func:`unflatten_json` rebuilds the original
structure.  The encoding is lossless and bijective, so
``unflatten_json(flatten_json(doc)) == doc`` for every flattenable document.

Path syntax
-----------
A path is a list of segments joined by ``.``.

* A list index is written as plain decimal digits without leading zeros
  (``0``, ``1``, ``12``).
* An object key is written verbatim, except that ``\\`` and ``.`` are
  escaped as ``\\\\`` and ``\\.``.  A key made only of ASCII digits is
  prefixed with ``\\`` so it cannot be mistaken for an index (key ``"0"``
  becomes ``\\0``).  The empty key is the empty segment.

For example ``{"a": [{"b.c": 1}], "7": None}`` flattens to
``{"a.0.b\\.c": 1, "\\7": None}``.

Leaves are JSON scalars (``None``, ``bool``, ``int``, finite ``float`` and
``str``) and empty containers (``{}`` and ``[]``), which keeps empty objects
and arrays intact across a round trip.

Validation
----------
Invalid input raises immediately and nothing is partially returned:

* :class:`TypeError` for a non-container root, a non-string object key, a
  non-mapping flat input, a non-string flat key or a non-JSON value.
* :class:`ValueError` for non-finite floats, reference cycles, an empty root
  array (it has no paths and so cannot round-trip), malformed or
  non-canonical paths, gaps in list indices, and key collisions such as
  ``"a"`` and ``"a.b"`` or ``"a.0"`` and ``"a.x"`` in the same flat mapping.

Output order is deterministic: :func:`flatten_json` emits paths in document
order and :func:`unflatten_json` builds object members in the order their
paths first appear, with array items ordered by index.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["flatten_json", "unflatten_json"]

_SEPARATOR = "."
_ESCAPE = "\\"
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_DIGITS_RE = re.compile(r"[0-9]+")

Segment = str | int


@dataclass
class _Leaf:
    value: Any
    origin: str


@dataclass
class _Branch:
    is_list: bool
    origin: str
    children: dict[Segment, _Leaf | _Branch] = field(default_factory=dict)


def _encode_key(key: str) -> str:
    escaped = key.replace(_ESCAPE, _ESCAPE * 2).replace(_SEPARATOR, _ESCAPE + _SEPARATOR)
    if _DIGITS_RE.fullmatch(key):
        return _ESCAPE + escaped
    return escaped


def _join(prefix: str | None, segment: str) -> str:
    return segment if prefix is None else prefix + _SEPARATOR + segment


def _check_scalar(value: Any, path: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path!r}: {value!r}")
        return
    raise TypeError(f"unsupported JSON value at {path!r}: {type(value).__name__}")


def flatten_json(document: dict[str, Any] | list[Any]) -> dict[str, Any]:
    """Flatten a JSON object or array into a ``{dotted_path: leaf}`` dict."""
    if not isinstance(document, (dict, list)):
        raise TypeError(f"root must be a dict or list, got {type(document).__name__}")
    if isinstance(document, list) and not document:
        raise ValueError("an empty root list cannot be flattened losslessly")
    flat: dict[str, Any] = {}
    _flatten_into(flat, document, None, set())
    return flat


def _flatten_into(flat: dict[str, Any], node: dict[str, Any] | list[Any], prefix: str | None, active: set[int]) -> None:
    where = "<root>" if prefix is None else prefix
    if id(node) in active:
        raise ValueError(f"reference cycle detected at {where!r}")
    if isinstance(node, dict):
        items: list[tuple[str, Any]] = []
        for key, value in node.items():
            if not isinstance(key, str):
                raise TypeError(f"object key at {where!r} must be str, got {type(key).__name__}")
            items.append((_encode_key(key), value))
    else:
        items = [(str(index), value) for index, value in enumerate(node)]

    active.add(id(node))
    for segment, value in items:
        path = _join(prefix, segment)
        if isinstance(value, (dict, list)) and value:
            _flatten_into(flat, value, path, active)
        elif isinstance(value, dict):
            flat[path] = {}
        elif isinstance(value, list):
            flat[path] = []
        else:
            _check_scalar(value, path)
            flat[path] = value
    active.discard(id(node))


def _split_path(path: str) -> list[Segment]:
    raw_segments: list[tuple[str, str, bool]] = []
    raw: list[str] = []
    decoded: list[str] = []
    escaped = False
    chars = iter(path)
    for char in chars:
        if char == _ESCAPE:
            following = next(chars, None)
            if following is None:
                raise ValueError(f"path {path!r} ends with a dangling escape")
            raw.append(char + following)
            decoded.append(following)
            escaped = True
        elif char == _SEPARATOR:
            raw_segments.append(("".join(raw), "".join(decoded), escaped))
            raw, decoded, escaped = [], [], False
        else:
            raw.append(char)
            decoded.append(char)
    raw_segments.append(("".join(raw), "".join(decoded), escaped))

    segments: list[Segment] = []
    for raw_text, text, was_escaped in raw_segments:
        if not was_escaped and _DIGITS_RE.fullmatch(text):
            if not _INDEX_RE.fullmatch(text):
                raise ValueError(f"path {path!r} has a list index with leading zeros: {text!r}")
            segments.append(int(text))
        elif _encode_key(text) != raw_text:
            raise ValueError(f"path {path!r} has a non-canonical segment: {raw_text!r}")
        else:
            segments.append(text)
    return segments


def _collision(path: str, other: str) -> ValueError:
    return ValueError(f"key collision: {path!r} conflicts with {other!r}")


def _leaf_value(value: Any, path: str) -> Any:
    if isinstance(value, dict) and not value:
        return {}
    if isinstance(value, list) and not value:
        return []
    if isinstance(value, (dict, list)):
        raise ValueError(f"value at {path!r} must be a leaf, got a non-empty {type(value).__name__}")
    _check_scalar(value, path)
    return value


def unflatten_json(flat: Mapping[str, Any]) -> dict[str, Any] | list[Any]:
    """Rebuild the nested JSON value encoded by :func:`flatten_json`."""
    if not isinstance(flat, Mapping):
        raise TypeError(f"flat input must be a mapping, got {type(flat).__name__}")
    root: _Branch | None = None
    for path, value in flat.items():
        if not isinstance(path, str):
            raise TypeError(f"flat keys must be str, got {type(path).__name__}")
        segments = _split_path(path)
        leaf = _Leaf(_leaf_value(value, path), path)
        if root is None:
            root = _Branch(isinstance(segments[0], int), path)
        _insert(root, segments, leaf)
    if root is None:
        return {}
    return _build(root)


def _insert(root: _Branch, segments: list[Segment], leaf: _Leaf) -> None:
    node = root
    for position, segment in enumerate(segments):
        if node.is_list != isinstance(segment, int):
            raise _collision(leaf.origin, node.origin)
        child = node.children.get(segment)
        if position == len(segments) - 1:
            if child is not None:
                raise _collision(leaf.origin, child.origin)
            node.children[segment] = leaf
        elif child is None:
            child = _Branch(isinstance(segments[position + 1], int), leaf.origin)
            node.children[segment] = child
            node = child
        elif isinstance(child, _Leaf):
            raise _collision(leaf.origin, child.origin)
        else:
            node = child


def _build(node: _Branch | _Leaf) -> Any:
    if isinstance(node, _Leaf):
        return node.value
    if not node.is_list:
        return {key: _build(child) for key, child in node.children.items()}
    indices = sorted(node.children)
    for expected, index in enumerate(indices):
        if index != expected:
            raise ValueError(f"list near {node.origin!r} is missing index {expected}")
    return [_build(node.children[index]) for index in indices]
