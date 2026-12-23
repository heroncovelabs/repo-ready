"""Flatten nested JSON objects into dotted path keys and unflatten them back.

:func:`flatten` turns a JSON object (a mapping with ``str`` keys whose values
are JSON objects, arrays or scalars) into a flat ``dict`` that maps dotted
paths to leaf values.  :func:`unflatten` reverses it, so
``unflatten(flatten(data)) == data`` for every valid ``data``.

Path syntax
-----------
A path is a sequence of segments joined by ``.``.  Array elements use their
decimal index (``"items.0.name"``).  Object keys are escaped so the mapping
stays lossless:

* ``\\`` becomes ``\\\\`` and ``.`` becomes ``\\.``;
* a key made only of ASCII digits gets a leading ``\\`` (``"7"`` becomes
  ``"\\7"``) so it is not read back as an array index;
* the empty key is an empty segment (``{"a": {"": 1}}`` gives ``"a."``).

When decoding, a backslash makes the next character literal and marks the
segment as an object key.  An unescaped segment of ASCII digits is an array
index and must be canonical (``"0"`` or no leading zero).

Leaves
------
Leaves are ``None``, ``bool``, ``int``, ``str``, finite ``float`` and *empty*
objects or arrays, which are kept as ``{}`` or ``[]`` values so they survive
the round trip.  An empty root object flattens to ``{}``.

Errors
------
``TypeError`` is raised for non-mapping roots, non-``str`` keys and values
that are not JSON.  ``ValueError`` is raised for non-finite floats, cyclic
input, malformed paths, non-empty container values in flat input and arrays
with missing indices.  :class:`KeyCollisionError` (a ``ValueError``) is raised
when two flat keys name the same position, or when one key needs a position
to be a leaf or array while another needs it to be an object (``"a"`` with
``"a.b"``, or ``"a.0"`` with ``"a.b"``).

Output is deterministic: :func:`flatten` emits keys in depth-first input
order and :func:`unflatten` builds objects in order of first appearance and
arrays in index order.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["SEPARATOR", "KeyCollisionError", "flatten", "unflatten"]

SEPARATOR = "."
_ESCAPE = "\\"
_DIGITS = re.compile(r"[0-9]+")

Segment = str | int


class KeyCollisionError(ValueError):
    """Raised when flat keys map to the same or to conflicting nested positions."""


def _escape_key(key: str) -> str:
    escaped = key.replace(_ESCAPE, _ESCAPE * 2).replace(SEPARATOR, _ESCAPE + SEPARATOR)
    if _DIGITS.fullmatch(key):
        return _ESCAPE + escaped
    return escaped


def _join(segments: list[Segment]) -> str:
    return SEPARATOR.join(str(s) if isinstance(s, int) else _escape_key(s) for s in segments)


def _describe(path: str | None) -> str:
    return "the root" if path is None else f"path {path!r}"


def _check_scalar(value: object, path: str | None) -> object:
    """Return ``value`` if it is a JSON scalar, otherwise raise."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float {value!r} at {_describe(path)}")
        return value
    raise TypeError(f"unsupported value of type {type(value).__name__} at {_describe(path)}")


def _flatten_into(value: object, path: str | None, flat: dict[str, Any], active: set[int]) -> None:
    if isinstance(value, Mapping):
        items: list[tuple[str, object]] = []
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"object key {key!r} at {_describe(path)} is not a str")
            items.append((_escape_key(key), child))
        empty: dict[str, Any] | list[Any] = {}
    elif isinstance(value, list):
        items = [(str(index), child) for index, child in enumerate(value)]
        empty = []
    else:
        assert path is not None
        flat[path] = _check_scalar(value, path)
        return

    if not items:
        if path is not None:
            flat[path] = empty
        return
    if id(value) in active:
        raise ValueError(f"cyclic reference at {_describe(path)}")
    active.add(id(value))
    for segment, child in items:
        _flatten_into(child, segment if path is None else path + SEPARATOR + segment, flat, active)
    active.remove(id(value))


def flatten(data: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten the JSON object ``data`` into a ``dict`` of dotted path keys.

    Raises ``TypeError`` if ``data`` is not a mapping or holds non-JSON
    content, and ``ValueError`` for non-finite floats or cycles.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"data must be a mapping, got {type(data).__name__}")
    flat: dict[str, Any] = {}
    _flatten_into(data, None, flat, set())
    return flat


def _finish_segment(chars: list[str], escaped: bool, key: str) -> Segment:
    text = "".join(chars)
    if escaped or not _DIGITS.fullmatch(text):
        return text
    if len(text) > 1 and text[0] == "0":
        raise ValueError(f"flat key {key!r} has non-canonical array index {text!r}")
    return int(text)


def _split_key(key: str) -> list[Segment]:
    """Decode a flat key into object-key (``str``) and index (``int``) segments."""
    segments: list[Segment] = []
    chars: list[str] = []
    escaped = False
    index = 0
    while index < len(key):
        char = key[index]
        if char == _ESCAPE:
            if index + 1 == len(key):
                raise ValueError(f"flat key {key!r} ends with a dangling escape")
            chars.append(key[index + 1])
            escaped = True
            index += 2
            continue
        if char == SEPARATOR:
            segments.append(_finish_segment(chars, escaped, key))
            chars = []
            escaped = False
        else:
            chars.append(char)
        index += 1
    segments.append(_finish_segment(chars, escaped, key))
    return segments


@dataclass
class _Leaf:
    value: object
    origin: str


@dataclass
class _Branch:
    is_array: bool
    origin: str
    path: str
    children: dict[Segment, _Leaf | _Branch] = field(default_factory=dict)


def _check_leaf(value: object, key: str) -> object:
    """Return a fresh copy of the leaf ``value`` stored under flat ``key``."""
    if isinstance(value, (Mapping, list)):
        if value:
            raise ValueError(f"value at flat key {key!r} must be a scalar or an empty object/array")
        return {} if isinstance(value, Mapping) else []
    return _check_scalar(value, key)


def _insert(root: _Branch, segments: list[Segment], value: object, key: str) -> None:
    node = root
    for depth, segment in enumerate(segments):
        existing = node.children.get(segment)
        if depth == len(segments) - 1:
            if existing is not None:
                raise KeyCollisionError(f"flat key {key!r} collides with {existing.origin!r}")
            node.children[segment] = _Leaf(value, key)
            return
        wants_array = isinstance(segments[depth + 1], int)
        if existing is None:
            existing = _Branch(wants_array, key, _join(segments[: depth + 1]))
            node.children[segment] = existing
        elif isinstance(existing, _Leaf) or existing.is_array != wants_array:
            raise KeyCollisionError(f"flat key {key!r} conflicts with {existing.origin!r}")
        node = existing


def _build(node: _Leaf | _Branch) -> Any:
    if isinstance(node, _Leaf):
        return node.value
    if not node.is_array:
        return {segment: _build(child) for segment, child in node.children.items()}
    indices = sorted(node.children)
    for expected, actual in enumerate(indices):
        if expected != actual:
            raise ValueError(f"array at path {node.path!r} is missing index {expected}")
    return [_build(node.children[index]) for index in indices]


def unflatten(flat: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild the nested JSON object described by the dotted-key mapping ``flat``.

    Raises ``TypeError`` for non-mapping input, non-``str`` keys or non-JSON
    values, ``ValueError`` for malformed keys, invalid values, top-level array
    indices or arrays with missing indices, and :class:`KeyCollisionError`
    when keys collide.
    """
    if not isinstance(flat, Mapping):
        raise TypeError(f"flat must be a mapping, got {type(flat).__name__}")
    root = _Branch(is_array=False, origin="", path="")
    for key, value in flat.items():
        if not isinstance(key, str):
            raise TypeError(f"flat key {key!r} is not a str")
        leaf = _check_leaf(value, key)
        segments = _split_key(key)
        if isinstance(segments[0], int):
            raise ValueError(f"flat key {key!r} starts with an array index but the root is an object")
        _insert(root, segments, leaf, key)
    return _build(root)
