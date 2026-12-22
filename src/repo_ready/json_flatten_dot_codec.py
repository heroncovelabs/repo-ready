"""Flatten nested JSON objects into dotted path keys and unflatten them back.

:func:`flatten` turns a JSON object (a ``dict`` with ``str`` keys) into a flat
``dict`` mapping path strings to leaf values; :func:`unflatten` reverses it.
The round trip ``unflatten(flatten(doc)) == doc`` holds for every valid
document.

Path syntax
-----------
A path is a sequence of segments joined by ``sep`` (default ``"."``).

* A list element is addressed by its index written as plain ASCII digits
  without leading zeros (``"items.0"``).
* An object member is addressed by its name with ``\\`` and ``sep`` escaped
  as ``\\\\`` and ``\\<sep>``.  A name made only of ASCII digits is
  additionally prefixed with ``\\`` (``{"7": 1}`` becomes ``"\\7"``) so it
  can never be confused with a list index.

When parsing (:func:`parse_path`), ``\\`` followed by any character stands
for that character and marks the segment as an object member name; a trailing
lone ``\\`` is invalid.

Leaves
------
Leaves are ``None``, ``bool``, ``int``, finite ``float`` and ``str`` values,
plus empty ``dict`` and ``list`` values, which are kept as leaves so they
survive the round trip.

Errors
------
``TypeError`` is raised for values that are not JSON (non-``str`` keys,
unsupported leaf types, non-``dict`` roots) and ``ValueError`` for malformed
input (non-finite floats, reference cycles, bad separators, malformed paths,
sparse list indices).  :class:`KeyCollisionError`, a ``ValueError``, is
raised when two flat keys address the same location or when one key needs a
location to be a leaf while another needs it to be a container, or a list
while another needs an object.

Output is deterministic: :func:`flatten` emits keys in depth-first document
order and :func:`unflatten` builds objects in first-seen key order.  Only the
Python standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Union

__all__ = ["KeyCollisionError", "Segment", "flatten", "parse_path", "unflatten"]

_ESCAPE = "\\"
_DIGITS = re.compile(r"[0-9]+")

Segment = Union[str, int]


class KeyCollisionError(ValueError):
    """Two flat keys claim the same or conflicting locations."""


def _check_sep(sep: str) -> None:
    if not isinstance(sep, str):
        raise TypeError(f"sep must be a str, got {type(sep).__name__}")
    if len(sep) != 1:
        raise ValueError(f"sep must be a single character, got {sep!r}")
    if sep == _ESCAPE or sep.isdigit():
        raise ValueError(f"sep must not be a backslash or a digit, got {sep!r}")


def _check_scalar(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {where!r}: {value!r}")
        return
    raise TypeError(f"unsupported JSON value type at {where!r}: {type(value).__name__}")


def _encode_key(key: str, sep: str) -> str:
    escaped = key.replace(_ESCAPE, _ESCAPE * 2).replace(sep, _ESCAPE + sep)
    if _DIGITS.fullmatch(key):
        return _ESCAPE + escaped
    return escaped


def flatten(data: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    """Flatten a JSON object into a ``{path: leaf}`` mapping."""
    _check_sep(sep)
    if not isinstance(data, dict):
        raise TypeError(f"root must be a dict, got {type(data).__name__}")
    out: dict[str, Any] = {}
    _flatten_into(data, [], sep, out, set())
    return out


def _flatten_into(
    node: Any, prefix: list[str], sep: str, out: dict[str, Any], active: set[int]
) -> None:
    where = sep.join(prefix)
    if isinstance(node, (dict, list)):
        if prefix and not node:
            out[where] = {} if isinstance(node, dict) else []
            return
        if id(node) in active:
            raise ValueError(f"reference cycle at {where!r}")
        active.add(id(node))
        if isinstance(node, dict):
            for key, child in node.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"object keys must be str, got {type(key).__name__} at {where!r}"
                    )
                _flatten_into(child, prefix + [_encode_key(key, sep)], sep, out, active)
        else:
            for index, child in enumerate(node):
                _flatten_into(child, prefix + [str(index)], sep, out, active)
        active.discard(id(node))
        return
    _check_scalar(node, where)
    out[where] = node


def parse_path(path: str, sep: str = ".") -> tuple[Segment, ...]:
    """Split a flat key into segments: ``str`` member names or ``int`` indices."""
    _check_sep(sep)
    if not isinstance(path, str):
        raise TypeError(f"flat keys must be str, got {type(path).__name__}")
    segments: list[Segment] = []
    chars: list[str] = []
    escaped = False
    i = 0
    while i <= len(path):
        if i == len(path) or path[i] == sep:
            text = "".join(chars)
            if not escaped and _DIGITS.fullmatch(text):
                if len(text) > 1 and text[0] == "0":
                    raise ValueError(f"list index with leading zero in {path!r}")
                segments.append(int(text))
            else:
                segments.append(text)
            chars = []
            escaped = False
        elif path[i] == _ESCAPE:
            if i + 1 == len(path):
                raise ValueError(f"dangling escape at end of {path!r}")
            i += 1
            chars.append(path[i])
            escaped = True
        else:
            chars.append(path[i])
        i += 1
    return tuple(segments)


@dataclass
class _Leaf:
    value: Any


@dataclass
class _Branch:
    is_list: bool
    children: dict[Segment, Union[_Branch, _Leaf]] = field(default_factory=dict)


def unflatten(flat: dict[str, Any], sep: str = ".") -> dict[str, Any]:
    """Rebuild the nested JSON object described by a ``{path: leaf}`` mapping."""
    _check_sep(sep)
    if not isinstance(flat, dict):
        raise TypeError(f"flat mapping must be a dict, got {type(flat).__name__}")
    root = _Branch(is_list=False)
    for path, value in flat.items():
        segments = parse_path(path, sep)
        if isinstance(value, (dict, list)):
            if value:
                raise ValueError(f"non-empty container value at {path!r}")
        else:
            _check_scalar(value, path)
        _insert(root, path, segments, value)
    return _build(root, ())


def _insert(root: _Branch, path: str, segments: tuple[Segment, ...], value: Any) -> None:
    if isinstance(segments[0], int):
        raise ValueError(f"{path!r}: root is an object, so it cannot start with an index")
    node = root
    for depth, segment in enumerate(segments):
        if isinstance(segment, int) != node.is_list:
            expected = "list index" if node.is_list else "object key"
            raise KeyCollisionError(
                f"{path!r}: expected {expected} at segment {depth}, got {segment!r}"
            )
        child = node.children.get(segment)
        if depth == len(segments) - 1:
            if child is not None:
                raise KeyCollisionError(f"{path!r} collides with another key")
            node.children[segment] = _Leaf(value)
            return
        if child is None:
            child = _Branch(is_list=isinstance(segments[depth + 1], int))
            node.children[segment] = child
        elif isinstance(child, _Leaf):
            raise KeyCollisionError(f"{path!r} descends into a leaf set by another key")
        node = child


def _build(node: Union[_Branch, _Leaf], location: tuple[Segment, ...]) -> Any:
    if isinstance(node, _Leaf):
        value = node.value
        if isinstance(value, dict):
            return {}
        if isinstance(value, list):
            return []
        return value
    if not node.is_list:
        return {
            key: _build(child, location + (key,)) for key, child in node.children.items()
        }
    count = len(node.children)
    if set(node.children) != set(range(count)):
        indices = sorted(node.children)
        raise ValueError(
            f"list indices at {list(location)!r} are not contiguous from 0: {indices}"
        )
    return [_build(node.children[index], location + (index,)) for index in range(count)]
