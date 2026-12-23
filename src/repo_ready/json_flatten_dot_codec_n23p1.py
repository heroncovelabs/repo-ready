"""Flatten nested JSON objects into dotted path keys and unflatten them back.

:func:`flatten` turns a JSON object into a single-level dict whose keys are
dotted paths and whose values are leaves; :func:`unflatten` reverses it.
``unflatten(flatten(doc)) == doc`` holds for every JSON object ``doc``.

Path syntax
-----------
A flat key is a sequence of segments joined by ``.``:

* A list index is written as its canonical decimal form (``0``, ``1``, ``12``).
* An object member name is written verbatim, except that ``.`` and ``\\`` are
  escaped as ``\\.`` and ``\\\\``, and a name made only of ASCII digits is
  prefixed with ``\\`` so it cannot be mistaken for a list index.  The empty
  string is a valid member name and yields an empty segment.

So ``{"a": [{"b.c": 1}], "7": 2}`` flattens to ``{"a.0.b\\.c": 1, "\\7": 2}``.

Leaves are ``None``, ``bool``, ``int``, finite ``float``, ``str`` and the
empty containers ``{}`` and ``[]`` (kept so that they survive a round trip).
The top-level value must be a ``dict``.

Invalid input
-------------
Both functions raise ``TypeError`` for values of the wrong type and
``ValueError`` for malformed content: non-finite floats, reference cycles,
malformed or non-canonical flat keys, non-empty containers as flat values,
gaps in list indices, and key collisions, i.e. one flat key that is a path
prefix of another (``"a"`` and ``"a.b"``) or one container addressed both by
list index and by member name (``"a.0"`` and ``"a.x"``).

Output order is deterministic: :func:`flatten` follows the insertion order of
the input dicts, :func:`unflatten` the order of the flat keys, with list items
always placed by index.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

__all__ = ["flatten", "unflatten"]

JSONScalar = None | bool | int | float | str
JSONValue = Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_DIGITS_RE = re.compile(r"[0-9]+")

Segment = str | int


def _check_scalar(value: object, where: str) -> None:
    """Reject values that are not JSON scalars; ``where`` names the location."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float {value!r} at {where}")
        return
    raise TypeError(f"unsupported JSON value of type {type(value).__name__} at {where}")


def _escape_key(key: str) -> str:
    escaped = key.replace("\\", "\\\\").replace(".", "\\.")
    if _DIGITS_RE.fullmatch(key):
        escaped = "\\" + escaped
    return escaped


def _encode(segments: list[Segment]) -> str:
    return ".".join(str(seg) if isinstance(seg, int) else _escape_key(seg) for seg in segments)


def _describe(segments: list[Segment]) -> str:
    return repr(_encode(segments)) if segments else "the root"


def flatten(document: dict[str, JSONValue]) -> dict[str, JSONScalar | dict | list]:
    """Flatten the JSON object ``document`` into ``{dotted_path: leaf}``.

    Raises ``TypeError`` when ``document`` is not a dict, when an object key is
    not a ``str`` or when a value is not a JSON type, and ``ValueError`` for
    non-finite floats and reference cycles.
    """
    if not isinstance(document, dict):
        raise TypeError(f"document must be a dict, got {type(document).__name__}")

    flat: dict[str, JSONScalar | dict | list] = {}
    active: set[int] = set()

    def walk(value: JSONValue, path: list[Segment]) -> None:
        if isinstance(value, dict):
            items: list[tuple[Segment, JSONValue]] = []
            for key, child in value.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"object keys must be str, got {type(key).__name__} at {_describe(path)}"
                    )
                items.append((key, child))
        elif isinstance(value, list):
            items = list(enumerate(value))
        else:
            _check_scalar(value, _describe(path))
            flat[_encode(path)] = value
            return

        if not items:
            if path:
                flat[_encode(path)] = {} if isinstance(value, dict) else []
            return
        if id(value) in active:
            raise ValueError(f"reference cycle at {_describe(path)}")
        active.add(id(value))
        for segment, child in items:
            walk(child, [*path, segment])
        active.discard(id(value))

    walk(document, [])
    return flat


def _parse_key(flat_key: str) -> list[Segment]:
    """Split ``flat_key`` into segments, rejecting malformed or non-canonical keys."""
    segments: list[Segment] = []
    chars: list[str] = []
    escaped = False
    index = 0
    while index < len(flat_key):
        char = flat_key[index]
        if char == "\\":
            if index + 1 == len(flat_key):
                raise ValueError(f"dangling escape at end of flat key {flat_key!r}")
            chars.append(flat_key[index + 1])
            escaped = True
            index += 2
            continue
        if char == ".":
            segments.append(_finish_segment("".join(chars), escaped))
            chars = []
            escaped = False
        else:
            chars.append(char)
        index += 1
    segments.append(_finish_segment("".join(chars), escaped))

    if _encode(segments) != flat_key:
        raise ValueError(f"non-canonical flat key {flat_key!r} (expected {_encode(segments)!r})")
    return segments


def _finish_segment(text: str, escaped: bool) -> Segment:
    if not escaped and _INDEX_RE.fullmatch(text):
        return int(text)
    return text


@dataclass
class _Leaf:
    value: JSONScalar | dict | list
    origin: str


@dataclass
class _Branch:
    origin: str
    is_list: bool
    children: dict[Segment, _Branch | _Leaf] = field(default_factory=dict)


def _check_flat_value(value: object, flat_key: str) -> JSONScalar | dict | list:
    if isinstance(value, (dict, list)):
        if value:
            raise ValueError(
                f"flat value for {flat_key!r} must be a scalar or an empty container"
            )
        return {} if isinstance(value, dict) else []
    _check_scalar(value, repr(flat_key))
    return value


def unflatten(flat: dict[str, JSONScalar | dict | list]) -> dict[str, JSONValue]:
    """Rebuild the nested JSON object described by the flat mapping ``flat``.

    Raises ``TypeError`` when ``flat`` is not a dict, a flat key is not a
    ``str`` or a value is not a JSON type, and ``ValueError`` for malformed
    keys, non-empty container values, key collisions and list index gaps.
    """
    if not isinstance(flat, dict):
        raise TypeError(f"flat must be a dict, got {type(flat).__name__}")

    root = _Branch(origin="", is_list=False)
    for flat_key, raw_value in flat.items():
        if not isinstance(flat_key, str):
            raise TypeError(f"flat keys must be str, got {type(flat_key).__name__}")
        value = _check_flat_value(raw_value, flat_key)
        segments = _parse_key(flat_key)

        node = root
        for depth, segment in enumerate(segments):
            if isinstance(segment, int) != node.is_list:
                if node is root:
                    raise ValueError(f"flat key {flat_key!r} starts with a list index")
                raise ValueError(
                    f"key collision: {flat_key!r} and {node.origin!r} address "
                    f"{_describe(segments[:depth])} as both a list and an object"
                )
            child = node.children.get(segment)
            is_last = depth == len(segments) - 1
            if child is None:
                if is_last:
                    node.children[segment] = _Leaf(value, flat_key)
                    break
                child = _Branch(origin=flat_key, is_list=isinstance(segments[depth + 1], int))
                node.children[segment] = child
            elif isinstance(child, _Leaf) or is_last:
                raise ValueError(f"key collision: {flat_key!r} and {child.origin!r}")
            node = child

    return _build(root, [])


def _build(node: _Branch, path: list[Segment]) -> JSONValue:
    if not node.is_list:
        return {
            key: child.value if isinstance(child, _Leaf) else _build(child, [*path, key])
            for key, child in node.children.items()
        }
    items = []
    for index in range(len(node.children)):
        child = node.children.get(index)
        if child is None:
            raise ValueError(f"list at {_describe(path)} is missing index {index}")
        items.append(child.value if isinstance(child, _Leaf) else _build(child, [*path, index]))
    return items
