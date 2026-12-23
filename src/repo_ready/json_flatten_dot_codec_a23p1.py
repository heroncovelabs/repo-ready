"""Flatten nested JSON objects into dotted path keys and unflatten them back.

:func:`flatten` turns a JSON object (a ``dict`` with ``str`` keys) into a flat
``dict`` mapping dotted paths to leaf values; :func:`unflatten` reverses it.
The encoding is lossless, so ``unflatten(flatten(doc)) == doc`` holds for every
valid document, and ``flatten(unflatten(flat)) == flat`` holds for every flat
mapping that :func:`unflatten` accepts.

Path syntax
-----------
* Path segments are joined with ``.``.
* A list element's segment is its index in canonical decimal form (``0``,
  ``1``, ``12``; never ``01``).
* An object member's segment is its key with ``\\`` written as ``\\\\`` and
  ``.`` written as ``\\.``.  A key made only of ASCII digits is prefixed with
  ``\\`` (``"0"`` becomes ``\\0``) so it cannot be mistaken for a list index.
  The empty key is the empty segment, so ``{"a": {"": 1}}`` flattens to
  ``{"a.": 1}``.
* Leaves are ``None``, ``bool``, ``int``, finite ``float``, ``str`` and the
  empty containers ``{}`` and ``[]`` (which have no paths below them).

Ordering is deterministic: :func:`flatten` emits paths in depth-first
document order, and :func:`unflatten` rebuilds objects in the order their
members first appear and lists in index order.

Invalid input raises :class:`FlattenError`: non-object top-level values,
non-``str`` keys, unsupported or non-finite leaves, cyclic containers,
malformed paths, and flat keys that collide (a path that is both a leaf and a
container, an object member next to a list index, duplicate paths, or list
indices with gaps).

Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Set, Union

SEPARATOR = "."
_ESCAPE = "\\"
_DIGITS = re.compile(r"[0-9]+")

Segment = Union[str, int]


class FlattenError(ValueError):
    """Raised when a document or flat mapping cannot be converted losslessly."""


def flatten(document: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a flat ``dict`` mapping dotted paths to the leaves of ``document``."""
    if not isinstance(document, Mapping):
        raise FlattenError(
            f"top-level value must be a JSON object, got {type(document).__name__}"
        )
    flat: Dict[str, Any] = {}
    _flatten_container(document, [], flat, set())
    return flat


def unflatten(flat: Mapping[str, Any]) -> Dict[str, Any]:
    """Rebuild the nested document encoded by a mapping produced by :func:`flatten`."""
    if not isinstance(flat, Mapping):
        raise FlattenError(f"flat mapping must be a dict, got {type(flat).__name__}")
    root = _Branch(kind="dict", path="")
    for flat_key, value in flat.items():
        if not isinstance(flat_key, str):
            raise FlattenError(
                f"flat keys must be str, got {type(flat_key).__name__}: {flat_key!r}"
            )
        _check_leaf(value, flat_key)
        _insert(root, flat_key, _parse_path(flat_key), value)
    return _build(root)


def escape_key(key: str) -> str:
    """Return the path segment that encodes the object member name ``key``."""
    escaped = key.replace(_ESCAPE, _ESCAPE * 2).replace(SEPARATOR, _ESCAPE + SEPARATOR)
    if _DIGITS.fullmatch(key):
        return _ESCAPE + escaped
    return escaped


def _flatten_container(
    node: Union[Mapping[str, Any], List[Any]],
    prefix: List[str],
    flat: Dict[str, Any],
    active: Set[int],
) -> None:
    if id(node) in active:
        raise FlattenError(f"cyclic container at {_describe(prefix)}")
    active.add(id(node))
    if isinstance(node, Mapping):
        items = []
        for key, value in node.items():
            if not isinstance(key, str):
                raise FlattenError(
                    f"object keys must be str, got {type(key).__name__} {key!r} "
                    f"at {_describe(prefix)}"
                )
            items.append((escape_key(key), value))
    else:
        items = [(str(index), value) for index, value in enumerate(node)]
    for segment, value in items:
        path = prefix + [segment]
        if isinstance(value, (Mapping, list)) and value:
            _flatten_container(value, path, flat, active)
        else:
            flat_key = SEPARATOR.join(path)
            _check_leaf(value, flat_key)
            flat[flat_key] = _copy_leaf(value)
    active.discard(id(node))


def _describe(prefix: List[str]) -> str:
    return f"path {SEPARATOR.join(prefix)!r}" if prefix else "top level"


def _check_leaf(value: Any, flat_key: str) -> None:
    if isinstance(value, (Mapping, list)):
        if value:
            raise FlattenError(
                f"value at {flat_key!r} must be a leaf, got a non-empty "
                f"{type(value).__name__}"
            )
        return
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FlattenError(f"non-finite float {value!r} at {flat_key!r}")
        return
    raise FlattenError(f"unsupported value type {type(value).__name__} at {flat_key!r}")


def _copy_leaf(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {}
    if isinstance(value, list):
        return []
    return value


def _parse_path(flat_key: str) -> List[Segment]:
    segments: List[Segment] = []
    chars: List[str] = []
    digit_key = False
    index = 0
    while index < len(flat_key):
        char = flat_key[index]
        if char == _ESCAPE:
            if index + 1 == len(flat_key):
                raise FlattenError(f"trailing escape character in {flat_key!r}")
            escaped = flat_key[index + 1]
            if escaped in (_ESCAPE, SEPARATOR):
                chars.append(escaped)
            elif escaped in "0123456789" and not chars and not digit_key:
                digit_key = True
                chars.append(escaped)
            else:
                raise FlattenError(
                    f"invalid escape sequence {char + escaped!r} in {flat_key!r}"
                )
            index += 2
            continue
        if char == SEPARATOR:
            segments.append(_make_segment("".join(chars), digit_key, flat_key))
            chars = []
            digit_key = False
        else:
            chars.append(char)
        index += 1
    segments.append(_make_segment("".join(chars), digit_key, flat_key))
    return segments


def _make_segment(text: str, digit_key: bool, flat_key: str) -> Segment:
    if digit_key:
        if not _DIGITS.fullmatch(text):
            raise FlattenError(
                f"digit escape is only valid for all-digit keys, got {text!r} "
                f"in {flat_key!r}"
            )
        return text
    if _DIGITS.fullmatch(text):
        if len(text) > 1 and text.startswith("0"):
            raise FlattenError(f"list index {text!r} has leading zeros in {flat_key!r}")
        return int(text)
    return text


@dataclass
class _Leaf:
    value: Any


@dataclass
class _Branch:
    kind: str
    path: str
    children: Dict[Segment, Union["_Branch", _Leaf]] = field(default_factory=dict)


def _insert(root: _Branch, flat_key: str, segments: List[Segment], value: Any) -> None:
    branch = root
    for depth, segment in enumerate(segments):
        expected = "list" if isinstance(segment, int) else "dict"
        if branch.kind != expected:
            where = repr(branch.path) if branch.path else "top level"
            raise FlattenError(
                f"key collision at {where}: {flat_key!r} uses a {expected} "
                f"segment where a {branch.kind} is expected"
            )
        child = branch.children.get(segment)
        if depth == len(segments) - 1:
            if child is not None:
                raise FlattenError(f"key collision: {flat_key!r} is already defined")
            branch.children[segment] = _Leaf(value)
            return
        if isinstance(child, _Leaf):
            raise FlattenError(
                f"key collision: {flat_key!r} nests below the leaf "
                f"{_join(segments[: depth + 1])!r}"
            )
        if child is None:
            next_kind = "list" if isinstance(segments[depth + 1], int) else "dict"
            child = _Branch(kind=next_kind, path=_join(segments[: depth + 1]))
            branch.children[segment] = child
        branch = child


def _join(segments: List[Segment]) -> str:
    return SEPARATOR.join(
        str(segment) if isinstance(segment, int) else escape_key(segment)
        for segment in segments
    )


def _build(node: Union[_Branch, _Leaf]) -> Any:
    if isinstance(node, _Leaf):
        return _copy_leaf(node.value)
    if node.kind == "dict":
        return {key: _build(child) for key, child in node.children.items()}
    indices = sorted(node.children)
    if indices != list(range(len(indices))):
        missing = next(i for i in range(len(indices) + 1) if i not in node.children)
        raise FlattenError(f"list at {node.path!r} is missing index {missing}")
    return [_build(node.children[index]) for index in indices]
