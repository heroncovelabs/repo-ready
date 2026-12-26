"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

The public entry point is :func:`apply_patch`.  It never mutates the caller's
document or patch: all work happens on a deep copy, and the copy is only
returned when every operation succeeded.  If any operation fails, the copy is
discarded, so the caller always sees either the fully patched document or an
exception with its input untouched (atomic rollback).

Pointers
--------
``parse_pointer`` splits a JSON Pointer into reference tokens, unescaping
``~1`` to ``/`` and ``~0`` to ``~`` (in that order).  Any other ``~`` escape is
rejected.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` is only accepted by ``add`` as "append".

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
defined in RFC 6902.  Moving a location into one of its own descendants is an
error, as is a missing parent, an out-of-range array index, or a failed
``test``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestError",
    "parse_pointer",
    "get_pointer",
    "apply_patch",
]

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(Exception):
    """Base error for an invalid or failed JSON Patch."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation compared unequal values."""


def _unescape_token(token: str) -> str:
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPointerError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    The empty pointer ``""`` addresses the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [_unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _resolve(document: Any, tokens: list[str]) -> Any:
    """Return the value addressed by ``tokens`` (no copying)."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse scalar at {token!r}")
    return current


def get_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _resolve(document, parse_pointer(pointer))


def _container_parent(root: Any, tokens: list[str]) -> tuple[Any, str]:
    parent = _resolve(root, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError("parent of target is not a container")
    return parent, tokens[-1]


def _add(root: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _container_parent(root, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    elif last == "-":
        parent.append(value)
    else:
        parent.insert(_array_index(last, len(parent), allow_end=True), value)
    return root


def _remove(root: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent, last = _container_parent(root, tokens)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"member {last!r} not found")
        del parent[last]
    else:
        del parent[_array_index(last, len(parent), allow_end=False)]
    return root


def _replace(root: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    _resolve(root, tokens)  # the target must already exist
    parent, last = _container_parent(root, tokens)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_array_index(last, len(parent), allow_end=False)] = value
    return root


def _json_equal(left: Any, right: Any) -> bool:
    # Python treats True == 1; JSON does not.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(_json_equal(a, b) for a, b in zip(left, right))
        )
    return left == right


def _apply_op(root: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("each patch operation must be an object")
    kind = op.get("op")
    if kind not in _OPS:
        raise JsonPatchError(f"unsupported operation {kind!r}")
    if "path" not in op:
        raise JsonPatchError(f"operation {kind!r} requires 'path'")
    tokens = parse_pointer(op["path"])

    if kind in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"operation {kind!r} requires 'value'")
        value = copy.deepcopy(op["value"])
        if kind == "add":
            return _add(root, tokens, value)
        if kind == "replace":
            return _replace(root, tokens, value)
        if not _json_equal(_resolve(root, tokens), value):
            raise JsonPatchTestError(f"test failed at {op['path']!r}")
        return root

    if kind == "remove":
        return _remove(root, tokens)

    if "from" not in op:
        raise JsonPatchError(f"operation {kind!r} requires 'from'")
    source = parse_pointer(op["from"])
    if kind == "copy":
        return _add(root, tokens, copy.deepcopy(_resolve(root, source)))

    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a location into one of its own descendants")
    if tokens == source:
        _resolve(root, source)  # the location must exist
        return root
    value = _resolve(root, source)
    root = _remove(root, source)
    return _add(root, tokens, value)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the new document.

    Neither argument is modified.  If any operation fails, a
    :class:`JsonPatchError` (or subclass) is raised and no partial result is
    returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    root = copy.deepcopy(document)
    for op in patch:
        root = _apply_op(root, op)
    return root
