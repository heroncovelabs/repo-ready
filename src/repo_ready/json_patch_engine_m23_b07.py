"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` never mutates the caller's document.  The patch runs
against a deep copy, so a failing operation discards every earlier change
and the caller only ever sees the fully patched result or a
:class:`JsonPatchError`.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer starts with ``/`` and its reference tokens
are unescaped ``~1`` -> ``/`` then ``~0`` -> ``~``.  Any other ``~``
sequence is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.
``-`` (the element after the last) is only accepted as an ``add`` target.
An ``add`` may insert at ``len(array)``; every other access must hit an
existing element.  Parents must already exist, and ``move`` refuses to
relocate a value into one of its own descendants.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_VALUE_OPS = ("add", "replace", "test")
_FROM_OPS = ("move", "copy")


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        rest = raw.replace("~0", "").replace("~1", "")
        if "~" in rest:
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, *, allow_end: bool, pointer: str) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r}: '-' is only valid as an add target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False, pointer=pointer)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer), pointer)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, allow_end=True, pointer=pointer), value)
    else:
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(token, parent, allow_end=False, pointer=pointer))
    raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")


def _member(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {index}: missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index}: must be an object")
    op = _member(operation, "op", index)
    if op not in _OPERATIONS:
        raise JsonPatchError(f"operation {index}: unknown op {op!r}")
    path = _member(operation, "path", index)
    tokens = parse_pointer(path)

    if op in _VALUE_OPS:
        value = copy.deepcopy(_member(operation, "value", index))
    if op in _FROM_OPS:
        source = _member(operation, "from", index)
        source_tokens = parse_pointer(source)

    if op == "add":
        return _add(document, tokens, value, path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _walk(document, tokens, path)
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        if not _json_equal(_walk(document, tokens, path), value):
            raise JsonPatchError(f"operation {index}: test failed at {path!r}")
        return document
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(_walk(document, source_tokens, source)), path)
    # move
    if source_tokens == tokens:
        _walk(document, tokens, path)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"operation {index}: cannot move {source!r} into its own descendant {path!r}")
    moved = _remove(document, source_tokens, source)
    return _add(document, tokens, moved, path)


def apply_patch(document: Any, patch: list) -> Any:
    """Return ``document`` with ``patch`` applied atomically.

    The input is deep-copied first; if any operation fails, the partially
    patched copy is discarded and :class:`JsonPatchError` is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        working = _apply_operation(working, operation, index)
    return working
