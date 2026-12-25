"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` stands for ``/`` and ``~0`` stands for ``~``.  Any other use of ``~``
is rejected.

Array reference tokens must be ``0`` or a decimal number without leading
zeros.  The token ``-`` (one past the last element) is accepted only as the
target of ``add``, where it appends.

:func:`apply_patch` never mutates the caller's document or patch: operations
run against a deep copy, so a failing operation leaves nothing half-applied
and the caller simply keeps the original.  Every failure raises
:class:`JsonPatchError` carrying the index of the offending operation.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation fails."""

    def __init__(self, message: str, op_index: int | None = None) -> None:
        if op_index is not None:
            message = f"operation {op_index}: {message}"
        super().__init__(message)
        self.op_index = op_index


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a new document with every operation in ``patch`` applied.

    The input document is never modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and none of the operations take effect.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            if exc.op_index is not None:
                raise
            raise JsonPatchError(str(exc), index) from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    if not isinstance(operation.get("path"), str):
        raise JsonPatchError(f"{op} requires a string 'path'")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op} requires '{member}'")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        if path:
            _remove(document, path)
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = _get(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    if not isinstance(operation["from"], str):
        raise JsonPatchError(f"{op} requires a string 'from'")
    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_get(document, source)))
    # move
    if source == path:
        _get(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(f"cannot move {operation['from']!r} into its own descendant")
    value = _get(document, source)
    _remove(document, source)
    return _add(document, path, value)


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"key {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _get(document: Any, path: list[str]) -> Any:
    value = document
    for token in path:
        value = _child(value, token, _format(path))
    return value


def _parent(document: Any, path: list[str]) -> Any:
    parent = _get(document, path[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {_format(path)!r} is not a container")
    return parent


def _array_index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _add(document: Any, path: list[str], value: Any) -> Any:
    if not path:
        return value
    parent = _parent(document, path)
    token = path[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, allow_end=True), value)
    return document


def _remove(document: Any, path: list[str]) -> None:
    if not path:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, path)
    token = path[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"key {token!r} not found for {_format(path)!r}")
        del parent[token]
    else:
        del parent[_array_index(parent, token, allow_end=False)]


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _format(path: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in path)
