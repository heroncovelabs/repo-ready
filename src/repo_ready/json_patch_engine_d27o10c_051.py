"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the input
document and returns the patched copy.  The caller's document is never
mutated.  Application is atomic: if any operation fails, a
:class:`JsonPatchError` is raised and none of the earlier operations are
visible, because the partially patched working copy is discarded.

Pointers are parsed by :func:`parse_pointer`: ``""`` addresses the whole
document, every other pointer must start with ``/``, and each reference token
is unescaped by turning ``~1`` into ``/`` and then ``~0`` into ``~``.  A ``~``
followed by anything else is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
``-`` token (past the last element) is accepted only as the target of an
``add``, which appends.  ``add`` may insert at index ``len(array)``; every
other access must name an existing element.  All parents of a target must
exist, and ``move`` refuses to move a location into one of its own children.

The ``test`` operation compares values by JSON semantics: ``1`` equals
``1.0`` but booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} contains an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` addresses in ``document`` without copying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; raise on the first failure."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    value = resolve_pointer(document, source)
    if op == "move":
        if source_tokens == tokens:
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own child {path!r}")
        _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    return _add(document, tokens, copy.deepcopy(value), path)


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            parent.insert(_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        del parent[token]
    elif isinstance(parent, list):
        del parent[_index(parent, token, pointer)]
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens[:-1]:
        value = _child(value, token, pointer)
    return value


def _child(value: Any, token: str, pointer: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return value[token]
    if isinstance(value, list):
        return value[_index(value, token, pointer)]
    raise JsonPatchError(f"path {pointer!r} traverses a non-container value")


def _index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
