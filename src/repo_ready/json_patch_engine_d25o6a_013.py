"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-compatible document
built from dicts, lists and scalars.  The patch is atomic: operations run
against a private deep copy, and if any operation fails a
:class:`JsonPatchError` is raised and the working copy is discarded, so the
result is all-or-nothing.  The caller's document is never mutated.

JSON Pointers are parsed by :func:`parse_pointer`, which rejects pointers
that do not start with ``/`` and ``~`` escapes other than ``~0`` and ``~1``.
Array indices must be ``0`` or a decimal without leading zeros; ``-`` (the
position after the last element) is accepted only as an ``add`` target.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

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
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [raw.replace("~1", "/").replace("~0", "~") for raw in pointer[1:].split("/")]


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Convert ``token`` to an index into ``array``, validating its range."""
    size = len(array)
    if token == "-":
        if allow_end:
            return size
        raise JsonPatchError("'-' refers to a nonexistent array element")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {size}")
    return index


def _child(container: Any, token: str) -> Any:
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to in ``document`` without mutating it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 ``test``: booleans differ from numbers, order matters in arrays."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {token!r} is not an object or array")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(token, parent, allow_end=False))
    raise JsonPatchError(f"parent of {token!r} is not an object or array")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(token, parent, allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {token!r} is not an object or array")
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_walk(document, path), operation["value"]):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if path[: len(source)] == source and len(path) > len(source):
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    if path == source:
        _walk(document, source)
        return document
    return _add(document, path, _remove(document, source))


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    Raises :class:`JsonPatchError` naming the failing operation index; in that
    case no partial result escapes and ``document`` is left untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return working
