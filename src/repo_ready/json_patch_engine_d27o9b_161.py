"""Apply RFC 6902 JSON Patch documents with atomic rollback.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON-like document built
from dicts, lists and scalars.  Operations run against a deep copy of the
input, so the caller's document is never mutated; if any operation fails the
working copy is discarded and :class:`JsonPatchError` is raised, leaving no
partial result behind.

Paths are RFC 6901 JSON Pointers: ``""`` is the whole document, otherwise
each ``/``-separated token is unescaped (``~1`` -> ``/``, ``~0`` -> ``~``).
Array tokens must be canonical non-negative integers within bounds; ``-``
(one past the end) is accepted only as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _BAD_ESCAPE_RE.search(token):
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: Sequence[dict[str, Any]]) -> Any:
    """Return a new document with every operation of ``patch`` applied.

    The input document is left untouched.  Either all operations succeed or
    :class:`JsonPatchError` is raised and no modified document is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op} operation is missing {member!r}")
    path = parse_pointer(operation["path"])

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_get(document, path), operation["value"]):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_get(document, source)))
    if source == path:
        _get(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def _parse_index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == _END_OF_ARRAY:
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _get(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPointerError(f"member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_parse_index(token, len(current), allow_end=False)]
        else:
            raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")
    return current


def _container(document: Any, tokens: tuple[str, ...]) -> dict[str, Any] | list[Any]:
    parent = _get(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {tokens[-1]!r} is not a container")
    return parent


def _add(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_parse_index(tokens[-1], len(parent), allow_end=True), value)
    return document


def _remove(document: Any, tokens: tuple[str, ...]) -> Any:
    """Remove the value at ``tokens`` and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"member {tokens[-1]!r} not found")
        return parent.pop(tokens[-1])
    return parent.pop(_parse_index(tokens[-1], len(parent), allow_end=False))


def _replace(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _container(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPointerError(f"member {tokens[-1]!r} not found")
        parent[tokens[-1]] = value
    else:
        parent[_parse_index(tokens[-1], len(parent), allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` coercion."""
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
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right
