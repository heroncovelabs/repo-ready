"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

Patches are applied to a deep copy of the input document, so the caller's
object is never mutated. If any operation fails, the working copy is
discarded and a ``JsonPatchError`` is raised: either every operation is
applied or none is (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Mapping, Sequence

__all__ = ["JsonPatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_INVALID_ESCAPE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot be applied."""


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(container)
    if not _ARRAY_INDEX.match(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index out of range: {index}")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"member not found: {token!r}")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: Sequence[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` (the input is not modified)."""
    return _walk(document, parse_pointer(pointer))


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
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    return type(left) is type(right) and left == right


def _add(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: List[str]) -> tuple:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member not found: {key!r}")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _replace(document: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member not found: {key!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, key, allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _require(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("each patch operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        source = parse_pointer(_require(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into one of its descendants")
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        source = parse_pointer(_require(operation, "from"))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    The input document is never mutated. Any failure raises ``JsonPatchError``
    and leaves no partial changes visible to the caller.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
