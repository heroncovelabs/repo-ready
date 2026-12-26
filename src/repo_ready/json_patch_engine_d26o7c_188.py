"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: operations run against a
deep copy, and the copy is discarded if any operation fails, so a patch is
applied atomically or not at all.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
    # ~1 must be decoded before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    """Convert ``token`` to a list index; ``allow_end`` permits index == len."""
    limit = len(container) if allow_end else len(container) - 1
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPointerError("'-' refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 ``test`` semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, allow_end=True), value)
    else:
        raise JsonPointerError("parent of target location is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, allow_end=False))
    raise JsonPointerError("parent of target location is not a container")


def _require(operation: dict, member: str) -> Any:
    value = operation.get(member, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {member!r}")
    return value


def _apply_operation(document: Any, operation: dict) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        if not path:
            return value
        parent = _walk(document, path[:-1])
        token = path[-1]
        if isinstance(parent, list):
            parent[_array_index(parent, token, allow_end=False)] = value
        else:
            _child(parent, token)  # target must exist
            parent[token] = value
        return document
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


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` atomically and return the patched document.

    The input document is never mutated. If any operation fails, the working
    copy is discarded and a :class:`JsonPatchError` is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except (JsonPointerError, JsonPatchError) as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working
