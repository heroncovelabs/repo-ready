"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` works on a deep copy of the input document, so the caller's
data is never mutated and a failing operation leaves nothing half-applied:
either every operation succeeds and the patched copy is returned, or a
``JsonPatchError`` is raised and the original document is untouched.
"""

from __future__ import annotations

import copy
import re
from typing import Any

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE_RE.search(token):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
    # Order matters: "~01" must decode to "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def escape_token(token: str) -> str:
    """Escape a single reference token for inclusion in a JSON Pointer."""
    return token.replace("~", "~0").replace("/", "~1")


def _array_index(container: list, token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPointerError(f"array index out of range: {index}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar with token {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token)
    return value


def _parent(document: Any, tokens: list[str]) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError("parent of target is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(document, tokens)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member not found: {token!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, allow_end=False))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member not found: {token!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, allow_end=False)] = value
    return document


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _require(operation: dict, member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {member!r}")
    return operation[member]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each operation must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "test":
        expected = _require(operation, "value")
        actual = resolve_pointer(document, operation["path"])
        if not json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_require(operation, "from"))
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, operation["from"]))
        return _add(document, path, value)
    # move
    if source == path:
        resolve_pointer(document, operation["from"])
        return document
    if path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into one of its own children")
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` atomically and return the patched document.

    The input ``document`` is never mutated. If any operation fails, a
    ``JsonPatchError`` is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
