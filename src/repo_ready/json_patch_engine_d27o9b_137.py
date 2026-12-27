"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

``apply_patch`` never mutates the caller's document: operations run against a
deep copy, and if any operation fails the copy is discarded and a
``JsonPatchError`` is raised, so a patch is applied atomically or not at all.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
        # Order matters: "~01" must decode to "~1", not "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _member(operation, "path")
    if op == "add":
        return _add(document, parse_pointer(path), copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, parse_pointer(path), path)
        return document
    if op == "replace":
        return _replace(document, parse_pointer(path), copy.deepcopy(_member(operation, "value")), path)
    if op == "move":
        return _move(document, _member(operation, "from"), path)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, _member(operation, "from")))
        return _add(document, parse_pointer(path), value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op: {op!r}")


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    return operation[name]


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        index = len(parent) if token == "-" else _array_index(token, pointer)
        if index > len(parent):
            raise JsonPatchError(f"array index out of range: {pointer!r}")
        parent.insert(index, value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return parent.pop(token)
    index = _array_index(token, pointer)
    if index >= len(parent):
        raise JsonPatchError(f"array index out of range: {pointer!r}")
    return parent.pop(index)


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    _remove(document, tokens, pointer)
    return _add(document, tokens, value, pointer)


def _move(document: Any, from_pointer: str, path: str) -> Any:
    from_tokens = parse_pointer(from_pointer)
    to_tokens = parse_pointer(path)
    if from_tokens == to_tokens:
        resolve_pointer(document, from_pointer)
        return document
    if to_tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_pointer!r} into its own descendant {path!r}")
    value = _remove(document, from_tokens, from_pointer)
    return _add(document, to_tokens, value, path)


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        value = container.get(token, _MISSING)
        if value is _MISSING:
            raise JsonPatchError(f"path not found: {pointer!r}")
        return value
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPatchError(f"array index out of range: {pointer!r}")
        return container[index]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values structurally, never treating booleans as numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
