"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` works on a deep copy of the input document, so the caller's
object is never mutated. Every operation is applied to that working copy in
order; if any operation fails, the working copy is discarded and a
``JsonPatchError`` is raised, giving all-or-nothing (atomic) semantics.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is syntactically invalid or cannot be resolved."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
        # Order matters: "~01" must decode to "~1", not "/".
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without modifying ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` is left untouched; on failure no partial result
    escapes and ``JsonPatchError`` is raised.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _resolve_tokens(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = operation["from"]
    from_tokens = parse_pointer(from_path)
    value = _resolve_tokens(document, from_tokens, from_path)
    if op == "copy":
        return _add(document, tokens, copy.deepcopy(value), path)
    # move
    if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    if tokens == from_tokens:
        return document
    _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        index = len(parent) if key == "-" else _array_index(key, path)
        if index > len(parent):
            raise JsonPointerError(f"array index out of range: {path!r}")
        parent.insert(index, value)
    else:
        raise JsonPointerError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], path: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(document, tokens[:-1], path)
    key = tokens[-1]
    _child(parent, key, path)  # validates that the target exists
    if isinstance(parent, dict):
        del parent[key]
    else:
        del parent[_array_index(key, path)]


def _replace(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1], path)
    key = tokens[-1]
    _child(parent, key, path)  # validates that the target exists
    if isinstance(parent, dict):
        parent[key] = value
    else:
        parent[_array_index(key, path)] = value
    return document


def _resolve_tokens(document: Any, tokens: list[str], path: str) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token, path)
    return target


def _child(container: Any, token: str, path: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found: {path!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, path)
        if index >= len(container):
            raise JsonPointerError(f"array index out of range: {path!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into a scalar value: {path!r}")


def _array_index(token: str, path: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}: {path!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
