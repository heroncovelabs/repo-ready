"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: every operation runs
against a deep copy, so a failure part-way through a patch discards all
earlier operations (atomic rollback) and leaves the input untouched.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "JsonPointerError", "parse_pointer", "resolve_pointer", "apply_patch"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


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
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # Order matters: '~1' must be decoded before '~0' so '~01' yields '~1'.
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with token {token!r}")


def _walk(document: Any, tokens: list[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` without modifying it."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """JSON value equality: unlike Python, ``true`` never equals ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, len(parent), allow_end=False))
    raise JsonPointerError(f"parent of {key!r} is not a container")


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError(f"parent of {key!r} is not a container")
    return document


def _require(operation: dict, field: str) -> Any:
    value = operation.get(field, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {field!r}")
    return value


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _require(operation, "op")
    tokens = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        from_tokens = parse_pointer(_require(operation, "from"))
        if from_tokens == tokens:
            _walk(document, from_tokens)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError("cannot move a location into one of its own descendants")
        document, value = _remove(document, from_tokens)
        return _add(document, tokens, value)
    if op == "copy":
        from_tokens = parse_pointer(_require(operation, "from"))
        return _add(document, tokens, copy.deepcopy(_walk(document, from_tokens)))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply ``patch`` atomically and return the patched document.

    The input document is never mutated. If any operation fails, a
    ``JsonPatchError`` is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
