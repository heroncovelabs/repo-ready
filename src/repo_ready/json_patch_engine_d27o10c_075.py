"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

Patches are applied to a deep copy of the input document, so a failing
operation leaves the caller's document untouched (atomic rollback).
"""

import copy
import re
from typing import Any, Dict, List, Sequence

_ARRAY_INDEX = re.compile(r"^(0|[1-9][0-9]*)$")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid."""


def parse_pointer(pointer: str) -> List[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string: {pointer!r}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(container: list, token: str, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.match(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index out of range: {index}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member not found: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _walk(document: Any, tokens: Sequence[str]) -> Any:
    for token in tokens:
        document = _child(document, token)
    return document


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` without mutating ``document``."""
    return _walk(document, parse_pointer(pointer))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values with JSON semantics (booleans are not numbers)."""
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


def _remove(document: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member not found: {key!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _member(operation: Dict[str, Any], name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation is missing {name!r}: {operation!r}")
    return value


def _apply_operation(document: Any, operation: Dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object: {operation!r}")
    op = _member(operation, "op")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not path:
            return value
        _walk(document, path)
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = parse_pointer(_member(operation, "from"))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError("cannot move a location into its own descendant")
        return _add(document, path, _remove(document, source))
    if op == "copy":
        source = parse_pointer(_member(operation, "from"))
        return _add(document, path, copy.deepcopy(_walk(document, source)))
    if op == "test":
        if not _json_equal(_walk(document, path), _member(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: Sequence[Dict[str, Any]]) -> Any:
    """Apply ``patch`` and return the patched document.

    The input document is never mutated; if any operation fails a
    ``JsonPatchError`` is raised and no partial result is exposed.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_operation(result, operation)
    return result
