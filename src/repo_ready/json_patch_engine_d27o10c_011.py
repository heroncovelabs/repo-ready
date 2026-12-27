"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: operations run against a
deep copy, and if any operation fails the copy is discarded and the error is
raised, so a patch either applies completely or not at all.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Mapping, Sequence

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or fails."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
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
    if token == "-":
        if allow_end:
            return len(container)
        raise JsonPatchError("'-' refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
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
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _walk(document: Any, tokens: Sequence[str]) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token)
    return target


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` (not copied)."""
    return _walk(document, parse_pointer(pointer))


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


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 section 4.6; booleans never equal numbers."""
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
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _require(operation: Mapping[str, Any], member: str) -> Any:
    value = operation.get(member, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {member!r}")
    return value


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("each patch operation must be an object")
    op = _require(operation, "op")
    path = parse_pointer(_require(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(_walk(document, path), expected):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document
    if op in ("move", "copy"):
        source = parse_pointer(_require(operation, "from"))
        if op == "copy":
            return _add(document, path, copy.deepcopy(_walk(document, source)))
        if source == path:
            _walk(document, source)
            return document
        if path[: len(source)] == source:
            raise JsonPatchError(
                f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
            )
        return _add(document, path, _remove(document, source))
    raise JsonPatchError(f"unknown operation: {op!r}")


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``.

    The input document is never mutated. If any operation fails, the partially
    patched working copy is discarded and ``JsonPatchError`` is raised.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for operation in patch:
        working = _apply_operation(working, operation)
    return working
