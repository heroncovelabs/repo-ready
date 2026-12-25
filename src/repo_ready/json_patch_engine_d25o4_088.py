"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: every operation runs
against a deep copy, so a failure anywhere in the patch leaves the original
untouched (atomic rollback) and raises ``JsonPatchError``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _get_child(target, token, pointer)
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


def _apply_operation(doc: Any, operation: dict[str, Any]) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    path = _require(operation, "path")
    if op == "add":
        return _add(doc, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        _remove(doc, path)
        return doc
    if op == "replace":
        return _replace(doc, path, copy.deepcopy(_require(operation, "value")))
    if op == "move":
        source = _require(operation, "from")
        from_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if from_tokens == path_tokens:
            resolve_pointer(doc, source)
            return doc
        if path_tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(doc, source)
        return _add(doc, path, value)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(doc, _require(operation, "from")))
        return _add(doc, path, value)
    if op == "test":
        expected = _require(operation, "value")
        actual = resolve_pointer(doc, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}: {actual!r} != {expected!r}")
        return doc
    raise JsonPatchError(f"unknown op: {op!r}")


def _require(operation: dict[str, Any], member: str) -> Any:
    value = operation.get(member, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation is missing {member!r}")
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{member!r} must be a string")
    return value


def _split_parent(doc: Any, path: str) -> tuple[Any, str]:
    tokens = parse_pointer(path)
    parent = doc
    for token in tokens[:-1]:
        parent = _get_child(parent, token, path)
    return parent, tokens[-1]


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar for pointer {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _add(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, token = _split_parent(doc, path)
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, path, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _remove(doc: Any, path: str) -> Any:
    if path == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _split_parent(doc, path)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {path!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, path, allow_end=False))
    raise JsonPatchError(f"parent of {path!r} is not a container")


def _replace(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, token = _split_parent(doc, path)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for pointer {path!r}")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, path, allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values with JSON semantics (booleans are not numbers)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right
