"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` never mutates the caller's document: every operation runs
against a private deep copy, so a failing operation leaves the input untouched
and no partially applied result escapes (atomic rollback).
"""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping, Sequence

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` and return the patched copy; ``document`` is never mutated.

    If any operation fails, a ``JsonPatchError`` is raised and none of the
    preceding operations take effect.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _member(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        document, _ = _remove(document, path)
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "test":
        expected = _member(operation, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}: {actual!r} != {expected!r}")
        return document
    source = _member(operation, "from")
    if op == "move":
        source_tokens, path_tokens = parse_pointer(source), parse_pointer(path)
        if source_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        document, value = _remove(document, source)
        return _add(document, path, value)
    value = copy.deepcopy(resolve_pointer(document, source))
    return _add(document, path, value)


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return operation[name]


def _split_parent(document: Any, pointer: str) -> tuple[Any, str | None]:
    """Return ``(parent, last_token)``; ``last_token`` is None for the root."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return None, None
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container) - 1, pointer)]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(token: str, max_index: int, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index > max_index:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _add(document: Any, path: str, value: Any) -> Any:
    parent, token = _split_parent(document, path)
    if token is None:
        return value
    if isinstance(parent, dict):
        parent[token] = value
    elif token == "-":
        parent.append(value)
    else:
        parent.insert(_array_index(token, len(parent), path), value)
    return document


def _remove(document: Any, path: str) -> tuple[Any, Any]:
    """Remove the value at ``path``; return ``(document, removed_value)``."""
    parent, token = _split_parent(document, path)
    if token is None:
        return None, document
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found for {path!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(token, len(parent) - 1, path))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values: booleans never equal numbers, order matters in arrays."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
