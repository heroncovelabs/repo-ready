"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a deep copy, so a failing operation discards every earlier change
and the patch is applied atomically or not at all.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other ``~`` sequence.  Array indices must
be ``0`` or a decimal without leading zeros; ``-`` (one past the end) is only
accepted as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_OPS_WITH_FROM = frozenset({"move", "copy"})
_ALL_OPS = _OPS_WITH_VALUE | _OPS_WITH_FROM | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _get_child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or one of its subclasses) if any
    operation fails; ``document`` is left unchanged in every case.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _ALL_OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _require(operation, "path")
    if op in _OPS_WITH_VALUE:
        value = _require(operation, "value")
    if op in _OPS_WITH_FROM:
        source = _require(operation, "from")

    if op == "add":
        return _add(document, path, copy.deepcopy(value))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        if path == "":
            return copy.deepcopy(value)
        _remove(document, path)
        return _add(document, path, copy.deepcopy(value))
    if op == "test":
        if not _json_equal(resolve_pointer(document, path), value):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    # move
    source_tokens = parse_pointer(source)
    path_tokens = parse_pointer(path)
    if source_tokens == path_tokens:
        resolve_pointer(document, source)
        return document
    if path_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    document, moved = _remove(document, source)
    return _add(document, path, moved)


def _require(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"{operation.get('op')!r} operation requires {member!r}")
    value = operation[member]
    if member in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{member!r} must be a string")
    return value


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _resolve_parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == _END_OF_ARRAY:
            parent.append(value)
        else:
            parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the target of ``pointer`` and return ``(document, removed)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found for {pointer!r}")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, key, pointer))
    raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _resolve_parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _get_child(parent, token, pointer)
    return parent


def _get_child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPointerError(f"cannot traverse into scalar at {token!r} for {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` coercion."""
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
