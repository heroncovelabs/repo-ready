"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: operations run
against a private deep copy, so if any operation fails a
:class:`JsonPatchError` is raised and no partial changes are visible
(atomic rollback).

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


class JsonPatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {pointer!r}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPointerError(f"invalid escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _get_child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    ``document`` is left exactly as it was.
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
        raise JsonPatchError(f"operation must be an object, got {operation!r}")
    op = operation.get("op")
    path = _require(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_require(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_require(operation, "value"))
        if path == "":
            return value
        return _add(_remove(document, path)[0], path, value)
    if op == "move":
        source = _require(operation, "from")
        if source == path:
            resolve_pointer(document, source)
            return document
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"cannot move {source!r} into its own descendant {path!r}"
            )
        document, value = _remove(document, source)
        return _add(document, path, value)
    if op == "copy":
        value = resolve_pointer(document, _require(operation, "from"))
        return _add(document, path, copy.deepcopy(value))
    if op == "test":
        expected = _require(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown op {op!r}")


def _require(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation is missing {member!r}")
    return operation[member]


def _split_parent(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _get_child(parent, token, pointer)
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        if token == _END_OF_ARRAY:
            parent.append(value)
        else:
            parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the value at ``pointer``; return the new document and the value."""
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent, token = _split_parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return document, parent.pop(token)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(parent, token, pointer))
    raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _get_child(value: Any, token: str, pointer: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return value[token]
    if isinstance(value, list):
        return value[_array_index(value, token, pointer)]
    raise JsonPointerError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(
    array: list[Any], token: str, pointer: str, *, allow_end: bool = False
) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` conflation."""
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
