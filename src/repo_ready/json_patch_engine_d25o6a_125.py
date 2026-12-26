"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a deep copy
of the document, so if any operation fails a :class:`JsonPatchError` is raised
and neither the caller's document nor any partially patched state escapes.

Pointers are parsed by :func:`parse_pointer`, which rejects pointers that do
not start with ``/`` and invalid ``~`` escapes, and unescapes ``~1`` to ``/``
and ``~0`` to ``~`` (in that order, as RFC 6901 requires).  Array indices must
be ``0`` or a decimal number without leading zeros; ``-`` (one past the last
element) is accepted only as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"


class JsonPatchError(ValueError):
    """Raised for malformed pointers or patches and for failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the stored object itself; callers that intend to
    mutate it should copy it first.
    """
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails; in that case no changes are visible to the caller.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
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
    op = _member(operation, "op")
    path = _member(operation, "path")
    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not parse_pointer(path):
            return value
        _remove(document, path)
        return _add(document, path, value)
    if op == "move":
        source = _member(operation, "from")
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if source_tokens == path_tokens:
            resolve_pointer(document, source)
            return document
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        return _add(document, path, _remove(document, source))
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, _member(operation, "from")))
        return _add(document, path, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    value = operation[name]
    if name != "value" and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _add(document: Any, path: str, value: Any) -> Any:
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        if token == _END_OF_ARRAY:
            parent.append(value)
        else:
            index = _array_index(token, path)
            if index > len(parent):
                raise JsonPatchError(f"array index out of range: {path!r}")
            parent.insert(index, value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, path: str) -> Any:
    """Remove and return the value at ``path``, which must not be the root."""
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path does not exist: {path!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_existing_index(parent, token, path))
    raise JsonPatchError(f"parent of {path!r} is not a container")


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    target = document
    for token in tokens[:-1]:
        target = _child(target, token, path)
    return target


def _child(target: Any, token: str, pointer: str) -> Any:
    if isinstance(target, dict):
        if token not in target:
            raise JsonPatchError(f"path does not exist: {pointer!r}")
        return target[token]
    if isinstance(target, list):
        return target[_existing_index(target, token, pointer)]
    raise JsonPatchError(f"cannot traverse into a scalar: {pointer!r}")


def _existing_index(array: list[Any], token: str, pointer: str) -> int:
    index = _array_index(token, pointer)
    if index >= len(array):
        raise JsonPatchError(f"array index out of range: {pointer!r}")
    return index


def _array_index(token: str, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
