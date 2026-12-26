"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a JSON document and returns the
patched result.  The caller's document is never mutated: every operation runs
against a private deep copy, so a failure at any step discards all earlier
steps and the patch is applied atomically or not at all.

:func:`parse_pointer` splits a pointer into reference tokens, unescaping
``~1`` to ``/`` and ``~0`` to ``~``; :func:`resolve_pointer` reads the value a
pointer refers to.  Array tokens must be ``0`` or a decimal number without
leading zeros, and ``-`` (past the last element) is accepted only as the
target of ``add``.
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
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of ``pointer``."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    change from the patch is visible because ``document`` is never modified.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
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
    op = _member(operation, "op")
    path = _member(operation, "path")
    if not isinstance(op, str) or not isinstance(path, str):
        raise JsonPatchError("'op' and 'path' must be strings")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchTestFailed(f"value at {path!r} does not equal {expected!r}")
        return document
    if op in ("move", "copy"):
        source = _member(operation, "from")
        if not isinstance(source, str):
            raise JsonPatchError("'from' must be a string")
        source_tokens = parse_pointer(source)
        value = resolve_pointer(document, source)
        if op == "copy":
            return _add(document, tokens, copy.deepcopy(value), path)
        if source_tokens == tokens:
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    raise JsonPatchError(f"unknown operation {op!r}")


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing {name!r}")
    return operation[name]


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, list):
        index = len(parent) if key == _END_OF_ARRAY else _array_index(key, pointer)
        if index > len(parent):
            raise JsonPointerError(f"array index {key} out of range in {pointer!r}")
        parent.insert(index, value)
    else:
        parent[key] = value
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    _child(parent, tokens[-1], pointer)
    if isinstance(parent, list):
        del parent[int(tokens[-1])]
    else:
        del parent[tokens[-1]]


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    _child(parent, tokens[-1], pointer)
    if isinstance(parent, list):
        parent[int(tokens[-1])] = value
    else:
        parent[tokens[-1]] = value
    return document


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPointerError(f"array index {token} out of range in {pointer!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into a scalar at {token!r} in {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 ``test`` semantics, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
