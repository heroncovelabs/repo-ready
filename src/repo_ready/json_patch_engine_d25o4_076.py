"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Operations run against a deep copy of the input, so the
caller's document is never mutated and a failing operation rolls the whole
patch back atomically: either every operation succeeds or
:class:`JsonPatchError` is raised and nothing changes.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and rejects malformed
pointers such as a missing leading ``/`` or an invalid ``~`` escape.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INVALID_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_END_OF_ARRAY = "-"
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for malformed pointers, malformed patches or failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON Pointer."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without mutating it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises :class:`JsonPatchError` if any operation fails; the caller's
    document is left untouched in every case.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = _member(operation, "op")
    path = _member(operation, "path")
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "move":
        source = _member(operation, "from")
        source_tokens = parse_pointer(source)
        if source_tokens == tokens:
            resolve_pointer(document, source)
            return document
        if tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, source_tokens, source)
        return _add(document, tokens, value, path)
    if op == "copy":
        source = _member(operation, "from")
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    raise JsonPatchError(f"unknown operation {op!r}")


def _member(operation: Mapping[str, Any], name: str) -> Any:
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation is missing {name!r}")
    if name in ("op", "path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"operation member {name!r} must be a string")
    return value


def _add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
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
            parent.insert(_array_index(parent, token, path, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {path!r} does not exist")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, path, allow_end=False))
    raise JsonPatchError(f"parent of {path!r} is not a container")


def _replace(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    _remove(document, tokens, path)
    return _add(document, tokens, value, path)


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
