"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of patch operations (``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``) to a JSON document
and returns the patched result.  Operations are applied to a deep copy of the
input, so the caller's document is never mutated and a failure in any
operation rolls the whole patch back: either every operation succeeds or
:class:`JsonPatchError` is raised and nothing has changed.

JSON Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to
``/`` and ``~0`` to ``~`` and rejects any other use of ``~``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_APPEND = "-"
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers or failed operations."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed or unresolvable JSON Pointers."""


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
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` atomically and return the patched copy of ``document``."""
    if isinstance(patch, (str, bytes, Mapping)):
        raise JsonPatchError("patch must be a sequence of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as error:
            raise type(error)(f"operation {index}: {error}") from error
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        if tokens:
            _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value, path)
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, list):
        if token == _APPEND:
            parent.append(value)
        else:
            parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, pointer))
    if token not in parent:
        raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
    return parent.pop(token)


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
            raise JsonPointerError(f"member {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer)]
    raise JsonPointerError(f"cannot traverse into a scalar for pointer {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, allow_end: bool = False) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right
