"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` takes a JSON document (built from dicts, lists, strings,
numbers, booleans and ``None``) and a list of patch operations, and returns a
new, patched document.  The caller's document is never mutated: operations run
against a deep copy, so if any operation fails the whole patch is abandoned and
:class:`JsonPatchError` is raised with the original document untouched.

All six operations are supported: ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test``.

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of ``/``-prefixed
reference tokens.  Within a token ``~1`` decodes to ``/`` and ``~0`` decodes to
``~``; any other use of ``~`` is an error.  Array tokens must be ``0`` or a
decimal integer without leading zeros.  The token ``-`` (one past the last
element) is only accepted as the target of ``add``, where it appends.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "JsonPatchTestError",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens."""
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
    return _resolve_tokens(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with every operation in ``patch`` applied.

    The patch is atomic: the input document is never modified, and if any
    operation fails :class:`JsonPatchError` is raised and no partial result
    is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires member {member!r}")
    path = operation["path"]
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(operation["value"])
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, path, value)
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, path, value)
    # move
    if source_tokens == tokens:
        resolve_pointer(document, source)
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def _add(document: Any, tokens: list[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, key, path, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {path!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found at {path!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, path, allow_end=False))
    raise JsonPointerError(f"parent of {path!r} is not a container")


def _resolve_tokens(document: Any, tokens: list[str], path: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, path)
    return value


def _child(value: Any, token: str, path: str) -> Any:
    if isinstance(value, dict):
        if token not in value:
            raise JsonPointerError(f"member {token!r} not found at {path!r}")
        return value[token]
    if isinstance(value, list):
        return value[_array_index(value, token, path, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at {path!r}")


def _array_index(array: list[Any], token: str, path: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} at {path!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range at {path!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return left == right
