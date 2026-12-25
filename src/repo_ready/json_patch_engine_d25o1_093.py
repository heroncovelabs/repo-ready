"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation (``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test``) against a deep copy of the document.  The
patch is atomic: if any operation fails, a :class:`JsonPatchError` is raised
and the partially patched copy is discarded, so the caller's document and
patch are never mutated and no partial result escapes.

Pointers are parsed by :func:`parse_pointer`.  ``""`` is the whole document;
any other pointer must start with ``/``.  In each reference token ``~1``
decodes to ``/`` and ``~0`` to ``~``; any other ``~`` sequence is rejected.

Array indices must be ``0`` or a decimal number without leading zeros that
lies within the array.  ``add`` may also use the array length or ``-`` to
append.  Every operation needs its target's parent to exist, and ``move``
refuses to move a location into one of its own descendants.

The ``test`` operation compares values with JSON semantics: ``true`` is not
equal to ``1`` and ``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape(raw, pointer) for raw in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document`` without changing it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; raise :class:`JsonPatchError` on failure."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _unescape(token: str, pointer: str) -> str:
    position = token.find("~")
    while position != -1:
        if token[position + 1 : position + 2] not in ("0", "1"):
            raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
        position = token.find("~", position + 2)
    return token.replace("~1", "/").replace("~0", "~")


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _get(document, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(document, tokens, path)
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        if not _json_equal(_get(document, tokens, path), operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    value = _get(document, source_tokens, source)
    if op == "copy":
        return _add(document, tokens, path, copy.deepcopy(value))
    if source_tokens == tokens:
        return document
    if tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    _remove(document, source_tokens, source)
    return _add(document, tokens, path, value)


def _add(document: Any, tokens: list[str], pointer: str, value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), pointer, allow_end=True), value)
    elif isinstance(parent, dict):
        parent[key] = value
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _get(document, tokens[:-1], pointer)
    key = tokens[-1]
    if isinstance(parent, list):
        del parent[_array_index(key, len(parent), pointer, allow_end=False)]
    elif isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"pointer {pointer!r} references a missing member {key!r}")
        del parent[key]
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for key in tokens:
        if isinstance(current, list):
            current = current[_array_index(key, len(current), pointer, allow_end=False)]
        elif isinstance(current, dict):
            if key not in current:
                raise JsonPointerError(f"pointer {pointer!r} references a missing member {key!r}")
            current = current[key]
        else:
            raise JsonPointerError(f"pointer {pointer!r} traverses a non-container value")
    return current


def _array_index(token: str, length: int, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPointerError(f"pointer {pointer!r} uses '-' where an element must exist")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"pointer {pointer!r} array index {index} is out of range")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right
