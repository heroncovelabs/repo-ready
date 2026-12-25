"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` works on a deep copy of the target document, so a patch
is atomic: either every operation succeeds and the patched copy is returned,
or a :class:`JsonPatchError` is raised and the caller's document is left
exactly as it was.  The caller's patch and values are never mutated either.

JSON Pointers
-------------
``""`` addresses the whole document; any other pointer must start with
``/``.  In each reference token ``~1`` decodes to ``/`` and ``~0`` to ``~``
(in that order, so ``~01`` is the literal ``~1``); any other use of ``~`` is
invalid.  Array indices must be ``0`` or a decimal number without leading
zeros.  The ``-`` token (one past the last element) is accepted only as the
final token of an ``add`` or the destination of ``move``/``copy``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow
RFC 6902.  Parents must already exist, removed and replaced locations must
exist, and a location cannot be moved into one of its own descendants.
``test`` compares values with JSON semantics, so ``true`` is not equal to
``1`` while ``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE_RE = re.compile(r"~(?![01])")
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"JSON Pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a patched copy of ``document``; raise on any failure, changing nothing."""
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} requires a {member!r} member")

    path = operation["path"]
    tokens = parse_pointer(path)
    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _get(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    source = operation["from"]
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(_get(document, source_tokens, source))
        return _add(document, tokens, value, path)
    if len(source_tokens) < len(tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if source_tokens == tokens:
        _get(document, source_tokens, source)
        return document
    value = _remove(document, source_tokens, source)
    return _add(document, tokens, value, path)


def _array_index(token: str, length: int, pointer: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(tokens[-1], len(parent), pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    """Remove the value at ``tokens`` in place and return it."""
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} not found in {pointer!r}")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(tokens[-1], len(parent), pointer, allow_end=False))


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"member {tokens[-1]!r} not found in {pointer!r}")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(tokens[-1], len(parent), pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
