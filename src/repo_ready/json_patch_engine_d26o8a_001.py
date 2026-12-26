"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a deep copy of the document and
returns the result.  The caller's document is never mutated, so a patch is
atomic: if any operation fails, :class:`JsonPatchError` is raised and the
original document is left exactly as it was.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (one past the end) is
accepted only as the target of ``add``, ``move`` or ``copy``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_ALL_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or an operation fails."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or cannot be resolved."""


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
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` without modifying ``document``."""
    return _get(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    ``document`` is unchanged.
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


def _apply_operation(doc: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _ALL_OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _required(operation, "path")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS:
        value = _required(operation, "value")
    if op in _FROM_OPS:
        from_tokens = parse_pointer(_required(operation, "from"))

    if op == "add":
        return _add(doc, tokens, copy.deepcopy(value), path)
    if op == "remove":
        _remove(doc, tokens, path)
        return doc
    if op == "replace":
        if tokens:
            _remove(doc, tokens, path)
        return _add(doc, tokens, copy.deepcopy(value), path)
    if op == "test":
        if not _json_equal(_get(doc, tokens, path), value):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
        return doc
    from_path = operation["from"]
    if op == "copy":
        return _add(doc, tokens, copy.deepcopy(_get(doc, from_tokens, from_path)), path)
    # move
    if tokens == from_tokens:
        _get(doc, from_tokens, from_path)
        return doc
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    moved = _remove(doc, from_tokens, from_path)
    return _add(doc, tokens, moved, path)


def _required(operation: dict[str, Any], key: str) -> Any:
    if key not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation is missing {key!r}")
    return operation[key]


def _get(doc: Any, tokens: list[str], pointer: str) -> Any:
    value = doc
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at token {token!r} of {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    limit = len(array) if allow_end else len(array) - 1
    if token == _END_OF_ARRAY:
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' does not refer to an existing element in {pointer!r}")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent(doc: Any, tokens: list[str], pointer: str) -> Any:
    parent = _get(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not an object or array")
    return parent


def _add(doc: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return doc


def _remove(doc: Any, tokens: list[str], pointer: str) -> Any:
    """Remove and return the value at ``tokens``; the root cannot be removed."""
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _parent(doc, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"key {token!r} not found for {pointer!r}")
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare values with JSON semantics (``true`` is not ``1``)."""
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
