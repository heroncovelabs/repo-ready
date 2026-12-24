"""Apply RFC 6902 JSON Patch documents with atomic rollback.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document and patch are never mutated: the
operations run against a deep copy, so a failure in any operation discards
every change made by the operations before it and the caller simply keeps the
original document.

Paths are RFC 6901 JSON Pointers.  ``""`` refers to the whole document and
every other pointer is a sequence of ``/``-prefixed reference tokens in which
``~1`` decodes to ``/`` and ``~0`` decodes to ``~``.  Any other use of ``~``
is rejected.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` (the position after the last element) is only accepted as the
target of ``add`` (and therefore of ``move`` and ``copy``).

All failures raise :class:`JsonPatchError`, which carries the zero-based
``index`` of the failing operation (``None`` for errors in the patch as a
whole) and a human-readable message.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch cannot be applied."""

    def __init__(self, message: str, index: int | None = None) -> None:
        self.index = index
        self.message = message
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    chars = []
    i = 0
    while i < len(token):
        char = token[i]
        if char == "~":
            following = token[i + 1 : i + 2]
            if following == "0":
                chars.append("~")
            elif following == "1":
                chars.append("/")
            else:
                raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
            i += 2
        else:
            chars.append(char)
            i += 1
    return "".join(chars)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The returned value is the object inside ``document`` itself, not a copy.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {pointer!r} does not exist: no member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"path {pointer!r} does not exist: cannot traverse into a scalar")


def _array_index(array: list, token: str, pointer: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"path {pointer!r}: '-' does not refer to an existing element")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"path {pointer!r}: {token!r} is not a valid array index")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"path {pointer!r}: array index {index} is out of range")
    return index


def _parent(document: Any, pointer: str) -> tuple[Any, str]:
    """Return the container holding the last token of ``pointer`` and that token."""
    tokens = parse_pointer(pointer)
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"path {pointer!r}: parent is not an object or array")
    return parent, tokens[-1]


def _add(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    """Remove the value at ``pointer``; return ``(document, removed_value)``."""
    if pointer == "":
        raise JsonPatchError("cannot remove the whole document")
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist: no member {token!r}")
        return document, parent.pop(token)
    return document, parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent, token = _parent(document, pointer)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path {pointer!r} does not exist: no member {token!r}")
        parent[token] = value
    else:
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values per RFC 6902 section 4.6 (booleans are not numbers)."""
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


def _member(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"{operation['op']!r} operation is missing {name!r}", index)
    return operation[name]


def _apply_operation(document: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object", index)
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown operation {op!r}", index)
    path = _member(operation, "path", index)
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string", index)

    if op in _VALUE_OPS:
        value = copy.deepcopy(_member(operation, "value", index))
        if op == "add":
            return _add(document, path, value)
        if op == "replace":
            return _replace(document, path, value)
        if not _json_equal(resolve_pointer(document, path), value):
            raise JsonPatchError(f"test failed: value at {path!r} does not match", index)
        return document

    if op == "remove":
        return _remove(document, path)[0]

    source = _member(operation, "from", index)
    if not isinstance(source, str):
        raise JsonPatchError("'from' must be a string", index)
    if op == "copy":
        return _add(document, path, copy.deepcopy(resolve_pointer(document, source)))
    if path == source:
        resolve_pointer(document, source)
        return document
    if path.startswith(source + "/") or source == "":
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}", index)
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    The operations are applied all-or-nothing: if any of them fails a
    :class:`JsonPatchError` is raised and no partial result is exposed.
    Neither ``document`` nor ``patch`` is modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation, index)
        except JsonPatchError as exc:
            if exc.index is None:
                raise JsonPatchError(exc.message, index) from None
            raise
    return result
