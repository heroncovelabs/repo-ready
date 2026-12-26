"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: every operation runs against a deep
copy of the input, so if any operation fails a :class:`JsonPatchError` is
raised, the partially patched copy is discarded and the caller's document is
left exactly as it was.

Pointers are parsed by :func:`parse_pointer`, which unescapes ``~1`` to ``/``
and ``~0`` to ``~`` and rejects any other use of ``~``.  Array indices must be
``0`` or a decimal number without leading zeros; ``-`` (the slot past the last
element) is only accepted as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``document`` without modifying it."""
    return _resolve(document, parse_pointer(pointer), pointer)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; the input document
    is never modified, so a failed patch leaves no partial changes behind.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = operation.get("path")
    if not isinstance(path, str):
        raise JsonPatchError(f"{op} requires a string 'path'")
    tokens = parse_pointer(path)
    if op in _VALUE_OPS and "value" not in operation:
        raise JsonPatchError(f"{op} requires a 'value'")
    if op in _FROM_OPS:
        source = operation.get("from")
        if not isinstance(source, str):
            raise JsonPatchError(f"{op} requires a string 'from'")
        from_tokens = parse_pointer(source)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        _resolve(document, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        _remove(document, tokens, path)
        return _add(document, tokens, copy.deepcopy(operation["value"]), path)
    if op == "test":
        actual = _resolve(document, tokens, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if op == "copy":
        value = copy.deepcopy(_resolve(document, from_tokens, source))
        return _add(document, tokens, value, path)
    # move
    if tokens[: len(from_tokens)] == from_tokens and len(tokens) > len(from_tokens):
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    if tokens == from_tokens:
        _resolve(document, from_tokens, source)
        return document
    value = _remove(document, from_tokens, source)
    return _add(document, tokens, value, path)


def _resolve(document: Any, tokens: list[str], pointer: str) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token, pointer)
    return current


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"key {token!r} not found for pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == _END_OF_ARRAY and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    try:
        return _resolve(document, tokens[:-1], pointer)
    except JsonPointerError as exc:
        raise JsonPointerError(f"parent of {pointer!r} does not exist: {exc}") from exc


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, key, pointer, allow_end=True), value)
    else:
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, pointer)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"key {key!r} not found for pointer {pointer!r}")
        return parent.pop(key)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, key, pointer, allow_end=False))
    raise JsonPointerError(f"parent of {pointer!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
