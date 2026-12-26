"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` works on a deep copy of the target document, so the
caller's input is never mutated.  Operations are applied in order to that
copy; if any operation fails, a :class:`JsonPatchError` is raised and the
partially patched copy is discarded, leaving the caller with the original
document (atomic rollback).

Pointers
--------
A pointer is either ``""`` (the whole document) or a sequence of
``/``-prefixed reference tokens.  Inside a token ``~1`` decodes to ``/`` and
``~0`` decodes to ``~``; any other use of ``~`` is rejected.  Array tokens
must be ``0`` or a decimal integer without leading zeros.  The special token
``-`` (one past the last element) is only accepted as the target of ``add``,
``move`` and ``copy``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` follow
RFC 6902 section 4.  The parent of every target location must exist, and a
location may not be moved into one of its own descendants.  ``test``
compares values with JSON semantics: numbers compare numerically, but
booleans never equal numbers.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer"]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a pointer is malformed or a patch operation fails."""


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
    parts = token.split("~")
    decoded = [parts[0]]
    for part in parts[1:]:
        if part[:1] == "0":
            decoded.append("~" + part[1:])
        elif part[:1] == "1":
            decoded.append("/" + part[1:])
        else:
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return "".join(decoded)


def _array_index(token: str, array: list, *, allow_end: bool) -> int:
    """Return the list index named by ``token`` or raise for an invalid one."""
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("array index '-' is only valid as an add, move or copy target")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar with token {token!r}")


def _resolve(document: Any, tokens: list[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token)
    return value


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, parent, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {key!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target location and return ``(document, removed_value)``."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        return document, parent.pop(key)
    if isinstance(parent, list):
        return document, parent.pop(_array_index(key, parent, allow_end=False))
    raise JsonPatchError(f"parent of {key!r} is not a container")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _field(operation: dict, name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return operation[name]


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError("each patch operation must be an object")
    op = _field(operation, "op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {op!r}")
    path = parse_pointer(_field(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        return _remove(document, path)[0]
    if op == "replace":
        value = copy.deepcopy(_field(operation, "value"))
        if not path:
            return value
        document, _ = _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        if not _json_equal(_resolve(document, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(_field(operation, "from"))
    if op == "copy":
        return _add(document, path, copy.deepcopy(_resolve(document, source)))
    # move
    if path == source:
        _resolve(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    document, value = _remove(document, source)
    return _add(document, path, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    change from the patch is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result
