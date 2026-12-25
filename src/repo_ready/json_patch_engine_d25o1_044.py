"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

``apply_patch`` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy``, ``test``) to a JSON document.  The patch is
atomic: operations run against a deep copy, so if any operation fails the
caller's document is left untouched and a :class:`JsonPatchError` is raised.
The caller's input is never mutated, even on success; the patched document
is returned.

Array indices must be ``"0"`` or a decimal without leading zeros; ``"-"``
(one past the end) is accepted only as an ``add`` target.  Missing parents,
out-of-range indices and moving a location into its own descendant are
rejected.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields no tokens.  ``~1`` becomes
    ``/`` and ``~0`` becomes ``~``; any other use of ``~`` is an error.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if re.search(r"~(?![01])", token):
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``.

    The document is only read, never modified.
    """
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token, pointer)
    return current


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or none takes effect: on failure a
    :class:`JsonPatchError` is raised and ``document`` is unchanged.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    path = _required(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_required(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_required(operation, "value"))
        if not tokens:
            return value
        parent = _parent(document, tokens, path)
        key = _existing_key(parent, tokens[-1], path)
        parent[key] = value
        return document
    if op == "test":
        expected = _required(operation, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = _required(operation, "from")
    from_tokens = parse_pointer(from_path)
    if op == "move":
        if from_tokens == tokens:
            resolve_pointer(document, from_path)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
        value = _remove(document, from_tokens, from_path)
        return _add(document, tokens, value, path)
    value = copy.deepcopy(resolve_pointer(document, from_path))
    return _add(document, tokens, value, path)


def _add(document: Any, tokens: list[str], value: Any, path: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, path)
    token = tokens[-1]
    if isinstance(parent, list):
        if token == "-":
            parent.append(value)
        else:
            index = _array_index(token, path)
            if index > len(parent):
                raise JsonPatchError(f"array index out of range: {path!r}")
            parent.insert(index, value)
    else:
        parent[token] = value
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, path)
    key = _existing_key(parent, tokens[-1], path)
    return parent.pop(key)


def _parent(document: Any, tokens: list[str], path: str) -> dict | list:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return parent


def _child(container: Any, token: str, path: str) -> Any:
    key = _existing_key(container, token, path)
    return container[key]


def _existing_key(container: Any, token: str, path: str) -> str | int:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path does not exist: {path!r}")
        return token
    if isinstance(container, list):
        index = _array_index(token, path)
        if index >= len(container):
            raise JsonPatchError(f"array index out of range: {path!r}")
        return index
    raise JsonPatchError(f"cannot traverse into a scalar value: {path!r}")


def _array_index(token: str, path: str) -> int:
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    return int(token)


def _required(operation: Mapping[str, Any], member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {member!r}")
    return operation[member]


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
