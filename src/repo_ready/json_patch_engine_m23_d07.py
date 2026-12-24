"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a deep copy of the caller's
document.  Patches are atomic: if any operation fails, :class:`JsonPatchError`
is raised, the partially patched copy is discarded and the caller's document
is never touched.

:func:`parse_pointer` splits a JSON Pointer into reference tokens, decoding
``~1`` to ``/`` and ``~0`` to ``~`` (in that order, per RFC 6901), and
:func:`resolve_pointer` evaluates a pointer against a document without
mutating it.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Mapping
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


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
    """Return the value ``pointer`` references inside ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is never mutated."""
    if isinstance(patch, (str, bytes, Mapping)):
        raise JsonPatchError("patch must be a sequence of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPointerError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = parse_pointer(_member(operation, "path"))

    if op == "add":
        return _add(document, path, copy.deepcopy(_member(operation, "value")))
    if op == "remove":
        return _remove(document, path)
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if path:
            _remove(document, path)
        return _add(document, path, value)
    if op == "test":
        expected = _member(operation, "value")
        if not _json_equal(_get(document, path), expected):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    from_path = parse_pointer(_member(operation, "from"))
    if op == "copy":
        return _add(document, path, copy.deepcopy(_get(document, from_path)))
    # op == "move"
    if from_path == path:
        _get(document, from_path)
        return document
    if path[: len(from_path)] == from_path:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    value = _get(document, from_path)
    document = _remove(document, from_path)
    return _add(document, path, value)


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    return operation[name]


def _get(document: Any, tokens: list[str]) -> Any:
    value = document
    for token in tokens:
        value = _child(value, token, _format(tokens))
    return value


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        position = len(parent) if key == _END_OF_ARRAY else _array_index(key, _format(tokens))
        if position > len(parent):
            raise JsonPointerError(f"array index {key} out of range in {_format(tokens)!r}")
        parent.insert(position, value)
    else:
        raise JsonPointerError(f"parent of {_format(tokens)!r} is not a container")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _get(document, tokens[:-1])
    _child(parent, tokens[-1], _format(tokens))
    if isinstance(parent, dict):
        del parent[tokens[-1]]
    else:
        del parent[int(tokens[-1])]
    return document


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, pointer)
        if index >= len(container):
            raise JsonPointerError(f"array index {token} out of range in {pointer!r}")
        return container[index]
    raise JsonPointerError(f"cannot traverse into scalar at {token!r} in {pointer!r}")


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _format(tokens: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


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
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right
