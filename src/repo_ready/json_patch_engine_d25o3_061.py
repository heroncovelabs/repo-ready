"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of patch operations (``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``) to a JSON document.
Application is atomic: every operation runs against a private deep copy, and
the patched copy is returned only if all operations succeed.  If any
operation fails, :class:`JsonPatchError` is raised and the caller's document
is left exactly as it was.

:func:`parse_pointer` validates a JSON Pointer and unescapes its reference
tokens (``~1`` becomes ``/`` and ``~0`` becomes ``~``, in that order), and
:func:`resolve_pointer` reads the value it references without mutating the
document.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string is the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _INVALID_ESCAPE.search(token):
            raise JsonPointerError(f"invalid escape sequence in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document``."""
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` if any operation fails; in that case no
    change is visible to the caller.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            working = _apply_operation(working, operation)
        except (JsonPatchError, JsonPointerError) as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from exc
    return working


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation: {op!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_member(operation, "value")), path)
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        value = copy.deepcopy(_member(operation, "value"))
        if not tokens:
            return value
        _remove(document, tokens, path)
        return _add(document, tokens, value, path)
    if op == "test":
        expected = _member(operation, "value")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document

    from_path = _member(operation, "from")
    from_tokens = parse_pointer(from_path)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, from_path))
        return _add(document, tokens, value, path)
    # move
    if from_tokens == tokens:
        resolve_pointer(document, from_path)
        return document
    if tokens[: len(from_tokens)] == from_tokens:
        raise JsonPatchError(f"cannot move {from_path!r} into its own descendant {path!r}")
    value = _remove(document, from_tokens, from_path)
    return _add(document, tokens, value, path)


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {operation.get('op')!r} is missing {name!r}")
    value = operation[name]
    if name in ("path", "from") and not isinstance(value, str):
        raise JsonPatchError(f"{name!r} must be a string")
    return value


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into scalar for {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if token == _END_OF_ARRAY and allow_end:
        return len(array)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _parent(document: Any, tokens: list[str], pointer: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {pointer!r} is not a container")
    return parent


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, tokens, pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found for {pointer!r}")
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, pointer, allow_end=False))


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
