"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

:func:`apply_patch` applies a sequence of patch operations (``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``) to a JSON document
and returns the patched result.  Patching is atomic: every operation runs
against a private deep copy, so if any operation fails (including a failed
``test``) a :class:`JsonPatchError` is raised and the caller's document is
left exactly as it was.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
looks a pointer up in a document without modifying it.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_APPEND = "-"
_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into its unescaped reference tokens."""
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
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: Sequence[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible to the caller.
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
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op: {op!r}")
    for member in ("path", *_REQUIRED_MEMBERS[op]):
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
        return _replace(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestFailed(f"test failed at {path!r}")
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
    parent = _parent(document, tokens, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif key == _APPEND:
        parent.append(value)
    else:
        parent.insert(_array_index(parent, key, path, allow_end=True), value)
    return document


def _remove(document: Any, tokens: list[str], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(document, tokens, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found at {path!r}")
        return parent.pop(key)
    return parent.pop(_array_index(parent, key, path, allow_end=False))


def _replace(document: Any, tokens: list[str], path: str, value: Any) -> Any:
    if not tokens:
        return value
    _remove(document, tokens, path)
    return _add(document, tokens, path, value)


def _parent(document: Any, tokens: list[str], path: str) -> Any:
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {path!r} is not an object or array")
    return parent


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _array_index(array: list[Any], token: str, pointer: str, *, allow_end: bool) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} at {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range at {pointer!r}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's ``True == 1`` coercion."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right
