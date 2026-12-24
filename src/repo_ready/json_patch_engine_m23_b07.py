"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a sequence of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The patch is atomic: operations run against a private
deep copy, so if any operation fails a :class:`JsonPatchError` is raised and
neither the caller's document nor any partially patched state is exposed.
Values taken from the patch are copied too, so the result never aliases the
caller's patch.

:func:`parse_pointer` validates and unescapes a pointer (``~1`` is ``/`` and
``~0`` is ``~``), and :func:`resolve_pointer` reads the value it references
without modifying the document.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_APPEND = "-"
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPointerError(ValueError):
    """Raised for malformed pointers or pointers that reference nothing."""


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or one of its operations fails."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string is the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has an invalid '~' escape")
    # Unescape ~1 before ~0 so that "~01" becomes "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` references in ``document``."""
    target = document
    for token in parse_pointer(pointer):
        target = _child(target, token, pointer)
    return target


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or :class:`JsonPatchTestFailed`) if any
    operation fails; ``document`` is never modified either way.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchTestFailed as exc:
            raise JsonPatchTestFailed(f"operation {index}: {exc}") from exc
        except (JsonPatchError, JsonPointerError) as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result


def _apply_operation(document: Any, operation: Mapping[str, Any]) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown op {op!r}")
    for member in _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"{op!r} operation is missing {member!r}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = _resolve_tokens(document, path, operation["path"])
        if not _json_equal(actual, operation["value"]):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        value = copy.deepcopy(_resolve_tokens(document, source, operation["from"]))
        return _add(document, path, value)
    # move
    if path == source:
        _resolve_tokens(document, source, operation["from"])
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    value = _remove(document, source)
    return _add(document, path, value)


def _add(document: Any, path: list[str], value: Any) -> Any:
    if not path:
        return value
    parent = _parent(document, path)
    token = path[-1]
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(parent, token, allow_end=True), value)
    return document


def _remove(document: Any, path: list[str]) -> Any:
    if not path:
        raise JsonPatchError("cannot remove the whole document")
    parent = _parent(document, path)
    token = path[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} does not exist")
        return parent.pop(token)
    return parent.pop(_array_index(parent, token, allow_end=False))


def _replace(document: Any, path: list[str], value: Any) -> Any:
    if not path:
        return value
    parent = _parent(document, path)
    token = path[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} does not exist")
        parent[token] = value
    else:
        parent[_array_index(parent, token, allow_end=False)] = value
    return document


def _parent(document: Any, path: list[str]) -> dict[str, Any] | list[Any]:
    pointer = _format_pointer(path[:-1])
    parent = _resolve_tokens(document, path[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent {pointer!r} is not an object or array")
    return parent


def _resolve_tokens(document: Any, tokens: list[str], pointer: str) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token, pointer)
    return target


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, Mapping):
        if token not in container:
            raise JsonPointerError(f"pointer {pointer!r}: member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPointerError(f"pointer {pointer!r}: cannot descend into {type(container).__name__}")


def _array_index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if token == _APPEND:
        if allow_end:
            return len(array)
        raise JsonPointerError("'-' refers past the end of the array")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} is out of range")
    return index


def _format_pointer(tokens: list[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values: booleans are never equal to numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (Mapping, list)) or isinstance(right, (Mapping, list)):
        return False
    return left == right
