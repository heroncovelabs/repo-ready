"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of patch operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) and returns the patched
document.  The patch is atomic: every operation runs against a deep copy of
the caller's document, so if any operation fails the caller's document is
left exactly as it was and no partially patched result escapes.

:func:`parse_pointer` splits a JSON Pointer into unescaped reference tokens
(``~1`` becomes ``/`` and ``~0`` becomes ``~``) and :func:`resolve_pointer`
looks a pointer up in a document without modifying it.

Array indices must be ``0`` or a decimal number without leading zeros, and
must refer to an existing element; ``add`` may also target one past the last
element, written either as that number or as ``-``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_END_OF_ARRAY = "-"
_REQUIRED_MEMBERS = {
    "add": ("path", "value"),
    "remove": ("path",),
    "replace": ("path", "value"),
    "move": ("from", "path"),
    "copy": ("from", "path"),
    "test": ("path", "value"),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed pointers or pointers that do not resolve."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    The empty string refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"pointer {pointer!r} has a '~' not followed by '0' or '1'")
    # ``~1`` must be decoded before ``~0`` so that ``~01`` becomes ``~1``.
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer.split("/")[1:]]


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _get(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Raises :class:`JsonPatchError` (or a subclass) if any operation fails;
    the caller's ``document`` is never modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_operation(result, operation)
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"unknown operation {op!r}")
    missing = [member for member in _REQUIRED_MEMBERS[op] if member not in operation]
    if missing:
        raise JsonPatchError(f"{op!r} operation is missing {', '.join(missing)}")

    path = parse_pointer(operation["path"])
    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        if not path:
            raise JsonPatchError("cannot remove the whole document")
        _remove(document, path)
        return document
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "test":
        actual = _get(document, path)
        if not _json_equal(actual, operation["value"]):
            raise PatchTestFailedError(
                f"test failed at {operation['path']!r}: "
                f"expected {operation['value']!r}, found {actual!r}"
            )
        return document

    source = parse_pointer(operation["from"])
    if op == "copy":
        return _add(document, path, copy.deepcopy(_get(document, source)))
    # op == "move"
    if path == source:
        _get(document, source)
        return document
    if path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {operation['from']!r} into its own descendant {operation['path']!r}"
        )
    return _add(document, path, _remove(document, source))


def _array_index(token: str, length: int, *, for_add: bool = False) -> int:
    if for_add and token == _END_OF_ARRAY:
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if for_add else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {length}")
    return index


def _child(node: Any, token: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPointerError(f"member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(token, len(node))]
    raise JsonPointerError(f"cannot traverse into {type(node).__name__} with {token!r}")


def _get(document: Any, tokens: list[str]) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token)
    return node


def _parent(document: Any, tokens: list[str]) -> tuple[dict[str, Any] | list[Any], str]:
    parent = _get(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPointerError(f"parent of {tokens[-1]!r} is a {type(parent).__name__}")
    return parent, tokens[-1]


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[token] = value
    else:
        parent.insert(_array_index(token, len(parent), for_add=True), value)
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        return parent.pop(token)
    return parent.pop(_array_index(token, len(parent)))


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, token = _parent(document, tokens)
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"member {token!r} not found")
        parent[token] = value
    else:
        parent[_array_index(token, len(parent))] = value
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare by JSON semantics, where ``true`` is not the number ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return bool(left == right)
