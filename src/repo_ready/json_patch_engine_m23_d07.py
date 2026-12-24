"""Apply RFC 6902 JSON Patch documents atomically.

Pure standard library.  :func:`apply_json_patch` applies ``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test`` operations to a private copy of a
document and returns that copy only if every operation succeeds.  The caller's
document and patch are never mutated, so a failure part way through leaves no
partial result behind.

Locations are RFC 6901 JSON Pointers, traversed over dicts and lists only.
Array indices are ``0`` or ASCII digits without a leading zero; ``-`` names
the position after the last element and is usable only as an ``add``
destination (including the destination of ``move`` and ``copy``).

``add`` and ``replace`` with the path ``""`` replace the whole document.
Removing the whole document is an error.  Members of an operation that the
operation does not define are ignored.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestFailed",
    "JsonPointerError",
    "apply_json_patch",
    "parse_json_pointer",
    "resolve_pointer",
]

#: The operation names defined by RFC 6902.
OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """A patch is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve."""


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation found a different value."""


def parse_json_pointer(pointer: str) -> list[str]:
    """Split *pointer* into unescaped reference tokens.

    ``""`` (the whole document) gives ``[]``.  Raises
    :class:`JsonPointerError` if *pointer* is not a string, is non-empty
    without a leading ``/``, or has a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, not {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    # "~1" must be decoded first so that "~01" yields "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that *pointer* names in *document*.

    Raises :class:`JsonPointerError` if the pointer is malformed or names no
    existing value.
    """
    return _clone(_get(document, parse_json_pointer(pointer)))


def apply_json_patch(document: object, patch: Sequence[Mapping[str, object]]) -> object:
    """Return a new document with every operation of *patch* applied in order.

    Raises :class:`JsonPatchTestFailed` for a failed ``test``,
    :class:`JsonPointerError` for a malformed or unresolvable location and
    :class:`JsonPatchError` for any other invalid operation.  Messages for a
    failing operation start with its zero-based position in *patch*.
    """
    if not isinstance(patch, Sequence) or isinstance(patch, (str, bytes, bytearray)):
        raise JsonPatchError("patch must be a sequence of operations")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result


def _apply(document: object, operation: object) -> object:
    """Apply one operation to the private *document* and return the new root."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError("operation must be an object")
    name = _member(operation, "op")
    if not isinstance(name, str) or name not in OPERATIONS:
        raise JsonPatchError(f"unknown op: {name!r}")
    path = parse_json_pointer(_member(operation, "path"))

    if name == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, path)
        return document
    if name == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_get(document, path), expected):
            raise JsonPatchTestFailed(f"test failed at {operation['path']!r}")
        return document

    source = parse_json_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, path, _clone(_get(document, source)))
    if len(source) < len(path) and path[: len(source)] == source:
        raise JsonPatchError("cannot move a location into its own descendant")
    value = _get(document, source)
    if source == path:
        return document
    _remove(document, source)
    return _add(document, path, value)


def _member(operation: Mapping[str, object], key: str) -> object:
    if key not in operation:
        raise JsonPatchError(f"operation is missing {key!r}")
    return operation[key]


def _clone(value: object) -> object:
    """Deep-copy *value*, giving every dict and list position its own object."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _index(token: str, length: int, *, appending: bool = False) -> int:
    """Turn *token* into an index of an array holding *length* elements."""
    if appending and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    limit = length if appending else length - 1
    # Compare digit counts first: int() rejects extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JsonPointerError(f"array index out of range: {token}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child *token* of *container*."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _index(token, len(container))
    raise JsonPointerError(f"cannot look up {token!r} in a non-container value")


def _get(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def _add(document: object, tokens: list[str], value: object) -> object:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_index(token, len(parent), appending=True), value)
    else:
        raise JsonPointerError(f"cannot add {token!r} to a non-container value")
    return document


def _remove(document: object, tokens: list[str]) -> None:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _get(document, tokens[:-1])
    del parent[_child_key(parent, tokens[-1])]


def _replace(document: object, tokens: list[str], value: object) -> object:
    if not tokens:
        return value
    parent = _get(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare by JSON type and value, so ``true`` never equals ``1``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    return left == right
