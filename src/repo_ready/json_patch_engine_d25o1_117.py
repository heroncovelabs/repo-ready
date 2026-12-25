"""Apply RFC 6902 JSON Patches addressed by RFC 6901 JSON Pointers.

Pure standard library.  :func:`apply_patch` takes a decoded JSON document and
a decoded patch (a list of operation objects) and returns the patched
document.  All work happens on a private copy, so a patch is atomic: either
every operation succeeds and a new document is returned, or an error is
raised and nothing has changed.  The result never shares containers with the
input document or the patch.

Errors are :class:`JsonPatchError` or one of its subclasses:

:class:`JsonPointerError`
    A pointer is malformed or does not resolve in the document.
:class:`JsonPatchTestError`
    A ``test`` operation found a different value.

Points where the RFCs leave room or are easily misread:

* The whole patch is checked for well-formedness before anything is applied.
  Unknown members of an operation are ignored, as RFC 6902 requires.
* Array indices are ASCII digits without leading zeros.  ``-`` names the
  position after the last element, so only ``add``, and the target of
  ``move`` and ``copy``, can use it.
* ``test`` compares JSON values: ``1`` equals ``1.0`` but not ``true``.
* Removing the whole document is an error, as no document would be left.
* Moving a value onto its own location changes nothing, but the location
  must exist.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

#: Operation names defined by RFC 6902.
OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_FROM_OPERATIONS = frozenset({"move", "copy"})

_INVALID_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """A patch is malformed or cannot be applied.

    ``index`` is the position of the failing operation in the patch, or
    ``None`` when the error does not belong to one operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation did not match the document."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens.

    The empty pointer addresses the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(
            f"JSON Pointer must be a string, not {type(pointer).__name__}"
        )
    if not pointer:
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(f"invalid '~' escape in JSON Pointer: {pointer!r}")
    # "~1" must be decoded first so that "~01" becomes "~1" and not "/".
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value *pointer* addresses in *document*, without copying it."""
    return _resolve(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: list[Mapping[str, Any]]) -> Any:
    """Return a new document with every operation of *patch* applied in order.

    Neither argument is modified, whether or not the patch succeeds.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(
            f"JSON Patch must be an array of operations, not {type(patch).__name__}"
        )
    index = 0
    try:
        operations = []
        for index, operation in enumerate(patch):
            operations.append(_parse_operation(operation))
        result = _clone(document)
        for index, operation in enumerate(operations):
            result = _apply_operation(result, *operation)
    except JsonPatchError as exc:
        raise type(exc)(f"operation {index}: {exc}", index) from exc
    return result


def _parse_operation(
    operation: Any,
) -> tuple[str, tuple[str, ...], tuple[str, ...], Any]:
    """Validate one operation and return its name, path, from path and value."""
    if not isinstance(operation, Mapping):
        raise JsonPatchError(
            f"operation must be an object, not {type(operation).__name__}"
        )
    name = _member(operation, "op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown op {name!r}")
    path = parse_pointer(_member(operation, "path"))
    source: tuple[str, ...] = ()
    if name in _FROM_OPERATIONS:
        source = parse_pointer(_member(operation, "from"))
    value = _member(operation, "value") if name in _VALUE_OPERATIONS else None
    if name == "move" and len(source) < len(path) and path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {_format(source)} into its own descendant {_format(path)}"
        )
    return name, path, source, value


def _member(operation: Mapping[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"missing required member {name!r}")
    return operation[name]


def _apply_operation(
    document: Any,
    name: str,
    path: tuple[str, ...],
    source: tuple[str, ...],
    value: Any,
) -> Any:
    """Apply one parsed operation to the working copy and return its new root."""
    if name == "add":
        return _add(document, path, _clone(value))
    if name == "remove":
        _remove(document, path)
        return document
    if name == "replace":
        return _replace(document, path, _clone(value))
    if name == "copy":
        return _add(document, path, _clone(_resolve(document, source)))
    if name == "move":
        moved = _resolve(document, source)
        if source == path:
            return document
        _remove(document, source)
        return _add(document, path, moved)
    if not _json_equal(_resolve(document, path), value):
        raise JsonPatchTestError(f"test failed: value at {_format(path)} differs")
    return document


def _add(document: Any, path: tuple[str, ...], value: Any) -> Any:
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    token = path[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        position = len(parent) if token == "-" else _array_index(token, len(parent) + 1, path)
        parent.insert(position, value)
    else:
        raise _not_a_container(path)
    return document


def _remove(document: Any, path: tuple[str, ...]) -> None:
    if not path:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve(document, path[:-1])
    del parent[_existing_key(parent, path)]


def _replace(document: Any, path: tuple[str, ...], value: Any) -> Any:
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    parent[_existing_key(parent, path)] = value
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for depth in range(1, len(tokens) + 1):
        current = current[_existing_key(current, tokens[:depth])]
    return current


def _existing_key(parent: Any, path: tuple[str, ...]) -> str | int:
    """Return the key or index of the existing child of *parent* at *path*."""
    token = path[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPointerError(f"path {_format(path)} does not exist")
        return token
    if isinstance(parent, list):
        return _array_index(token, len(parent), path)
    raise _not_a_container(path)


def _array_index(token: str, limit: int, path: tuple[str, ...]) -> int:
    """Convert *token* to an index below *limit*."""
    if token == "-":
        raise JsonPointerError(f"path {_format(path)} refers to a nonexistent array element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in path {_format(path)}")
    # The length check keeps int() away from absurdly long digit strings.
    if len(token) > len(str(limit)) or int(token) >= limit:
        raise JsonPointerError(f"array index out of range in path {_format(path)}")
    return int(token)


def _not_a_container(path: tuple[str, ...]) -> JsonPointerError:
    return JsonPointerError(
        f"parent of path {_format(path)} is neither an object nor an array"
    )


def _format(tokens: tuple[str, ...]) -> str:
    """Return the quoted JSON Pointer for *tokens*, for error messages."""
    pointer = "".join(
        "/" + token.replace("~", "~0").replace("/", "~1") for token in tokens
    )
    return repr(pointer)


def _clone(value: Any) -> Any:
    """Copy a JSON value.

    Unlike :func:`copy.deepcopy`, a container referenced twice becomes two
    containers, so patching one location cannot alter another.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return left == right
