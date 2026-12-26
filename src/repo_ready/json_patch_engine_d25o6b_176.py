"""Apply RFC 6902 JSON Patches to parsed JSON documents.

Pure standard library.  :func:`apply_patch` takes a document made of dicts,
lists and scalars plus a list of operations, and returns the patched document.
All work happens on a private copy, so a patch is atomic: either every
operation succeeds and the new document is returned, or an exception is raised
and the caller's document is exactly as it was.  The result shares no mutable
state with the input document or the patch.

Locations are RFC 6901 JSON Pointers, handled by :func:`parse_pointer` and
:func:`resolve_pointer`.  Array indices must be ``0`` or digits without a
leading zero; ``-`` (the position after the last element) is only meaningful
as the target of an insertion.

Choices where the RFCs leave room:

* The whole document (pointer ``""``) can be added, replaced, tested, copied
  or moved onto, but not removed, since no document would be left.
* Moving a value onto its own location is a no-op, provided it exists.
* ``test`` compares by JSON type: ``1`` equals ``1.0`` but not ``true``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``index`` is the position of the failing operation in the patch, or
    ``None`` when the error is not tied to one operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(
            f"JSON Pointer must be a string, got {type(pointer).__name__}"
        )
    if not pointer:
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer must start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JsonPointerError(
            f"'~' must be followed by '0' or '1' in JSON Pointer: {pointer!r}"
        )
    # "~1" has to be decoded first so that "~01" becomes "~1", not "/".
    return tuple(
        token.replace("~1", "/").replace("~0", "~")
        for token in pointer[1:].split("/")
    )


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value *pointer* refers to inside *document* (not a copy)."""
    return _resolve(document, parse_pointer(pointer))


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return a copy of *document* with every operation of *patch* applied.

    Raises :class:`JsonPatchError` (or a subclass) at the first operation that
    fails.  Neither argument is ever modified.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(
            f"patch must be a list of operations, got {type(patch).__name__}"
        )
    result = _clone(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}", index) from exc
    return result


def _apply_operation(document: Any, operation: Any) -> Any:
    """Apply one operation to the working copy and return the new root."""
    if not isinstance(operation, dict):
        raise JsonPatchError(
            f"operation must be an object, got {type(operation).__name__}"
        )
    name = _member(operation, "op")
    if name not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JsonPatchError(f"unknown op: {name!r}")
    path = parse_pointer(_member(operation, "path"))

    if name == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if name == "remove":
        return _remove(document, path)
    if name == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_resolve(document, path), expected):
            raise JsonPatchTestError(
                f"test failed: value at {_format(path)} is not the expected value"
            )
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "move" and len(source) < len(path) and path[: len(source)] == source:
        raise JsonPatchError(
            f"cannot move {_format(source)} into its own descendant {_format(path)}"
        )
    value = _resolve(document, source)
    if name == "copy":
        return _add(document, path, _clone(value))
    if source == path:
        return document
    return _add(_remove(document, source), path, value)


def _member(operation: dict[str, Any], name: str) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation is missing required member {name!r}")
    return operation[name]


def _add(document: Any, path: tuple[str, ...], value: Any) -> Any:
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    if isinstance(parent, list):
        if path[-1] == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(path, len(parent)), value)
    elif isinstance(parent, dict):
        parent[path[-1]] = value
    else:
        raise _not_a_container(path)
    return document


def _remove(document: Any, path: tuple[str, ...]) -> Any:
    if not path:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve(document, path[:-1])
    del parent[_existing_key(parent, path)]
    return document


def _replace(document: Any, path: tuple[str, ...], value: Any) -> Any:
    if not path:
        return value
    parent = _resolve(document, path[:-1])
    parent[_existing_key(parent, path)] = value
    return document


def _resolve(document: Any, path: tuple[str, ...]) -> Any:
    current = document
    for depth in range(1, len(path) + 1):
        current = current[_existing_key(current, path[:depth])]
    return current


def _existing_key(parent: Any, path: tuple[str, ...]) -> str | int:
    """Return the key or index of the existing child of *parent* at *path*."""
    if isinstance(parent, list):
        return _array_index(path, len(parent) - 1)
    if not isinstance(parent, dict):
        raise _not_a_container(path)
    if path[-1] not in parent:
        raise JsonPointerError(f"path does not exist: {_format(path)}")
    return path[-1]


def _array_index(path: tuple[str, ...], highest: int) -> int:
    """Parse the last token of *path* as an array index of at most *highest*."""
    token = path[-1]
    if token == "-":
        raise JsonPointerError(
            f"'-' does not refer to an existing array element: {_format(path)}"
        )
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r} in {_format(path)}")
    # Comparing lengths first keeps int() away from absurdly long digit strings.
    if len(token) > len(str(highest)) or int(token) > highest:
        raise JsonPointerError(f"array index out of range: {_format(path)}")
    return int(token)


def _not_a_container(path: tuple[str, ...]) -> JsonPointerError:
    return JsonPointerError(
        f"parent of {_format(path)} is neither an object nor an array"
    )


def _format(path: tuple[str, ...]) -> str:
    pointer = "".join(
        "/" + token.replace("~", "~0").replace("/", "~1") for token in path
    )
    return repr(pointer)


def _clone(value: Any) -> Any:
    """Copy a JSON value.

    Unlike :func:`copy.deepcopy`, a container referenced from two places
    becomes two containers, so patching one place cannot change the other.
    """
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    # Python treats True == 1, JSON does not.
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return bool(left == right)
