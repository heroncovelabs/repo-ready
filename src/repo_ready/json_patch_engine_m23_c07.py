"""Atomic RFC 6902 JSON Patch application with RFC 6901 JSON Pointers.

:func:`apply_patch` runs every operation against a private copy of the input
document and returns that copy only when all operations succeed.  A failure at
any point discards the copy, so callers never observe a partially patched
document and neither the input document nor the patch is ever modified.

Documents and values must be JSON data: ``dict`` with ``str`` keys, ``list``,
``str``, ``int``, finite ``float``, ``bool`` and ``None``.  Error messages name
the failing operation but never echo document values.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JSONPatchError(ValueError):
    """A patch could not be applied.

    ``index`` is the position of the failing operation within the patch, or
    ``None`` when the failure is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.message = message
        self.index = index


class JSONPointerError(JSONPatchError):
    """A JSON Pointer is malformed or does not resolve."""


class JSONPatchTestError(JSONPatchError):
    """A ``test`` operation did not match the target value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens.

    The empty string refers to the whole document and yields no tokens.
    """
    if not isinstance(pointer, str):
        raise JSONPointerError("pointer must be a string")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JSONPointerError("non-empty pointer must start with '/'")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JSONPointerError("'~' must be followed by '0' or '1'")
    # "~1" is decoded before "~0" so that "~01" yields "~1", not "/".
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value (not a copy) that ``pointer`` refers to in ``document``."""
    return _resolve(document, parse_pointer(pointer))


def apply_patch(document: object, patch: list[Mapping[str, object]]) -> object:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    Operations run in order, each seeing the effect of the ones before it.
    Members an operation does not define are ignored.  Removing the document
    root is rejected because no JSON document would remain.

    Raises :class:`JSONPointerError` for invalid or unresolvable pointers,
    :class:`JSONPatchTestError` for a failed ``test`` and
    :class:`JSONPatchError` for any other invalid input.
    """
    if not isinstance(patch, list):
        raise JSONPatchError("patch must be a list of operations")
    try:
        result = _clone(document)
    except RecursionError:
        raise JSONPatchError("document is nested too deeply or is cyclic") from None
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JSONPatchError as error:
            raise type(error)(error.message, index) from None
        except RecursionError:
            raise JSONPatchError("value is nested too deeply or is cyclic", index) from None
    return result


def _apply_operation(document: object, operation: object) -> object:
    if not isinstance(operation, Mapping):
        raise JSONPatchError("operation must be an object")
    name = _member(operation, "op")
    if name not in ("add", "remove", "replace", "move", "copy", "test"):
        raise JSONPatchError("'op' must be add, remove, replace, move, copy or test")
    path = parse_pointer(_member(operation, "path"))

    if name == "add":
        return _add(document, path, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, path)
        return document
    if name == "replace":
        return _replace(document, path, _clone(_member(operation, "value")))
    if name == "test":
        expected = _clone(_member(operation, "value"))
        if not _json_equal(_resolve(document, path), expected):
            raise JSONPatchTestError("test failed: value does not match")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, path, _clone(_resolve(document, source)))
    if source == path:
        _resolve(document, source)
        return document
    if path[: len(source)] == source:
        raise JSONPatchError("cannot move a value into one of its own children")
    return _add(document, path, _remove(document, source))


def _member(operation: Mapping[str, object], key: str) -> object:
    if key not in operation:
        raise JSONPatchError(f"missing required member '{key}'")
    return operation[key]


def _resolve(document: object, tokens: list[str]) -> object:
    for token in tokens:
        document = document[_key(document, token)]
    return document


def _key(container: object, token: str) -> str | int:
    """Return the key or index of the existing member named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JSONPointerError("object member does not exist")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container) - 1)
    raise JSONPointerError("cannot traverse into a value that is not an object or array")


def _array_index(token: str, maximum: int) -> int:
    if _ARRAY_INDEX_RE.fullmatch(token) is None:
        raise JSONPointerError("invalid array index")
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(token) > len(str(max(maximum, 0))) or int(token) > maximum:
        raise JSONPointerError("array index out of range")
    return int(token)


def _add(document: object, tokens: list[str], value: object) -> object:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        position = len(parent) if token == "-" else _array_index(token, len(parent))
        parent.insert(position, value)
    else:
        raise JSONPointerError("target parent is not an object or array")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Delete the target from ``document`` and return the removed value."""
    if not tokens:
        raise JSONPatchError("cannot remove the document root")
    parent = _resolve(document, tokens[:-1])
    return parent.pop(_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    parent[_key(parent, tokens[-1])] = value
    return document


def _clone(value: object) -> object:
    """Deep-copy JSON data, rejecting anything JSON cannot represent.

    Unlike :func:`copy.deepcopy`, shared references are copied separately so
    that patching one location can never change another.
    """
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _clone(item) for key, item in value.items()}
    raise JSONPatchError("value is not valid JSON data")


def _json_equal(left: object, right: object) -> bool:
    """Compare per RFC 6902 section 4.6, where booleans are not numbers."""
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
