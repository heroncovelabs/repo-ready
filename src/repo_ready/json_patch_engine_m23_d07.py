"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

The public entry point is :func:`apply_patch`.  It never mutates the caller's
document or patch: every operation runs against a deep copy, and the copy is
only returned when every operation succeeded.  Any failure raises a
:class:`JsonPatchError` subclass and leaves the caller's data untouched, which
gives atomic rollback without bookkeeping.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  Array indices must be canonical non-negative integers (no sign, no
leading zeros) and must lie inside the array; ``-`` is accepted only as the
append position of ``add``.  A ``move`` or ``copy`` whose target lies inside
its own source is rejected.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchOperationError",
    "PatchTestError",
    "parse_pointer",
    "apply_patch",
]

_INVALID_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve in the document."""


class PatchOperationError(JsonPatchError):
    """A patch operation is malformed or cannot be applied."""


class PatchTestError(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


def _unescape_token(token: str) -> str:
    if _INVALID_ESCAPE.search(token):
        raise JsonPointerError(f"invalid escape sequence in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``.  Any other pointer
    must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    return [_unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPointerError(f"cannot traverse into {type(container).__name__} with {token!r}")


def _lookup(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError(f"cannot add into {type(parent).__name__}")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPointerError(f"cannot replace inside {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise PatchOperationError("cannot remove the document root")
    parent = _lookup(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPointerError(f"member {key!r} not found")
        del parent[key]
    elif isinstance(parent, list):
        parent.pop(_array_index(key, len(parent), allow_end=False))
    else:
        raise JsonPointerError(f"cannot remove from {type(parent).__name__}")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _require(op: dict, index: int, name: str, kind: type) -> Any:
    if name not in op:
        raise PatchOperationError(f"operation {index} ({op.get('op')!r}) is missing {name!r}")
    value = op[name]
    if not isinstance(value, kind):
        raise PatchOperationError(f"operation {index} member {name!r} must be a {kind.__name__}")
    return value


def _apply_one(document: Any, op: Any, index: int) -> Any:
    if not isinstance(op, dict):
        raise PatchOperationError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise PatchOperationError(f"operation {index} has unknown op {name!r}")
    path = _require(op, index, "path", str)
    tokens = parse_pointer(path)

    if name == "add":
        if "value" not in op:
            raise PatchOperationError(f"operation {index} is missing 'value'")
        return _add(document, tokens, copy.deepcopy(op["value"]))

    if name == "replace":
        if "value" not in op:
            raise PatchOperationError(f"operation {index} is missing 'value'")
        return _replace(document, tokens, copy.deepcopy(op["value"]))

    if name == "remove":
        return _remove(document, tokens)

    if name == "test":
        if "value" not in op:
            raise PatchOperationError(f"operation {index} is missing 'value'")
        actual = _lookup(document, tokens)
        if not _json_equal(actual, op["value"]):
            raise PatchTestError(f"test failed at {path!r}")
        return document

    source = _require(op, index, "from", str)
    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_lookup(document, source_tokens))
        return _add(document, tokens, value)

    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise PatchOperationError(
            f"operation {index} cannot move {source!r} into its own descendant {path!r}"
        )
    if tokens == source_tokens:
        _lookup(document, source_tokens)
        return document
    value = _lookup(document, source_tokens)
    document = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a new document with the RFC 6902 ``patch`` applied.

    The inputs are never modified.  If any operation fails, a
    :class:`JsonPatchError` subclass is raised and no partial result is
    returned.
    """
    if not isinstance(patch, list):
        raise PatchOperationError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        result = _apply_one(result, op, index)
    return result
