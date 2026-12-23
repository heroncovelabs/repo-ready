"""Apply RFC 6902 JSON Patch documents using RFC 6901 JSON Pointers.

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
:func:`apply_patch` never mutates its inputs: it works on a deep copy of the
document and returns the patched copy.  Patch values are deep-copied too, so
the result never shares mutable objects with the patch.

Pointers
--------
Tokens are split on ``/`` and unescaped in the order mandated by RFC 6901:
``~1`` becomes ``/`` first and then ``~0`` becomes ``~``.  Any other ``~``
sequence is an error.  Array indexes must be ``0`` or a decimal number without
leading zeros.  ``-`` addresses the (non-existent) slot past the end of an
array and is only valid for ``add``.

Errors
------
Every problem raises :class:`JsonPatchError` (a :class:`ValueError`).  A
failed ``test`` operation raises the subclass :class:`JsonPatchTestFailure`.
Messages name the zero-based index of the failing operation.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any, Final

__all__ = [
    "SUPPORTED_OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestFailure",
    "apply_patch",
    "parse_pointer",
    "unescape_token",
]

SUPPORTED_OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})

_VALID_ESCAPES: Final[re.Pattern[str]] = re.compile(r"(?:[^~]|~[01])*")
_ARRAY_INDEX: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers and failed operations."""


class JsonPatchTestFailure(JsonPatchError):
    """Raised when a ``test`` operation finds a value that differs from the expected one."""


def unescape_token(token: str) -> str:
    """Return a pointer reference token with RFC 6901 escapes decoded.

    ``~1`` is decoded before ``~0`` so that ``~01`` becomes ``~1``.  A ``~``
    that is not followed by ``0`` or ``1`` raises :class:`JsonPatchError`.
    """
    if not isinstance(token, str):
        raise JsonPatchError(f"pointer token must be a string, got {type(token).__name__}")
    if not _VALID_ESCAPES.fullmatch(token):
        raise JsonPatchError(f"invalid '~' escape in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.  Any
    other pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Convert an array reference token to an index, validating its range."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("index '-' is only valid for 'add'")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range for length {length}")
    return index


def _resolve(document: Any, tokens: list[str]) -> Any:
    """Return the node addressed by ``tokens`` inside ``document``."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot descend into {type(node).__name__} with {token!r}")
    return node


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into {type(parent).__name__}")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove from {type(parent).__name__}")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace inside {type(parent).__name__}")
    return document


def _test(document: Any, tokens: list[str], value: Any) -> Any:
    actual = _resolve(document, tokens)
    if not _json_equal(actual, value):
        raise JsonPatchTestFailure("test operation failed: value does not match")
    return document


def _apply_operation(document: Any, operation: Any) -> Any:
    if not isinstance(operation, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    name = operation.get("op")
    if not isinstance(name, str) or name not in SUPPORTED_OPERATIONS:
        raise JsonPatchError(f"unsupported operation {name!r}")
    if "path" not in operation:
        raise JsonPatchError(f"operation {name!r} requires 'path'")
    tokens = parse_pointer(operation["path"])
    if name == "remove":
        return _remove(document, tokens)
    if "value" not in operation:
        raise JsonPatchError(f"operation {name!r} requires 'value'")
    value = copy.deepcopy(operation["value"])
    if name == "add":
        return _add(document, tokens, value)
    if name == "replace":
        return _replace(document, tokens, value)
    return _test(document, tokens, value)


def apply_patch(document: Any, patch: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are left unchanged.  Operations run
    in order, each one seeing the result of the previous one.  If any operation
    fails, the whole call raises and no partial result is returned.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
