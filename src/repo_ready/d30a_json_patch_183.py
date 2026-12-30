"""JSON Patch (RFC 6902) subset: ``add``, ``remove``, ``replace`` and ``test``.

Patches are validated in full before any operation runs, then applied in
order to a deep copy of the target document.  If any operation fails the
copy is discarded and the caller's document is left untouched, so a patch
either applies completely or not at all.

Paths are JSON Pointers (RFC 6901).  Array indices must be canonical decimal
integers (no sign, no leading zeros); ``-`` addresses the end of an array and
is only valid for ``add``.  Values must be plain JSON data: ``None``, ``bool``,
``int``, finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.

All failures raise :class:`JsonPatchError` (a ``ValueError``); errors raised
while applying a patch name the zero-based index of the failing operation.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation.

    ``value`` is only meaningful for ``add``, ``replace`` and ``test`` and is
    ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op; expected one of {', '.join(OPERATIONS)}")
        if not isinstance(self.path, str):
            raise JsonPatchError("path must be a string")
        parse_pointer(self.path)
        if self.op in _VALUE_OPERATIONS:
            _validate_json(self.value, "value")
        elif self.value is not None:
            raise JsonPatchError("remove does not take a value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into its unescaped reference tokens.

    ``""`` refers to the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("pointer must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if not _TOKEN_RE.fullmatch(token):
            raise JsonPatchError("pointer has an invalid '~' escape")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def parse_operation(record: Mapping[str, Any]) -> PatchOperation:
    """Validate one raw patch record and return it as a :class:`PatchOperation`."""
    if not isinstance(record, Mapping):
        raise JsonPatchError("operation must be an object")
    op = record.get("op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op; expected one of {', '.join(OPERATIONS)}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{op} has unexpected members: {', '.join(unknown)}")
    if "path" not in record:
        raise JsonPatchError(f"{op} requires a path")
    if op in _VALUE_OPERATIONS and "value" not in record:
        raise JsonPatchError(f"{op} requires a value")
    return PatchOperation(op=op, path=record["path"], value=record.get("value"))


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate a whole patch; raw records and :class:`PatchOperation` may be mixed."""
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    operations = []
    for index, item in enumerate(patch):
        try:
            operations.append(item if isinstance(item, PatchOperation) else parse_operation(item))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Return a patched copy of ``document``; ``document`` itself is never modified."""
    _validate_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _check_equal(document, value)
            return document
        return value

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
        elif key not in parent:
            raise JsonPatchError("path does not exist")
        elif operation.op == "remove":
            del parent[key]
        elif operation.op == "replace":
            parent[key] = value
        else:
            _check_equal(parent[key], value)
    elif isinstance(parent, list):
        if operation.op == "add":
            index = len(parent) if key == "-" else _array_index(key, len(parent) + 1)
            parent.insert(index, value)
        else:
            index = _array_index(key, len(parent))
            if operation.op == "remove":
                del parent[index]
            elif operation.op == "replace":
                parent[index] = value
            else:
                _check_equal(parent[index], value)
    else:
        raise JsonPatchError("path parent is not a container")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError("path does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPatchError("path traverses a non-container value")
    return current


def _array_index(token: str, limit: int) -> int:
    """Parse ``token`` as an array index that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError("array index must be a non-negative integer without leading zeros")
    index = int(token)
    if index >= limit:
        raise JsonPatchError("array index out of range")
    return index


def _check_equal(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError("test failed: value does not match")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _validate_json(value: Any, label: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, label)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} contains a non-string object key")
            _validate_json(item, label)
        return
    raise JsonPatchError(f"{label} contains a non-JSON value of type {type(value).__name__}")
