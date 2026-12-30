"""RFC 6902 JSON Patch subset (variant d30a-153).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations over
JSON documents built from ``dict``, ``list``, ``str``, ``int``, ``float``,
``bool`` and ``None``. Patches are applied atomically: the input document is
never mutated, and if any operation fails no partial result is returned.

Validation is deliberately stricter than the RFC: unknown operation members
are rejected rather than ignored, and non-finite floats are not JSON values.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_ESCAPE = re.compile(r"~[01]")


class JsonPatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if "~" in _ESCAPE.sub("", raw):
            raise JsonPatchError(f"invalid '~' escape in path: {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _check_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string object key")
            _check_json_value(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _parse_operation(record: Any, index: int) -> PatchOperation:
    if not isinstance(record, Mapping):
        raise JsonPatchError("operation must be an object", index)
    op = record.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported op {op!r}", index)
    if "path" not in record:
        raise JsonPatchError("missing 'path'", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected members for {op!r}: {', '.join(unknown)}", index)
    try:
        tokens = parse_pointer(record["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    value = None
    if op in _VALUE_OPS:
        if "value" not in record:
            raise JsonPatchError(f"missing 'value' for {op!r}", index)
        value = record["value"]
        try:
            _check_json_value(value, "value")
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=record["path"], tokens=tokens, value=value)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a list of operation objects) in order."""
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    return tuple(_parse_operation(record, index) for index, record in enumerate(patch))


def _json_equal(left: Any, right: Any) -> bool:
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


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if position > limit:
        raise JsonPatchError(f"array index {position} out of range")
    return position


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path segment {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {token!r}")
    return current


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            if not _json_equal(document, operation.value):
                raise JsonPatchError("test failed at document root")
            return document
        return copy.deepcopy(operation.value)

    if operation.op == "test":
        if not _json_equal(_resolve(document, operation.tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document

    parent = _resolve(document, operation.tokens[:-1])
    key = operation.tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"path {operation.path!r} not found")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif isinstance(parent, list):
        position = _array_index(parent, key, allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(position, value)
        elif operation.op == "remove":
            del parent[position]
        else:
            parent[position] = value
    else:
        raise JsonPatchError(f"parent of {operation.path!r} is not a container")
    return document


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The whole patch is validated before any operation runs, and operations are
    applied to a deep copy, so ``document`` is left untouched and a failure
    anywhere rolls back every earlier operation.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result
