"""RFC 6902 JSON Patch subset (variant d30b-193).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations on
JSON-compatible Python values (``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys). Patches are applied
atomically: the input document is never mutated, and if any operation fails
a :class:`JsonPatchError` is raised and no partial result is returned.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchTestFailure",
    "Operation",
    "parse_pointer",
    "parse_operation",
    "parse_patch",
    "apply_patch",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})

_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers or failed operations."""


class PatchTestFailure(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


_MISSING: Any = object()


@dataclass(frozen=True)
class Operation:
    """A single validated patch operation."""

    op: str
    path: str
    value: Any = field(default=_MISSING, repr=False)

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {SUPPORTED_OPS}")
        parse_pointer(self.path)
        has_value = self.value is not _MISSING
        if self.op in _VALUE_OPS and not has_value:
            raise JsonPatchError(f"op {self.op!r} requires a 'value'")
        if self.op == "remove" and has_value:
            raise JsonPatchError("op 'remove' does not accept a 'value'")
        if has_value:
            _validate_json(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        return parse_pointer(self.path)

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.value is not _MISSING:
            record["value"] = copy.deepcopy(self.value)
        return record


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Parse an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _TOKEN_RE.fullmatch(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_operation(record: Mapping[str, Any]) -> Operation:
    """Validate one raw patch record (a JSON object) into an :class:`Operation`."""
    if not isinstance(record, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchError(f"operation keys must be strings, got {key!r}")
    if "op" not in record:
        raise JsonPatchError("operation is missing 'op'")
    if "path" not in record:
        raise JsonPatchError("operation is missing 'path'")
    op = record["op"]
    if not isinstance(op, str):
        raise JsonPatchError(f"'op' must be a string, got {type(op).__name__}")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported op {op!r}; expected one of {SUPPORTED_OPS}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise JsonPatchError(f"op {op!r} has unexpected member(s): {', '.join(unknown)}")
    return Operation(op=op, path=record["path"], value=record.get("value", _MISSING))


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[Operation, ...]:
    """Validate a whole patch document (a JSON array of operations)."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        if isinstance(record, Operation):
            operations.append(record)
            continue
        try:
            operations.append(parse_operation(record))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | Operation]) -> Any:
    """Return a patched copy of ``document``; the original is never modified.

    The whole patch is validated before any operation runs. If an operation
    fails, :class:`JsonPatchError` (or :class:`PatchTestFailure`) is raised
    and the working copy is discarded, so the change is all-or-nothing.
    """
    _validate_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except PatchTestFailure as exc:
            raise PatchTestFailure(f"operation {index}: {exc}") from None
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _apply_one(document: Any, operation: Operation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op in ("add", "replace"):
            return copy.deepcopy(operation.value)
        if operation.op == "test":
            _check_equal(document, operation)
            return document
        raise JsonPatchError("cannot remove the document root")

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError(f"path {operation.path!r}: parent is not a container")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: Operation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"path {operation.path!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[key], operation)


def _apply_to_array(parent: list[Any], key: str, operation: Operation) -> None:
    if operation.op == "add":
        if key == "-":
            parent.append(copy.deepcopy(operation.value))
            return
        index = _array_index(key, len(parent) + 1, operation.path)
        parent.insert(index, copy.deepcopy(operation.value))
        return
    index = _array_index(key, len(parent), operation.path)
    if operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[index], operation)


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            target = target[_array_index(token, len(target), path)]
        else:
            raise JsonPatchError(f"path {path!r} traverses a non-container value")
    return target


def _array_index(token: str, limit: int, path: str) -> int:
    """Parse ``token`` as an array index that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"path {path!r}: {token!r} is not a valid array index")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"path {path!r}: index {index} is out of range")
    return index


def _check_equal(actual: Any, operation: Operation) -> None:
    if not _json_equal(actual, operation.value):
        raise PatchTestFailure(f"test failed at path {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare per RFC 6902 section 4.6: types must match, order matters for arrays."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if left is None or right is None:
        return left is None and right is None
    return type(left) is type(right) and left == right


def _validate_json(value: Any, where: str) -> None:
    """Reject values that cannot be represented in JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r} is not valid JSON")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key {key!r} is not a string")
            _validate_json(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where}: {type(value).__name__} is not a JSON value")
