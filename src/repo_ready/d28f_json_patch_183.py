"""RFC 6902 JSON Patch subset (variant d28f-183).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. Patches are applied atomically: every operation
runs against a private deep copy, so a failing operation leaves the caller's
document untouched and no partial result is ever returned.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_ALLOWED_KEYS = frozenset({"op", "path", "value"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            _validate_json_value(self.value, self.path)
        elif self.value is not None:
            raise JsonPatchError(f"op {self.op!r} does not take a value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise JsonPatchError(f"path {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(operations: Iterable[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate raw patch records and convert them to ``PatchOperation`` objects."""
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(operations, Iterable):
        raise JsonPatchError("patch must be a sequence of operation objects")
    parsed = []
    for index, record in enumerate(operations):
        if isinstance(record, PatchOperation):
            parsed.append(record)
            continue
        if not isinstance(record, Mapping):
            raise JsonPatchError(f"operation {index} must be an object, got {type(record).__name__}")
        unknown = sorted(str(key) for key in record if key not in _ALLOWED_KEYS)
        if unknown:
            raise JsonPatchError(f"operation {index} has unknown members: {', '.join(unknown)}")
        for member in ("op", "path"):
            if member not in record:
                raise JsonPatchError(f"operation {index} is missing {member!r}")
        op = record["op"]
        if not isinstance(op, str):
            raise JsonPatchError(f"operation {index} 'op' must be a string")
        if op in _VALUE_OPS and "value" not in record:
            raise JsonPatchError(f"operation {index} ({op}) is missing 'value'")
        if op == "remove" and "value" in record:
            raise JsonPatchError(f"operation {index} (remove) must not have 'value'")
        try:
            parsed.append(PatchOperation(op=op, path=record["path"], value=record.get("value")))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(parsed)


def apply_patch(document: Any, operations: Iterable[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``operations`` to ``document`` and return the patched copy.

    The input document is never mutated. If any operation fails, a
    ``JsonPatchError`` is raised and none of the operations take effect.
    """
    _validate_json_value(document, "")
    ops = parse_patch(operations)
    result = copy.deepcopy(document)
    for index, operation in enumerate(ops):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.path!r}) failed: {exc}") from None
    return result


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        actual = _resolve(document, tokens)
        if not _json_equal(actual, operation.value):
            raise JsonPatchError("test value does not match")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif isinstance(parent, list):
        if operation.op == "add":
            index = len(parent) if key == "-" else _array_index(key, len(parent) + 1)
            parent.insert(index, value)
        else:
            index = _array_index(key, len(parent))
            if operation.op == "remove":
                del parent[index]
            else:
                parent[index] = value
    else:
        raise JsonPatchError(f"cannot address {key!r} inside a {type(parent).__name__}")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPatchError(f"cannot address {token!r} inside a {type(current).__name__}")
    return current


def _array_index(token: str, limit: int) -> int:
    """Parse an array index token; valid indices are ``0 <= index < limit``."""
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _validate_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number at {where!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{where}/{index}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object key {key!r} at {where!r} is not a string")
            _validate_json_value(item, f"{where}/{key}")
        return
    raise JsonPatchError(f"unsupported value type {type(value).__name__} at {where!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values per RFC 6902: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return left == right
