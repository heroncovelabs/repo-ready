"""RFC 6902 JSON Patch subset (variant d28f-153).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. Patches are applied atomically: operations run
in order against a deep copy of the document, and if any operation fails the
caller's document is left untouched and a :class:`JsonPatchError` is raised.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")
VALUE_OPS = frozenset({"add", "replace", "test"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: tuple[str, ...]
    value: Any = MISSING

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        if not all(isinstance(token, str) for token in self.path):
            raise JsonPatchError("path tokens must be strings")
        if self.op in VALUE_OPS:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op!r} operation requires a value")
            _validate_json_value(self.value, "value")
        elif self.value is not MISSING:
            raise JsonPatchError(f"{self.op!r} operation does not take a value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def format_pointer(tokens: Sequence[str]) -> str:
    """Build an RFC 6901 JSON Pointer from reference tokens."""
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def parse_operation(raw: Mapping[str, Any]) -> PatchOperation:
    """Validate one raw operation object and convert it to a PatchOperation.

    Unrecognised members are ignored, as required by RFC 6902 section 4.
    """
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(raw).__name__}")
    if "op" not in raw:
        raise JsonPatchError("operation is missing 'op'")
    op = raw["op"]
    if not isinstance(op, str):
        raise JsonPatchError("'op' must be a string")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported op: {op!r}")
    if "path" not in raw:
        raise JsonPatchError("operation is missing 'path'")
    path = parse_pointer(raw["path"])
    value = raw["value"] if op in VALUE_OPS and "value" in raw else MISSING
    return PatchOperation(op=op, path=path, value=value)


def parse_patch(raw: Sequence[Any]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document (a list of operation objects)."""
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(raw).__name__}")
    operations = []
    for index, item in enumerate(raw):
        if isinstance(item, PatchOperation):
            operations.append(item)
            continue
        try:
            operations.append(parse_operation(item))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The input document is never mutated. If any operation fails, no partial
    result escapes and a JsonPatchError naming the failing operation is raised.
    """
    _validate_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values per RFC 6902 ``test`` semantics.

    Numbers compare by value (``1 == 1.0``) but booleans are never equal to
    numbers, and object member order is irrelevant.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    path = operation.path
    pointer = format_pointer(path)
    if operation.op == "test":
        if not json_equal(_resolve(document, path), operation.value):
            raise JsonPatchError(f"test failed at {pointer!r}")
        return document
    value = copy.deepcopy(operation.value)
    if not path:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return value
    parent = _resolve(document, path[:-1])
    token = path[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and token not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        if operation.op == "remove":
            del parent[token]
        else:
            parent[token] = value
    elif isinstance(parent, list):
        if operation.op == "add":
            index = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
            parent.insert(index, value)
        else:
            index = _array_index(token, len(parent))
            if operation.op == "remove":
                del parent[index]
            else:
                parent[index] = value
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: {format_pointer(tokens[: depth + 1])!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPatchError(f"path not found: {format_pointer(tokens[: depth + 1])!r}")
    return current


def _array_index(token: str, upper: int) -> int:
    """Parse an array index token that must be strictly below ``upper``."""
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    if index >= upper:
        raise JsonPatchError(f"array index out of range: {index}")
    return index


def _validate_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string object key: {key!r}")
            _validate_json_value(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")
