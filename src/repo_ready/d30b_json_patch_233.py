"""RFC 6902 JSON Patch subset (``add``, ``remove``, ``replace``, ``test``).

``parse_patch`` strictly validates a raw patch document (a list of operation
objects) into immutable :class:`PatchOperation` records.  ``apply_patch``
applies them to a deep copy of the target document, so a failing operation
leaves the caller's document untouched: either every operation succeeds or
none takes effect.

Paths are RFC 6901 JSON Pointers.  Array indices must be canonical decimal
numbers (no sign, no leading zeros); ``-`` names the end of an array and is
only valid as the target of ``add``.  ``test`` compares values with JSON
semantics, so ``true`` never equals ``1`` while ``1`` equals ``1.0``.  Only
JSON-compatible values (``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys) are accepted.  Only the
standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS = ("add", "remove", "replace", "test")
_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for a malformed patch, pointer or document, or a failed operation."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPERATIONS:
            _copy_json(self.value, "value")
        elif self.value is not None:
            raise JsonPatchError("'remove' takes no value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("path must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path {pointer!r} must be empty or start with '/'")
    if _BAD_ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"path {pointer!r} has an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def parse_patch(raw: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document into a tuple of :class:`PatchOperation`."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise JsonPatchError("patch must be a list of operation objects")
    operations = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise JsonPatchError(f"operation {index} must be an object")
        op = item.get("op")
        if not isinstance(op, str) or op not in OPERATIONS:
            raise JsonPatchError(f"operation {index} has unsupported op {op!r}")
        allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
        unknown = sorted(str(key) for key in item if key not in allowed)
        if unknown:
            raise JsonPatchError(f"operation {index} has unexpected members {unknown}")
        if "path" not in item:
            raise JsonPatchError(f"operation {index} is missing 'path'")
        if op in _VALUE_OPERATIONS and "value" not in item:
            raise JsonPatchError(f"operation {index} is missing 'value'")
        try:
            operations.append(PatchOperation(op, item["path"], item.get("value")))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Return a patched deep copy of ``document``; the input is never mutated.

    ``patch`` may hold raw operation objects or :class:`PatchOperation`
    records.  If any operation fails, :class:`JsonPatchError` is raised and no
    change is visible to the caller.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operation objects")
    if all(isinstance(item, PatchOperation) for item in patch):
        operations = tuple(patch)
    else:
        operations = parse_patch(patch)
    result = _copy_json(document, "document")
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    value = _copy_json(operation.value, "value")
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif isinstance(parent, list):
        if operation.op == "add":
            if key == "-":
                parent.append(value)
            else:
                parent.insert(_array_index(parent, key, len(parent)), value)
        else:
            index = _array_index(parent, key, len(parent) - 1)
            if operation.op == "remove":
                del parent[index]
            else:
                parent[index] = value
    else:
        raise JsonPatchError(f"cannot address {key!r} inside a scalar")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            current = current.get(token, _MISSING)
            if current is _MISSING:
                raise JsonPatchError(f"member {token!r} does not exist")
        elif isinstance(current, list):
            current = current[_array_index(current, token, len(current) - 1)]
        else:
            raise JsonPatchError(f"cannot address {token!r} inside a scalar")
    return current


def _array_index(array: list[Any], token: str, maximum: int) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index > maximum:
        raise JsonPatchError(f"array index {index} out of range for length {len(array)}")
    return index


def _copy_json(value: Any, where: str) -> Any:
    """Deep-copy ``value``, rejecting anything that is not plain JSON."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return value
    if isinstance(value, list):
        return [_copy_json(item, where) for item in value]
    if isinstance(value, dict):
        copied = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string key {key!r}")
            copied[key] = _copy_json(item, where)
        return copied
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right
