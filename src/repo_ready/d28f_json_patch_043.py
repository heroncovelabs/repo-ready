"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  Paths are RFC 6901 JSON Pointers.  The public API is:

- :class:`PatchOperation`: a frozen, validated operation record.  ``value`` is
  required for ``add``, ``replace`` and ``test`` and must be absent for
  ``remove``.
- :func:`parse_operation` and :func:`parse_patch`: build operations from
  mappings such as decoded JSON, validating every key and value.
- :func:`apply_patch`: apply operations in order to a document and return the
  patched document.  The input document is never modified.  The patch works on
  a private copy, so a failure at any operation raises and leaves the caller's
  document untouched (atomic rollback).

Values are restricted to JSON data: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys, nested no deeper
than :data:`MAX_DEPTH`.

Errors
------
- Wrong Python types of arguments raise :class:`TypeError`.
- Malformed content (unknown operation, bad pointer, missing or extra record
  members, non-JSON values, failed ``test``, missing targets, bad indexes)
  raises :class:`JsonPatchError`, a :class:`ValueError` subclass.  A failed
  ``test`` raises its subclass :class:`JsonPatchTestError`.  Errors raised
  while applying carry the zero-based ``index`` of the failing operation.

Ordering is deterministic: operations run in the order given, object members
keep their insertion order, and array insertion positions are explicit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "UNSET",
    "JsonPatchError",
    "JsonPatchTestError",
    "PatchOperation",
    "apply_patch",
    "parse_operation",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH = 100
OPERATIONS = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_RECORD_KEYS = frozenset({"op", "path", "value"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_VALID_ESCAPES = re.compile(r"(?:[^~]|~[01])*")


class _Unset:
    """Sentinel type for an omitted ``value`` member."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


class JsonPatchError(ValueError):
    """Malformed patch content or a patch that cannot be applied."""

    def __init__(self, message: str, *, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPatchTestError(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`UNSET` when omitted.  Non-``UNSET`` values are copied
    on construction so later changes to the caller's object cannot alter the
    operation.
    """

    op: str
    path: str
    value: Any = field(default=UNSET)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported operation {self.op!r}")
        if not isinstance(self.path, str):
            raise TypeError(f"path must be str, not {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is UNSET:
                raise JsonPatchError(f"{self.op!r} requires a value")
            _validate_json(self.value, "value")
            object.__setattr__(self, "value", _copy_json(self.value))
        elif self.value is not UNSET:
            raise JsonPatchError("'remove' must not have a value")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be str, not {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _VALID_ESCAPES.fullmatch(raw):
            raise JsonPatchError(f"invalid escape in pointer token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_operation(record: Mapping[str, Any]) -> PatchOperation:
    """Build a :class:`PatchOperation` from a mapping with ``op``, ``path``
    and, where applicable, ``value`` members.  Unknown members are rejected."""
    if not isinstance(record, Mapping):
        raise TypeError(f"operation must be a mapping, not {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise TypeError(f"operation member names must be str, not {type(key).__name__}")
    unknown = sorted(set(record) - _RECORD_KEYS)
    if unknown:
        raise JsonPatchError(f"unknown operation members: {', '.join(unknown)}")
    for key in ("op", "path"):
        if key not in record:
            raise JsonPatchError(f"operation is missing {key!r}")
    value = record["value"] if "value" in record else UNSET
    return PatchOperation(record["op"], record["path"], value)


def parse_patch(patch: list[Any] | tuple[Any, ...]) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch document (a list of operation records)."""
    if not isinstance(patch, (list, tuple)):
        raise TypeError(f"patch must be a list, not {type(patch).__name__}")
    operations = []
    for index, item in enumerate(patch):
        try:
            if isinstance(item, PatchOperation):
                operations.append(item)
            else:
                operations.append(parse_operation(item))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index=index) from exc
    return tuple(operations)


def apply_patch(document: Any, patch: list[Any] | tuple[Any, ...]) -> Any:
    """Apply ``patch`` to ``document`` and return the new document.

    ``patch`` is a list or tuple whose items are :class:`PatchOperation`
    instances or operation mappings.  The whole patch is validated before any
    operation runs.  Operations then run in order on a private copy; if any of
    them fails, :class:`JsonPatchError` is raised and ``document`` is left
    unchanged.
    """
    _validate_json(document, "document")
    operations = parse_patch(patch)
    working = _copy_json(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(str(exc), index=index) from exc
    return working


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        found = _get(document, tokens, operation.path)
        if not _json_equal(found, operation.value):
            raise JsonPatchTestError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return _copy_json(operation.value)
    parent = _get(document, tokens[:-1], operation.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[last] = _copy_json(operation.value)
        else:
            if last not in parent:
                raise JsonPatchError(f"no member {last!r} at {operation.path!r}")
            if operation.op == "remove":
                del parent[last]
            else:
                parent[last] = _copy_json(operation.value)
        return document
    if isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if last == "-" else _index(last, operation.path, len(parent))
            parent.insert(position, _copy_json(operation.value))
        else:
            position = _index(last, operation.path, len(parent) - 1)
            if operation.op == "remove":
                del parent[position]
            else:
                parent[position] = _copy_json(operation.value)
        return document
    raise JsonPatchError(f"cannot address {operation.path!r}: parent is a scalar")


def _get(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"no member {token!r} at {path!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, path, len(current) - 1)]
        else:
            raise JsonPatchError(f"cannot descend into scalar at {path!r}")
    return current


def _index(token: str, path: str, last_valid: int) -> int:
    """Return the array index ``token`` if it lies in ``0..last_valid``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} at {path!r}")
    position = int(token)
    if position > last_valid:
        raise JsonPatchError(f"array index {position} out of range at {path!r}")
    return position


def _validate_json(value: Any, where: str, depth: int = 0) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if depth >= MAX_DEPTH:
        raise JsonPatchError(f"{where} is nested deeper than {MAX_DEPTH}")
    if isinstance(value, list):
        for item in value:
            _validate_json(item, where, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} object keys must be str, not {type(key).__name__}")
            _validate_json(item, where, depth + 1)
        return
    raise TypeError(f"{where} holds a non-JSON value of type {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    """Copy a value already checked by :func:`_validate_json`."""
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json(item) for key, item in value.items()}
    return value


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values: booleans never equal numbers."""
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return False
