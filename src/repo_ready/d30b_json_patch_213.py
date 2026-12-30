"""Apply a subset of RFC 6902 JSON Patch (variant d30b-213).

``apply_patch(document, patch)`` applies the ``add``, ``remove``, ``replace``
and ``test`` operations to a JSON-compatible document and returns the patched
result.  It is pure, offline and standard-library only.

Atomicity
---------
Operations run in order against a private deep copy of ``document``.  If any
operation fails, :class:`JsonPatchError` is raised and nothing is returned, so
the caller's document is never left half-patched (it is never mutated at all).
Values supplied by the patch are copied as well, so the result never aliases
the patch.

Validation
----------
Validation is strict and every failure raises :class:`JsonPatchError` (a
``ValueError``):

* ``patch`` is a list or tuple of records; an empty patch returns a copy of
  the document.  A record is a mapping or a :class:`PatchOperation`.
* A mapping record needs a string ``op`` (one of ``add``, ``remove``,
  ``replace``, ``test``) and a string ``path``.  ``add``, ``replace`` and
  ``test`` also need ``value``; ``remove`` must not carry one.  Any other
  member (including ``from``) is refused rather than silently ignored.
* ``path`` is an RFC 6901 JSON Pointer: ``""`` names the whole document,
  otherwise it starts with ``/``.  ``~`` must be followed by ``0`` or ``1``.
* JSON values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
  lists and dicts with string keys, nested arbitrarily.  NaN, infinities,
  tuples, sets and non-string keys are refused, in both the document and the
  patch values.
* Array indices are ``0`` or a decimal without leading zeros (ASCII digits
  only).  ``add`` accepts an index up to the array length, or ``-`` to
  append; the other operations need an existing element.  Removing the whole
  document (``remove`` at ``""``) is refused.

``test`` compares JSON values: numbers compare by value (``1 == 1.0``), but
booleans never equal numbers, and objects compare regardless of key order.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

__all__ = [
    "MISSING",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS: Final = frozenset({"add", "remove", "replace", "test"})
_VALUE_OPERATIONS: Final = frozenset({"add", "replace", "test"})
_TOKEN_RE: Final = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")


class _Missing:
    """Marker type for an operation without a ``value`` member."""

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final = _Missing()


class JsonPatchError(ValueError):
    """A patch is malformed or one of its operations cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation."""

    op: str
    path: str
    value: Any = field(default=MISSING)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError(f"path must be a string, got {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPERATIONS:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op!r} requires a value")
            _validate_json(self.value, "value")
        elif self.value is not MISSING:
            raise JsonPatchError("'remove' does not take a value")
        if self.op == "remove" and self.path == "":
            raise JsonPatchError("cannot remove the whole document")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if not _TOKEN_RE.fullmatch(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        try:
            operations.append(_parse_record(record))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Return ``document`` with ``patch`` applied; ``document`` is not modified."""
    _validate_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_record(record: Mapping[str, Any] | PatchOperation) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise JsonPatchError(f"operation must be a mapping, got {type(record).__name__}")
    unknown = sorted(str(key) for key in record if key not in ("op", "path", "value"))
    if unknown:
        raise JsonPatchError(f"unknown member(s): {', '.join(unknown)}")
    for key in ("op", "path"):
        if key not in record:
            raise JsonPatchError(f"missing {key!r}")
    return PatchOperation(record["op"], record["path"], record.get("value", MISSING))


def _validate_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string key {key!r}")
            _validate_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if not tokens:
        if operation.op == "test":
            _check_equal(document, operation)
            return document
        return copy.deepcopy(operation.value)
    parent = _resolve(document, tokens[:-1], operation.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and last not in parent:
            raise JsonPatchError(f"path {operation.path!r} does not exist")
        if operation.op == "remove":
            del parent[last]
        elif operation.op == "test":
            _check_equal(parent[last], operation)
        else:
            parent[last] = copy.deepcopy(operation.value)
        return document
    if isinstance(parent, list):
        if operation.op == "add" and last == "-":
            parent.append(copy.deepcopy(operation.value))
            return document
        position = _array_index(last, operation.path)
        limit = len(parent) if operation.op == "add" else len(parent) - 1
        if position > limit:
            raise JsonPatchError(f"index {position} out of range in {operation.path!r}")
        if operation.op == "add":
            parent.insert(position, copy.deepcopy(operation.value))
        elif operation.op == "remove":
            del parent[position]
        elif operation.op == "replace":
            parent[position] = copy.deepcopy(operation.value)
        else:
            _check_equal(parent[position], operation)
        return document
    raise JsonPatchError(f"path {operation.path!r} does not name a container member")


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            position = _array_index(token, path)
            if position >= len(target):
                raise JsonPatchError(f"index {position} out of range in {path!r}")
            target = target[position]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return target


def _array_index(token: str, path: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    return int(token)


def _check_equal(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
