"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library, deterministic, and atomic:

- :func:`parse_patch` validates a patch document (a sequence of records, each
  a mapping with ``op``, ``path`` and, for ``add``/``replace``/``test``,
  ``value``) and returns a tuple of :class:`PatchOperation`.
- :func:`apply_patch` applies the operations in order to a deep copy of the
  document and returns the patched copy.  The input document is never
  modified.  If any operation fails, :class:`PatchApplyError` is raised and
  the partially patched copy is discarded, so the caller's document is left
  exactly as it was (atomic rollback).

Documents and values must be JSON data: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.  Nesting deeper
than :data:`MAX_DEPTH` is rejected.  ``test`` compares JSON values strictly:
``true`` is not equal to ``1``, and ``1`` equals ``1.0``.

``from``, ``move`` and ``copy`` are outside this subset and are rejected.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplyError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 256

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_POINTER_ESCAPE = re.compile(r"(?:[^~]|~[01])*")
_MAX_INDEX_DIGITS = 18


class JsonPatchError(ValueError):
    """Base class for all JSON Patch errors."""


class InvalidPatchError(JsonPatchError):
    """A patch record, path, or JSON value is malformed."""


class PatchApplyError(JsonPatchError):
    """An operation could not be applied to the document."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` (``None`` is a
    valid JSON value) and must stay ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported operation: {self.op!r}")
        if not isinstance(self.path, str):
            raise InvalidPatchError(f"path must be a str, got {type(self.path).__name__}")
        _tokens(self.path)
        if self.op in _VALUE_OPERATIONS:
            _check_json(self.value, "value")
        elif self.value is not None:
            raise InvalidPatchError("remove operation must not carry a value")


def parse_patch(patch: Sequence[Any]) -> tuple[PatchOperation, ...]:
    """Validate a patch and return its operations in order.

    ``patch`` must be a list or tuple.  Each item must be a :class:`PatchOperation`
    or a mapping whose keys are exactly ``op``, ``path`` and, unless the
    operation is ``remove``, ``value``.
    """
    if not isinstance(patch, (list, tuple)):
        raise InvalidPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            operations.append(record)
            continue
        if not isinstance(record, Mapping):
            raise InvalidPatchError(f"operation {index} must be a mapping, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise InvalidPatchError(f"operation {index} has a non-str key: {key!r}")
        if "op" not in record or "path" not in record:
            raise InvalidPatchError(f"operation {index} must have 'op' and 'path'")
        op = record["op"]
        if not isinstance(op, str) or op not in OPERATIONS:
            raise InvalidPatchError(f"operation {index} has unsupported op: {op!r}")
        allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
        unknown = sorted(set(record) - allowed)
        if unknown:
            raise InvalidPatchError(f"operation {index} has unsupported members: {unknown}")
        if op in _VALUE_OPERATIONS and "value" not in record:
            raise InvalidPatchError(f"operation {index} ({op}) requires 'value'")
        try:
            operations.append(PatchOperation(op, record["path"], record.get("value")))
        except JsonPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    ``patch`` is validated by :func:`parse_patch` first.  The input document is
    not modified.  On any failure :class:`PatchApplyError` is raised and no
    partial result escapes.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except PatchApplyError as exc:
            raise PatchApplyError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values strictly: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if left is None or right is None:
        return left is right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        return (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
            and left == right
        )
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(json_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    return False


# ---------------------------------------------------------------- internals


def _check_json(value: Any, label: str, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{label} nests deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, label, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(f"{label} has a non-str key: {key!r}")
            _check_json(item, label, depth + 1)
        return
    raise InvalidPatchError(f"{label} is not JSON data: {type(value).__name__}")


def _tokens(path: str) -> list[str]:
    if path == "":
        return []
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if not _POINTER_ESCAPE.fullmatch(raw):
            raise InvalidPatchError(f"invalid escape sequence in path token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, container: list[Any], *, append_ok: bool) -> int:
    if append_ok and token == "-":
        return len(container)
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchApplyError(f"array index must be a non-negative integer: {token!r}")
    if len(token) > _MAX_INDEX_DIGITS:
        raise PatchApplyError(f"array index out of range: {token!r}")
    position = int(token)
    limit = len(container) + (1 if append_ok else 0)
    if position >= limit:
        raise PatchApplyError(f"array index {position} out of range for length {len(container)}")
    return position


def _step(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PatchApplyError(f"no member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, container, append_ok=False)]
    raise PatchApplyError(f"cannot descend into {type(container).__name__} with {token!r}")


def _parent_and_key(document: Any, tokens: list[str]) -> tuple[Any, str]:
    parent = document
    for token in tokens[:-1]:
        parent = _step(parent, token)
    return parent, tokens[-1]


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = _tokens(operation.path)
    if not tokens:
        return _apply_root(document, operation)
    parent, key = _parent_and_key(document, tokens)
    op = operation.op
    if op == "test":
        target = _step(parent, key)
        if not json_equal(target, operation.value):
            raise PatchApplyError("test value does not match")
        return document
    if isinstance(parent, dict):
        if op == "add":
            parent[key] = copy.deepcopy(operation.value)
        elif key not in parent:
            raise PatchApplyError(f"no member {key!r}")
        elif op == "replace":
            parent[key] = copy.deepcopy(operation.value)
        else:
            del parent[key]
        return document
    if isinstance(parent, list):
        if op == "add":
            position = _index(key, parent, append_ok=True)
            parent.insert(position, copy.deepcopy(operation.value))
            return document
        position = _index(key, parent, append_ok=False)
        if op == "replace":
            parent[position] = copy.deepcopy(operation.value)
        else:
            del parent[position]
        return document
    raise PatchApplyError(f"cannot modify inside {type(parent).__name__}")


def _apply_root(document: Any, operation: PatchOperation) -> Any:
    if operation.op == "test":
        if not json_equal(document, operation.value):
            raise PatchApplyError("test value does not match")
        return document
    if operation.op == "remove":
        raise PatchApplyError("the whole document cannot be removed")
    return copy.deepcopy(operation.value)
