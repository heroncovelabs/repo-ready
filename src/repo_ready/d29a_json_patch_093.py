"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers.  ``apply_patch`` never mutates its inputs:
operations are applied to a private copy of the document, so a failing
operation leaves the caller's document untouched (atomic rollback).  Records
are validated strictly before any work is done, and dictionary member order is
preserved, so identical inputs always produce identical output.

Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ADD",
    "MAX_DEPTH",
    "OPERATIONS",
    "REMOVE",
    "REPLACE",
    "TEST",
    "JsonPatchError",
    "InvalidPatchError",
    "PatchPathError",
    "PatchTestFailed",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_operations",
    "validate_json_value",
]

ADD = "add"
REMOVE = "remove"
REPLACE = "replace"
TEST = "test"
OPERATIONS = frozenset({ADD, REMOVE, REPLACE, TEST})

#: Maximum nesting depth accepted for JSON values.
MAX_DEPTH = 512

_NO_VALUE: Any = object()
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"(?:[^~]|~[01])*")
_MAX_INDEX_DIGITS = 18
_RECORD_KEYS = frozenset({"op", "path"})
_VALUE_OPS = frozenset({ADD, REPLACE, TEST})


class JsonPatchError(Exception):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError, ValueError):
    """An argument, record, value or pointer is malformed or unsupported."""


class PatchPathError(JsonPatchError):
    """A pointer does not resolve against the document being patched."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    absent for ``remove``.  Validation happens on construction.
    """

    op: str
    path: str
    value: Any = _NO_VALUE

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op: {self.op!r}")
        _parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _NO_VALUE:
                raise InvalidPatchError(f"op {self.op!r} requires a value")
            validate_json_value(self.value)
        elif self.value is not _NO_VALUE:
            raise InvalidPatchError("op 'remove' must not carry a value")


def validate_json_value(value: Any) -> None:
    """Raise ``InvalidPatchError`` unless *value* is a JSON-compatible tree.

    Accepted: ``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list``
    and ``dict`` with ``str`` keys.  Cycles and nesting deeper than
    :data:`MAX_DEPTH` are rejected.
    """
    _validate(value, 0, set())


def _validate(value: Any, depth: int, active: set[int]) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"JSON value nested deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError("non-finite float is not valid JSON")
        return
    if isinstance(value, (list, dict)):
        if id(value) in active:
            raise InvalidPatchError("cyclic structure is not valid JSON")
        active.add(id(value))
        try:
            if isinstance(value, list):
                for item in value:
                    _validate(item, depth + 1, active)
            else:
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise InvalidPatchError(
                            f"object keys must be str, got {type(key).__name__}"
                        )
                    _validate(item, depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise InvalidPatchError(f"unsupported JSON value type: {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    """Copy an already validated JSON tree (containers are rebuilt)."""
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json(item) for key, item in value.items()}
    return value


def json_equal(left: Any, right: Any) -> bool:
    """JSON equality: ``bool`` never equals a number, ``1 == 1.0`` does hold."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[key], right[key]) for key in left)
    return False


def _parse_pointer(path: Any) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 pointer."""
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be str, got {type(path).__name__}")
    if path == "":
        return []
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = path[1:].split("/")
    result = []
    for token in tokens:
        if not _ESCAPE_RE.fullmatch(token):
            raise InvalidPatchError(f"invalid escape in path token: {token!r}")
        result.append(token.replace("~1", "/").replace("~0", "~"))
    return result


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate an array index token against *length*; return it as int."""
    if not _INDEX_RE.fullmatch(token):
        raise PatchPathError(f"invalid array index: {token!r}")
    if len(token) > _MAX_INDEX_DIGITS:
        raise PatchPathError(f"array index out of range: {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchPathError(f"array index out of range: {token!r}")
    return index


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    """Walk *tokens* from *document* and return the referenced node."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchPathError(f"member not found: {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(token, len(node), allow_end=False)]
        else:
            raise PatchPathError(f"cannot descend into scalar at {token!r}")
    return node


def _apply_one(document: Any, op: PatchOperation) -> Any:
    """Apply *op* to *document* (a private copy) and return the new root."""
    tokens = _parse_pointer(op.path)
    if not tokens:
        if op.op == REMOVE:
            raise InvalidPatchError("cannot remove the whole document")
        if op.op == TEST:
            if not json_equal(document, op.value):
                raise PatchTestFailed("test failed at document root")
            return document
        return _copy_json(op.value)

    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]

    if isinstance(parent, dict):
        present = last in parent
        if op.op == ADD:
            parent[last] = _copy_json(op.value)
        elif not present:
            raise PatchPathError(f"member not found: {last!r}")
        elif op.op == REMOVE:
            del parent[last]
        elif op.op == REPLACE:
            parent[last] = _copy_json(op.value)
        elif not json_equal(parent[last], op.value):
            raise PatchTestFailed(f"test failed at {op.path!r}")
        return document

    if isinstance(parent, list):
        if op.op == ADD:
            if last == "-":
                parent.append(_copy_json(op.value))
            else:
                index = _array_index(last, len(parent), allow_end=True)
                parent.insert(index, _copy_json(op.value))
            return document
        index = _array_index(last, len(parent), allow_end=False)
        if op.op == REMOVE:
            del parent[index]
        elif op.op == REPLACE:
            parent[index] = _copy_json(op.value)
        elif not json_equal(parent[index], op.value):
            raise PatchTestFailed(f"test failed at {op.path!r}")
        return document

    raise PatchPathError(f"cannot modify scalar parent of {op.path!r}")


def parse_operations(records: Any) -> list[PatchOperation]:
    """Convert a sequence of ``PatchOperation`` or record mappings to operations.

    A record mapping must have exactly the keys ``op`` and ``path``, plus
    ``value`` for ``add``, ``replace`` and ``test``.  Anything else (including
    the RFC ``from`` member, which this subset does not support) is rejected.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise InvalidPatchError("operations must be a list or tuple")
    result: list[PatchOperation] = []
    for index, record in enumerate(records):
        if isinstance(record, PatchOperation):
            result.append(record)
            continue
        if not isinstance(record, Mapping):
            raise InvalidPatchError(
                f"operation {index} must be a PatchOperation or mapping"
            )
        if not all(isinstance(key, str) for key in record):
            raise InvalidPatchError(f"operation {index} has non-str keys")
        keys = set(record)
        op = record.get("op")
        if not isinstance(op, str) or op not in OPERATIONS:
            raise InvalidPatchError(f"operation {index} has unsupported op: {op!r}")
        expected = _RECORD_KEYS | ({"value"} if op in _VALUE_OPS else set())
        if keys != expected:
            extra = sorted(keys - expected)
            missing = sorted(expected - keys)
            raise InvalidPatchError(
                f"operation {index} ({op}) keys invalid: missing={missing} extra={extra}"
            )
        result.append(
            PatchOperation(op, record["path"], record.get("value", _NO_VALUE))
        )
    return result


def apply_patch(document: Any, operations: Any) -> Any:
    """Apply *operations* in order and return the patched document.

    The input *document* and the operation values are never mutated.  All
    records are validated before application; if any operation fails, a
    ``JsonPatchError`` is raised and no partial result is returned.
    """
    validate_json_value(document)
    ops = parse_operations(operations)
    working = _copy_json(document)
    for op in ops:
        working = _apply_one(working, op)
    return working
