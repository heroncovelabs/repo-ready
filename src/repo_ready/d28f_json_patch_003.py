"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  The public surface is:

- :class:`PatchOperation`: one validated, frozen patch record.  ``value`` is
  required for ``add``, ``replace`` and ``test`` and forbidden for ``remove``.
- :func:`parse_operation`: build a :class:`PatchOperation` from a mapping with
  the keys ``op``, ``path`` and optionally ``value``; unknown keys are rejected.
- :func:`parse_pointer`: split an RFC 6901 JSON Pointer into reference tokens.
- :func:`json_equal`: strict JSON equality (``True`` is not ``1``).
- :func:`apply_patch`: apply operations in order to a document and return a
  new document.  The input document is never mutated.  If any operation
  fails, :class:`JsonPatchError` is raised and no partial result is returned,
  so the caller's document is unchanged (atomic rollback).

Documents and values are JSON data: ``dict`` with ``str`` keys, ``list``,
``str``, ``int``, finite ``float``, ``bool`` and ``None``.  Other Python
types are rejected with :class:`TypeError`; malformed JSON content such as an
unknown operation, a bad pointer, a missing target or a failed ``test`` raises
:class:`JsonPatchError` (a :class:`ValueError`).  Each error raised while
applying carries the zero-based ``index`` of the failing operation.

Array indices must be canonical decimal integers (no sign, no leading zeros).
``add`` to an array accepts ``-`` to append.  Removing the document root is
rejected, because it has no meaningful JSON result.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "UNSET",
    "JsonPatchError",
    "JsonPatchTestError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_operation",
    "parse_pointer",
]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 256
_OPERATION_KEYS = frozenset({"op", "path", "value"})
_DIGITS = frozenset("0123456789")
_BAD_TILDE = re.compile(r"~(?![01])")


class _Unset:
    """Sentinel type meaning 'no value given'.  Only ``UNSET`` is an instance."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


class JsonPatchError(ValueError):
    """Raised for an invalid patch, pointer, document or value.

    ``index`` is the zero-based position of the failing operation when the
    error happened while applying, otherwise ``None``.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a value that differs."""


@dataclass(frozen=True, eq=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`UNSET` when not given.  A supplied value is copied at
    construction so later changes to the caller's object do not affect it.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(OPERATIONS)}"
            )
        if not isinstance(self.path, str):
            raise TypeError(f"path must be str, not {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not UNSET:
                raise JsonPatchError("remove must not carry a value")
        else:
            if self.value is UNSET:
                raise JsonPatchError(f"{self.op} requires a value")
            object.__setattr__(self, "value", _copy_json(self.value, "value", set(), 0))


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Return the reference tokens of an RFC 6901 pointer.

    ``""`` addresses the whole document and gives ``()``.  Otherwise the
    pointer must start with ``/``; ``~0`` and ``~1`` are the only valid escapes.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be str, not {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE.search(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_operation(record: Mapping[str, Any]) -> PatchOperation:
    """Build a :class:`PatchOperation` from a mapping with ``op``, ``path``, ``value``."""
    if not isinstance(record, Mapping):
        raise TypeError(f"operation must be a mapping, not {type(record).__name__}")
    for key in record:
        if not isinstance(key, str) or key not in _OPERATION_KEYS:
            raise JsonPatchError(f"unknown operation key {key!r}")
    if "op" not in record:
        raise JsonPatchError("operation is missing 'op'")
    if "path" not in record:
        raise JsonPatchError("operation is missing 'path'")
    value = record["value"] if "value" in record else UNSET
    return PatchOperation(op=record["op"], path=record["path"], value=value)


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values strictly: booleans never equal numbers."""
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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
        return left.keys() == right.keys() and all(
            json_equal(left[k], right[k]) for k in left
        )
    raise TypeError("json_equal only accepts JSON values")


def apply_patch(document: Any, operations: list[Any] | tuple[Any, ...]) -> Any:
    """Apply ``operations`` in order and return the patched document.

    ``operations`` is a list or tuple whose items are :class:`PatchOperation`
    objects or mappings accepted by :func:`parse_operation`.  The input is
    never modified.  On any failure the error is raised and no result is
    returned, so the caller's document stays as it was.
    """
    if not isinstance(operations, (list, tuple)):
        raise TypeError(
            f"operations must be a list or tuple, not {type(operations).__name__}"
        )
    ops = [_as_operation(item) for item in operations]
    result = _copy_json(document, "document", set(), 0)
    for index, op in enumerate(ops):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            cls = JsonPatchTestError if isinstance(exc, JsonPatchTestError) else JsonPatchError
            raise cls(f"operation {index} ({op.op} {op.path!r}): {exc}", index=index) from exc
    return result


def _as_operation(item: Any) -> PatchOperation:
    if isinstance(item, PatchOperation):
        return item
    if isinstance(item, Mapping):
        return parse_operation(item)
    raise TypeError(f"operation must be PatchOperation or mapping, not {type(item).__name__}")


def _copy_json(value: Any, where: str, active: set[int], depth: int) -> Any:
    """Validate ``value`` as JSON and return a deep copy of it."""
    if value is None:
        return None
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return float(value)
    if isinstance(value, (list, dict)):
        if depth >= MAX_DEPTH:
            raise JsonPatchError(f"{where} is nested deeper than {MAX_DEPTH} levels")
        if id(value) in active:
            raise JsonPatchError(f"{where} contains a reference cycle")
        active.add(id(value))
        try:
            if isinstance(value, list):
                return [_copy_json(item, where, active, depth + 1) for item in value]
            copied: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{where} has a non-str key of type {type(key).__name__}")
                copied[str(key)] = _copy_json(item, where, active, depth + 1)
            return copied
        finally:
            active.discard(id(value))
    raise TypeError(f"{where} holds a non-JSON value of type {type(value).__name__}")


def _index(token: str, length: int, allow_end: bool) -> int:
    if not token or not set(token) <= _DIGITS:
        raise JsonPatchError(f"array index {token!r} is not a valid index")
    if len(token) > 1 and token[0] == "0":
        raise JsonPatchError(f"array index {token!r} has a leading zero")
    number = int(token)
    limit = length if allow_end else length - 1
    if number > limit:
        raise JsonPatchError(f"array index {number} is out of range")
    return number


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, list):
            current = current[_index(token, len(current), allow_end=False)]
        elif isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        else:
            raise JsonPatchError(f"cannot descend into scalar at {token!r}")
    return current


def _apply_one(document: Any, op: PatchOperation) -> Any:
    tokens = parse_pointer(op.path)
    if op.op == "test":
        actual = _resolve(document, tokens)
        if not json_equal(actual, op.value):
            raise JsonPatchTestError("value does not match the test value")
        return document
    if op.op == "remove" and not tokens:
        raise JsonPatchError("cannot remove the document root")
    if not tokens:
        # add and replace at the root both replace the whole document.
        return _copy_json(op.value, "value", set(), 0)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if op.op == "add":
            parent[key] = _copy_json(op.value, "value", set(), 0)
        elif key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        elif op.op == "replace":
            parent[key] = _copy_json(op.value, "value", set(), 0)
        else:
            del parent[key]
    elif isinstance(parent, list):
        if op.op == "add":
            if key == "-":
                parent.append(_copy_json(op.value, "value", set(), 0))
            else:
                position = _index(key, len(parent), allow_end=True)
                parent.insert(position, _copy_json(op.value, "value", set(), 0))
        else:
            position = _index(key, len(parent), allow_end=False)
            if op.op == "replace":
                parent[position] = _copy_json(op.value, "value", set(), 0)
            else:
                del parent[position]
    else:
        raise JsonPatchError("parent of the target is not an object or array")
    return document
