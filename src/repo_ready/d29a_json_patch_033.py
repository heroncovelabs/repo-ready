"""RFC 6902 JSON Patch subset (variant d29a-033): ``add``, ``remove``,
``replace`` and ``test`` operations addressed with RFC 6901 JSON Pointers.

``apply_patch`` never mutates its inputs.  The patch is validated completely
before anything is applied, and the operations run against a private deep copy
of the document.  If any operation fails, the copy is discarded and the caller
gets a :class:`JsonPatchError`; the original document is therefore unchanged
(atomic rollback).

Documents and values must be JSON data: ``dict`` with ``str`` keys, ``list``,
``str``, ``int`` (not ``bool``), finite ``float``, ``bool`` and ``None``.
Nesting deeper than :data:`MAX_DEPTH` is rejected, which also rejects cycles.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Final, Sequence

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestFailed",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

MAX_DEPTH: Final[int] = 128
OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})

_ARRAY_INDEX_DIGITS = frozenset("0123456789")


class JsonPatchError(ValueError):
    """Raised for invalid patches, invalid pointers, invalid values and failed operations."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


class _Missing:
    """Sentinel type for an absent ``value`` member (``None`` is a valid JSON value)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()
_MAX_INDEX_DIGITS: Final[int] = 18


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and is always present for
    ``add``, ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported operation: {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError(f"path must be a string, got {type(self.path).__name__}")
        parse_pointer(self.path)
        needs_value = self.op != "remove"
        has_value = self.value is not MISSING
        if needs_value and not has_value:
            raise JsonPatchError(f"{self.op!r} operation requires a 'value'")
        if not needs_value and has_value:
            raise JsonPatchError("'remove' operation must not have a 'value'")
        if has_value:
            validate_json_value(self.value)


def validate_json_value(value: Any, *, _depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is plain JSON data.

    Recursion is bounded by :data:`MAX_DEPTH`, so cyclic structures are
    rejected rather than looping forever.
    """
    if _depth > MAX_DEPTH:
        raise JsonPatchError(f"JSON value nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError("non-finite float is not valid JSON")
        return
    if isinstance(value, list):
        for item in value:
            validate_json_value(item, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object keys must be strings, got {type(key).__name__}")
            validate_json_value(item, _depth=_depth + 1)
        return
    raise JsonPatchError(f"unsupported value type: {type(value).__name__}")


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.  Otherwise the
    pointer must start with ``/``, and ``~`` may only be followed by ``0``
    (``~``) or ``1`` (``/``).
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        token = _unescape(raw, pointer)
        tokens.append(token)
    return tuple(tokens)


def _unescape(raw: str, pointer: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "~":
            nxt = raw[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape '~' in pointer {pointer!r}")
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch document (a list of operation objects).

    Every member of every operation is checked before any operation is
    returned.  Unknown members are rejected.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(record, dict):
            raise JsonPatchError(f"{where} must be an object, got {type(record).__name__}")
        for key in record:
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string member name")
        allowed = {"op", "path", "value"}
        unknown = sorted(k for k in record if k not in allowed)
        if unknown:
            raise JsonPatchError(f"{where} has unsupported members: {', '.join(unknown)}")
        if "op" not in record:
            raise JsonPatchError(f"{where} is missing 'op'")
        if "path" not in record:
            raise JsonPatchError(f"{where} is missing 'path'")
        op = record["op"]
        path = record["path"]
        if not isinstance(op, str):
            raise JsonPatchError(f"{where} 'op' must be a string, got {type(op).__name__}")
        if op not in OPERATIONS:
            raise JsonPatchError(f"{where} has unsupported operation: {op!r}")
        if not isinstance(path, str):
            raise JsonPatchError(f"{where} 'path' must be a string, got {type(path).__name__}")
        value = record["value"] if "value" in record else MISSING
        try:
            operations.append(PatchOperation(op=op, path=path, value=value))
        except JsonPatchError as exc:
            raise JsonPatchError(f"{where}: {exc}") from None
    return tuple(operations)


def json_equal(left: Any, right: Any) -> bool:
    """Strict JSON equality: ``true`` is not ``1``, ``1`` equals ``1.0``, and
    objects compare by key set and values regardless of key order."""
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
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
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply a JSON Patch and return the new document.

    The input ``document`` and ``patch`` are not modified.  On any failure a
    :class:`JsonPatchError` (or :class:`JsonPatchTestFailed`) is raised and no
    partial result is returned.
    """
    validate_json_value(document)
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for position, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {position} ({operation.op} {operation.path!r}): {exc}") from None
    return working


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        target = _resolve(document, tokens)
        if not json_equal(target, operation.value):
            raise JsonPatchTestFailed("value does not match")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return copy.deepcopy(operation.value)
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value))
    elif operation.op == "replace":
        _replace(parent, key, copy.deepcopy(operation.value))
    else:
        _remove(parent, key)
    return document


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: missing key {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_existing_index(current, token)]
        else:
            raise JsonPatchError(f"path not found: cannot descend into {type(current).__name__}")
    return current


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("'-' index is not valid here")
    if not token or any(ch not in _ARRAY_INDEX_DIGITS for ch in token):
        raise JsonPatchError(f"invalid array index {token!r}")
    if len(token) > 1 and token[0] == "0":
        raise JsonPatchError(f"array index has a leading zero: {token!r}")
    if len(token) > _MAX_INDEX_DIGITS:
        raise JsonPatchError(f"array index out of range for length {length}")
    index = int(token)
    upper = length if allow_end else length - 1
    if index > upper:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _existing_index(array: list[Any], token: str) -> int:
    return _array_index(token, len(array), allow_end=False)


def _add(parent: Any, key: str, value: Any) -> None:
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into {type(parent).__name__}")


def _replace(parent: Any, key: str, value: Any) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"cannot replace missing key {key!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_existing_index(parent, key)] = value
    else:
        raise JsonPatchError(f"cannot replace inside {type(parent).__name__}")


def _remove(parent: Any, key: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"cannot remove missing key {key!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_existing_index(parent, key)]
    else:
        raise JsonPatchError(f"cannot remove from {type(parent).__name__}")
