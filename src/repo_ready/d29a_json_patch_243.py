"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Patches are validated completely before any operation runs.  Operations are
applied in order to a deep copy of the document, so the caller's document is
never mutated and a failure at any step leaves nothing changed (atomic
rollback).  Errors name the failing operation index.

Pointers follow RFC 6901: ``""`` addresses the whole document, ``~0`` and
``~1`` escape ``~`` and ``/``, and array indices must be decimal without
leading zeros.  ``-`` is accepted only as the index of an ``add``.

Only the Python standard library is used; results are deterministic.
"""

import copy
import re
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "SUPPORTED_OPS",
    "InvalidPatchError",
    "JsonPatchError",
    "Operation",
    "PatchApplyError",
    "PatchTestError",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")

_VALUE_OPS: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_BAD_TILDE: Final = re.compile(r"~(?![01])")


class JsonPatchError(Exception):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError, ValueError):
    """The patch document or a JSON Pointer is malformed."""


class PatchApplyError(JsonPatchError):
    """An operation cannot be applied to the document."""


class PatchTestError(PatchApplyError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class Operation:
    """One validated patch operation.  ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise InvalidPatchError(f"path must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"path {pointer!r} must be empty or start with '/'")
    if _BAD_TILDE.search(pointer):
        raise InvalidPatchError(f"path {pointer!r} has an invalid '~' escape")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/"))


def _check_json(value: Any, where: str) -> None:
    """Reject anything that is not a JSON value (finite numbers, str keys)."""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise InvalidPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(f"{where} has a non-string object key")
            _check_json(item, where)
        return
    raise InvalidPatchError(f"{where} holds a non-JSON value of type {type(value).__name__}")


def _parse_record(index: int, record: Any) -> Operation:
    if not isinstance(record, dict):
        raise InvalidPatchError(f"operation {index} must be an object")
    op = record.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise InvalidPatchError(f"operation {index} has unsupported 'op' {op!r}")
    if "path" not in record:
        raise InvalidPatchError(f"operation {index} is missing 'path'")
    path = record["path"]
    try:
        parse_pointer(path)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"operation {index}: {exc}") from exc

    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise InvalidPatchError(f"operation {index} has unexpected members {unknown}")
    if op in _VALUE_OPS:
        if "value" not in record:
            raise InvalidPatchError(f"operation {index} ({op}) is missing 'value'")
        _check_json(record["value"], f"operation {index} value")
        return Operation(op, path, copy.deepcopy(record["value"]))
    return Operation(op, path)


def parse_patch(patch: Any) -> tuple[Operation, ...]:
    """Validate a raw patch (a list of operation objects) into operations."""
    if not isinstance(patch, (list, tuple)):
        raise InvalidPatchError(f"patch must be a list, got {type(patch).__name__}")
    return tuple(_parse_record(index, record) for index, record in enumerate(patch))


def _list_index(token: str, length: int, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise PatchApplyError("'-' is only valid as an add index")
    if not (token.isascii() and token.isdigit()) or (token != "0" and token.startswith("0")):
        raise PatchApplyError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchApplyError(f"array index {index} is out of range for length {length}")
    return index


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality: ``true`` never equals ``1`` and ``1`` equals ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, list):
        return (
            isinstance(right, list)
            and len(left) == len(right)
            and all(_json_equal(a, b) for a, b in zip(left, right))
        )
    return type(left) is type(right) and left == right


def _apply_one(document: Any, operation: Operation) -> Any:
    """Apply one operation to ``document`` (mutated in place); return the new root."""
    op, value = operation.op, operation.value
    tokens = parse_pointer(operation.path)

    if not tokens:
        if op == "remove":
            raise PatchApplyError("cannot remove the whole document")
        if op == "test":
            if not _json_equal(document, value):
                raise PatchTestError("test failed at the document root")
            return document
        return copy.deepcopy(value)

    parent: Any = document
    for token in tokens[:-1]:
        if isinstance(parent, dict):
            if token not in parent:
                raise PatchApplyError(f"path segment {token!r} does not exist")
            parent = parent[token]
        elif isinstance(parent, list):
            parent = parent[_list_index(token, len(parent), allow_end=False)]
        else:
            raise PatchApplyError(f"cannot descend into {type(parent).__name__} at {token!r}")

    key = tokens[-1]
    if isinstance(parent, dict):
        if op == "add":
            parent[key] = copy.deepcopy(value)
        elif key not in parent:
            if op == "test":
                raise PatchTestError(f"test failed: {key!r} does not exist")
            raise PatchApplyError(f"member {key!r} does not exist")
        elif op == "test":
            if not _json_equal(parent[key], value):
                raise PatchTestError(f"test failed at {operation.path!r}")
        elif op == "replace":
            parent[key] = copy.deepcopy(value)
        else:
            del parent[key]
    elif isinstance(parent, list):
        if op == "add":
            index = _list_index(key, len(parent), allow_end=True)
            parent.insert(index, copy.deepcopy(value))
        else:
            index = _list_index(key, len(parent), allow_end=False)
            if op == "test":
                if not _json_equal(parent[index], value):
                    raise PatchTestError(f"test failed at {operation.path!r}")
            elif op == "replace":
                parent[index] = copy.deepcopy(value)
            else:
                del parent[index]
    else:
        raise PatchApplyError(f"cannot address {key!r} inside {type(parent).__name__}")
    return document


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a new document with ``patch`` applied; ``document`` is never mutated.

    The whole patch is validated first.  Operations then run in order on a deep
    copy, so any failure raises with the failing operation index and the
    caller's document is left exactly as it was.
    """
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except PatchApplyError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
