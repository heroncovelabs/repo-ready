"""RFC 6902 JSON Patch subset (variant d28f-073): ``add``, ``remove``, ``replace``, ``test``.

``apply_patch`` never modifies its inputs.  It works on a deep copy of the
document and returns the patched copy, so a failure at any step leaves the
caller's document untouched (atomic rollback).

Paths are RFC 6901 JSON Pointers.  Operations are applied strictly in order,
and every container is traversed by key or index, so identical input always
gives identical output.

Only the standard library is used.  Invalid input of any kind raises
:class:`JsonPatchError` (a ``ValueError``); a failed ``test`` operation raises
its subclass :class:`JsonPatchTestFailed`.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

__all__ = [
    "MAX_DEPTH",
    "MISSING",
    "PatchOperation",
    "JsonPatchError",
    "JsonPatchTestFailed",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

#: Maximum nesting depth of JSON containers.  Also stops cyclic structures.
MAX_DEPTH = 100

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS: frozenset[str] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: frozenset[str] = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_MAX_INDEX_DIGITS = 20


class JsonPatchError(ValueError):
    """Raised for malformed patches, pointers, values or documents, and for failed operations."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation finds a value that is not equal to the expected one."""


class _Missing:
    """Sentinel type meaning "no value given"; ``None`` is a legal JSON value."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __copy__(self) -> _Missing:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _Missing:
        return self


MISSING: Any = _Missing()


def _check_text(text: object, what: str) -> str:
    if type(text) is not str:
        raise JsonPatchError(f"{what} must be a str, not {type(text).__name__}")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise JsonPatchError(f"{what} is not valid Unicode text: {exc}") from None
    return text


def validate_json_value(value: object, *, _depth: int = 0) -> None:
    """Check that ``value`` is a plain JSON value; raise :class:`JsonPatchError` otherwise.

    Accepted: ``None``, ``bool``, ``int`` (any size), finite ``float``, ``str``,
    ``list`` and ``dict`` with ``str`` keys.  Subclasses, tuples, sets, NaN and
    infinities are rejected.  Nesting deeper than :data:`MAX_DEPTH` (which also
    catches cycles) is rejected.
    """
    if _depth > MAX_DEPTH:
        raise JsonPatchError(f"JSON value nested deeper than {MAX_DEPTH} levels")
    kind = type(value)
    if value is None or kind is bool or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise JsonPatchError("JSON numbers must be finite")
        return
    if kind is str:
        _check_text(value, "string value")
        return
    if kind is list:
        for item in value:
            validate_json_value(item, _depth=_depth + 1)
        return
    if kind is dict:
        for key, item in value.items():
            _check_text(key, "object key")
            validate_json_value(item, _depth=_depth + 1)
        return
    raise JsonPatchError(f"not a JSON value: {kind.__name__}")


def json_equal(left: Any, right: Any) -> bool:
    """Structural equality for JSON values, as used by the ``test`` operation.

    ``bool`` never equals a number (``True != 1``).  Integers and floats compare
    by numeric value.  Objects compare by key set and values; arrays by order.
    """
    if type(left) is bool or type(right) is bool:
        return type(left) is bool and type(right) is bool and left == right
    if left is None or right is None:
        return left is right
    if type(left) is str or type(right) is str:
        return type(left) is str and type(right) is str and left == right
    if type(left) in (int, float) or type(right) in (int, float):
        return (
            type(left) in (int, float)
            and type(right) in (int, float)
            and left == right
        )
    if type(left) is list or type(right) is list:
        if type(left) is not list or type(right) is not list or len(left) != len(right):
            return False
        return all(json_equal(a, b) for a, b in zip(left, right))
    if type(left) is dict or type(right) is dict:
        if type(left) is not dict or type(right) is not dict or left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def parse_pointer(path: object) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and gives ``()``.  Otherwise the pointer
    must start with ``/``; ``~`` may only appear as ``~0`` or ``~1``.
    """
    _check_text(path, "path")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"JSON pointer must be empty or start with '/': {path!r}")
    tokens: list[str] = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid '~' escape in JSON pointer {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    absent (left as :data:`MISSING`) for ``remove``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {SUPPORTED_OPS}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op!r} operation requires a 'value'")
            validate_json_value(self.value)
        elif self.value is not MISSING:
            raise JsonPatchError("'remove' operation must not have a 'value'")


def _parse_record(record: object, position: int) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if type(record) is not dict:
        raise JsonPatchError(f"patch operation {position} must be a dict")
    for key in record:
        if type(key) is not str or key not in _RECORD_KEYS:
            raise JsonPatchError(f"patch operation {position} has unknown member {key!r}")
    if "op" not in record or "path" not in record:
        raise JsonPatchError(f"patch operation {position} needs 'op' and 'path'")
    value = record["value"] if "value" in record else MISSING
    try:
        return PatchOperation(op=record["op"], path=record["path"], value=value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"patch operation {position}: {exc}") from None


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a patch document (a list of operation dicts or :class:`PatchOperation`).

    Each dict may contain only ``op``, ``path`` and, where the op needs one,
    ``value``.  Returns the operations in their given order.
    """
    if type(patch) is not list and type(patch) is not tuple:
        raise JsonPatchError(f"patch must be a list, not {type(patch).__name__}")
    return tuple(_parse_record(rec, i) for i, rec in enumerate(patch))


def _fail(path: str, reason: str) -> JsonPatchError:
    return JsonPatchError(f"{reason} at path {path!r}")


def _existing_index(token: str, array: list[Any], path: str) -> int:
    if not _INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise _fail(path, f"invalid array index {token!r}")
    index = int(token)
    if index >= len(array):
        raise _fail(path, f"array index {index} out of range")
    return index


def _resolve(document: Any, tokens: Iterable[str], path: str) -> Any:
    current = document
    for token in tokens:
        if type(current) is dict:
            if token not in current:
                raise _fail(path, f"member {token!r} not found")
            current = current[token]
        elif type(current) is list:
            current = current[_existing_index(token, current, path)]
        else:
            raise _fail(path, "cannot traverse into a scalar value")
    return current


def _apply_one(document: Any, op: PatchOperation) -> Any:
    tokens = parse_pointer(op.path)

    if op.op == "test":
        target = _resolve(document, tokens, op.path)
        if not json_equal(target, op.value):
            raise JsonPatchTestFailed(f"test failed at path {op.path!r}")
        return document

    if not tokens:
        if op.op == "remove":
            raise _fail(op.path, "cannot remove the whole document")
        return copy.deepcopy(op.value)

    parent = _resolve(document, tokens[:-1], op.path)
    key = tokens[-1]

    if type(parent) is dict:
        if op.op == "remove":
            if key not in parent:
                raise _fail(op.path, f"member {key!r} not found")
            del parent[key]
        elif op.op == "replace":
            if key not in parent:
                raise _fail(op.path, f"member {key!r} not found")
            parent[key] = copy.deepcopy(op.value)
        else:  # add: creates or replaces the member
            parent[key] = copy.deepcopy(op.value)
        return document

    if type(parent) is list:
        if op.op == "add":
            if key == "-":
                index = len(parent)
            else:
                if not _INDEX_RE.fullmatch(key) or len(key) > _MAX_INDEX_DIGITS:
                    raise _fail(op.path, f"invalid array index {key!r}")
                index = int(key)
                if index > len(parent):
                    raise _fail(op.path, f"array index {index} out of range")
            parent.insert(index, copy.deepcopy(op.value))
        elif op.op == "replace":
            parent[_existing_index(key, parent, op.path)] = copy.deepcopy(op.value)
        else:  # remove
            del parent[_existing_index(key, parent, op.path)]
        return document

    raise _fail(op.path, "cannot add to a scalar value")


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    ``document`` must be a plain JSON value (see :func:`validate_json_value`).
    ``patch`` is validated up front by :func:`parse_patch`.  Operations run in
    order on a private copy; if any one fails, :class:`JsonPatchError` is raised
    and neither the input document nor the patch is changed.
    """
    validate_json_value(document)
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for op in operations:
        working = _apply_one(working, op)
    return working
