"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901 (``~0`` / ``~1`` escapes, ``-`` appends to arrays).

``apply_patch`` is atomic: it works on a deep copy of the document and only
returns that copy once every operation has succeeded.  On any failure the
exception propagates and the caller's document is untouched.

All inputs are validated before use.  Documents and operation values must be
plain JSON data: ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys (tuples and other types are rejected).
Malformed patches, invalid pointers, failed ``test`` operations and missing
targets raise :class:`JsonPatchError` (or its subclass
:class:`PatchTestFailed`).  Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Union

__all__ = [
    "MAX_DEPTH",
    "PatchOperation",
    "PatchTestFailed",
    "JsonPatchError",
    "SUPPORTED_OPS",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

JSONValue = Union[None, bool, int, float, str, list, dict]

SUPPORTED_OPS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
MAX_DEPTH: Final[int] = 256

_OPS_REQUIRING_VALUE: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_OP_MEMBERS: Final[dict[str, frozenset[str]]] = {
    "add": frozenset({"op", "path", "value"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
}
_ARRAY_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final = re.compile(r"~(?![01])")
# Indices longer than this cannot refer to a real array; reject before int().
_MAX_INDEX_DIGITS: Final[int] = 18


class JsonPatchError(ValueError):
    """A patch, pointer, or document is malformed, or an operation cannot apply."""


class PatchTestFailed(JsonPatchError):
    """A ``test`` operation found a value that differs from the expected one."""


class _Unset:
    """Sentinel for 'no value given'; ``None`` is a legitimate JSON value."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __deepcopy__(self, memo: dict[int, Any]) -> _Unset:
        return self

    def __copy__(self) -> _Unset:
        return self


UNSET: Final = _Unset()


def validate_json_value(value: Any, *, name: str = "value") -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is plain JSON data."""
    _validate(value, name, 0)


def _validate(value: Any, where: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {MAX_DEPTH} levels")
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite float is not JSON")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate(item, f"{where}[{index}]", depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchError(
                    f"{where}: object keys must be str, got {type(key).__name__}"
                )
            _validate(item, f"{where}[{key!r}]", depth + 1)
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if type(pointer) is not str:
        raise JsonPatchError(f"path must be str, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw) or raw.endswith("~"):
            raise JsonPatchError(f"invalid '~' escape in path {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    absent (left as :data:`UNSET`) for ``remove``.
    """

    op: str
    path: str
    value: Any = field(default=UNSET)

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not UNSET:
                raise JsonPatchError("remove must not carry a value")
            if self.path == "":
                raise JsonPatchError("remove cannot target the whole document")
        else:
            if self.value is UNSET:
                raise JsonPatchError(f"{self.op} requires a value")
            validate_json_value(self.value, name=f"{self.op}.value")


def _parse_operation(record: Any, index: int) -> PatchOperation:
    where = f"operation[{index}]"
    if type(record) is not dict:
        raise JsonPatchError(f"{where}: must be a dict, got {type(record).__name__}")
    for key in record:
        if type(key) is not str:
            raise JsonPatchError(f"{where}: member names must be str")
    op = record.get("op")
    if type(op) is not str or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{where}: unsupported op: {op!r}")
    allowed = _OP_MEMBERS[op]
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise JsonPatchError(f"{where}: unknown member(s) for {op}: {unknown}")
    if "path" not in record:
        raise JsonPatchError(f"{where}: missing 'path'")
    if "value" in record:
        value = record["value"]
    else:
        value = UNSET
    try:
        return PatchOperation(op=op, path=record["path"], value=value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch document (a list of op dicts or PatchOperation objects).

    Returns an immutable tuple of :class:`PatchOperation` in the given order.
    """
    if type(patch) is not list and type(patch) is not tuple:
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        if type(record) is PatchOperation:
            operations.append(record)
        else:
            operations.append(_parse_operation(record, index))
    return tuple(operations)


def _json_equal(left: Any, right: Any) -> bool:
    """Structural JSON equality where ``true`` never equals ``1`` and vice versa."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left is right
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is str and type(right) is str:
        return left == right
    if type(left) is list and type(right) is list:
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is dict and type(right) is dict:
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    return False


def _array_index(token: str, length: int, *, allow_end: bool, pointer: str) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _resolve_parent(
    document: JSONValue, tokens: tuple[str, ...], pointer: str, *, allow_end: bool
) -> tuple[Any, str]:
    """Return ``(container, last_token)`` for a non-empty token tuple."""
    current: Any = document
    for token in tokens[:-1]:
        if type(current) is dict:
            if token not in current:
                raise JsonPatchError(f"path not found: {pointer!r}")
            current = current[token]
        elif type(current) is list:
            index = _array_index(token, len(current), allow_end=False, pointer=pointer)
            current = current[index]
        else:
            raise JsonPatchError(f"path not found: {pointer!r}")
    last = tokens[-1]
    if type(current) is dict:
        return current, last
    if type(current) is list:
        if last == "-" and allow_end:
            return current, last
        if last == "-":
            raise JsonPatchError(f"'-' is only valid for add: {pointer!r}")
        # Validate the index shape/range here; callers apply the position check.
        _array_index(last, len(current), allow_end=allow_end, pointer=pointer)
        return current, last
    raise JsonPatchError(f"path not found: {pointer!r}")


def _get(document: JSONValue, tokens: tuple[str, ...], pointer: str) -> Any:
    current: Any = document
    for token in tokens:
        if type(current) is dict:
            if token not in current:
                raise JsonPatchError(f"path not found: {pointer!r}")
            current = current[token]
        elif type(current) is list:
            index = _array_index(token, len(current), allow_end=False, pointer=pointer)
            current = current[index]
        else:
            raise JsonPatchError(f"path not found: {pointer!r}")
    return current


def _apply_one(document: JSONValue, operation: PatchOperation) -> JSONValue:
    pointer = operation.path
    tokens = parse_pointer(pointer)
    if operation.op == "test":
        target = _get(document, tokens, pointer)
        if not _json_equal(target, operation.value):
            raise PatchTestFailed(f"test failed at {pointer!r}")
        return document

    if not tokens:
        # Whole-document replacement (add or replace on the root pointer).
        return copy.deepcopy(operation.value)

    container, key = _resolve_parent(
        document, tokens, pointer, allow_end=operation.op == "add"
    )
    value = copy.deepcopy(operation.value) if operation.op != "remove" else None

    if operation.op == "add":
        if type(container) is dict:
            container[key] = value
        else:
            position = len(container) if key == "-" else int(key)
            container.insert(position, value)
    elif operation.op == "replace":
        if type(container) is dict:
            if key not in container:
                raise JsonPatchError(f"replace target missing: {pointer!r}")
            container[key] = value
        else:
            container[int(key)] = value
    else:  # remove
        if type(container) is dict:
            if key not in container:
                raise JsonPatchError(f"remove target missing: {pointer!r}")
            del container[key]
        else:
            del container[int(key)]
    return document


def apply_patch(document: JSONValue, patch: Sequence[Any]) -> JSONValue:
    """Apply ``patch`` to ``document`` and return the new document.

    The input document is never modified.  All operations run against a deep
    copy; if any operation fails the error is raised and no result is
    returned, so the caller never sees a partially patched document.
    """
    _validate(document, "document", 0)
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for operation in operations:
        working = _apply_one(working, operation)
    return working
