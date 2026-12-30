"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  Paths are RFC 6901 JSON Pointers.  Operations are
applied in order to a deep copy of the target document, so the caller's
document is never modified and a failure at any step leaves nothing behind
(atomic rollback): the partially patched copy is simply discarded.

Public API:

- :class:`PatchOperation`: a validated, frozen operation record.
- :func:`parse_operations`: validate raw mapping records into operations.
- :func:`apply_patch`: apply operations to a document and return the result.
- :class:`JsonPatchError` (a ``ValueError``): base class of all failures.
  :class:`JsonPatchValidationError` reports malformed records or values and
  :class:`JsonPatchApplyError` reports operations that cannot be applied,
  including :class:`JsonPatchTestError` for a failed ``test``.

Values must be JSON data: ``dict`` with ``str`` keys, ``list``, ``str``,
``int``, finite ``float``, ``bool`` or ``None``.  Nesting deeper than
:data:`MAX_DEPTH` is rejected.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchApplyError",
    "JsonPatchError",
    "JsonPatchTestError",
    "JsonPatchValidationError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_operations",
]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 256

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_NO_VALUE = object()


class JsonPatchError(ValueError):
    """Base class for every JSON Patch failure."""


class JsonPatchValidationError(JsonPatchError):
    """A patch record, path or JSON value is malformed."""


class JsonPatchApplyError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPatchTestError(JsonPatchApplyError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is only meaningful for ``add``, ``replace`` and ``test``;
    it is ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = field(default=None, compare=True)

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in OPERATIONS:
            raise JsonPatchValidationError(
                f"unsupported operation {self.op!r}; expected one of {OPERATIONS}"
            )
        if type(self.path) is not str:
            raise JsonPatchValidationError("path must be a string")
        _split_pointer(self.path)
        if self.op == "remove":
            if self.value is not None:
                raise JsonPatchValidationError("remove takes no value")
        else:
            _check_json(self.value, "value")
            # Store a private copy so later caller mutations cannot leak in.
            object.__setattr__(self, "value", copy.deepcopy(self.value))


def parse_operations(records: Sequence[Any]) -> tuple[PatchOperation, ...]:
    """Validate raw records into :class:`PatchOperation` objects.

    Each record is a mapping with ``op`` and ``path`` and, for ``add``,
    ``replace`` and ``test``, a ``value`` key.  Unknown keys are rejected.
    :class:`PatchOperation` instances are accepted as they are.  All records
    are validated before any is returned, so a malformed record fails early.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Sequence):
        raise TypeError("operations must be a list or tuple of records")
    operations: list[PatchOperation] = []
    for index, record in enumerate(records):
        operations.append(_parse_record(record, index))
    return tuple(operations)


def apply_patch(document: Any, operations: Sequence[Any]) -> Any:
    """Apply ``operations`` in order and return the patched document.

    ``operations`` may hold :class:`PatchOperation` objects or raw mapping
    records (see :func:`parse_operations`).  The input ``document`` is not
    modified.  If any operation fails, a :class:`JsonPatchError` is raised and
    no result is produced.
    """
    _check_json(document, "document")
    ops = _as_operations(operations)
    working = copy.deepcopy(document)
    for index, operation in enumerate(ops):
        try:
            working = _apply_one(working, operation)
        except JsonPatchApplyError as exc:
            if exc.index is None:
                raise type(exc)(f"operation {index}: {exc}", index=index) from None
            raise
    return working


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` does.

    Booleans never equal numbers (``True != 1``), and numbers compare by
    value (``1 == 1.0``).  Object key order is ignored.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return False


# --- internals -------------------------------------------------------------


def _as_operations(operations: Sequence[Any]) -> tuple[PatchOperation, ...]:
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(operations, Sequence):
        raise TypeError("operations must be a list or tuple of records")
    result: list[PatchOperation] = []
    for index, record in enumerate(operations):
        if isinstance(record, PatchOperation):
            result.append(record)
        else:
            result.append(_parse_record(record, index))
    return tuple(result)


def _parse_record(record: Any, index: int) -> PatchOperation:
    prefix = f"record {index}"
    if not isinstance(record, Mapping):
        raise JsonPatchValidationError(f"{prefix}: must be a mapping")
    for key in record:
        if type(key) is not str:
            raise JsonPatchValidationError(f"{prefix}: keys must be strings")
    if "op" not in record or "path" not in record:
        raise JsonPatchValidationError(f"{prefix}: 'op' and 'path' are required")
    op = record["op"]
    if type(op) is not str or op not in OPERATIONS:
        raise JsonPatchValidationError(f"{prefix}: unsupported operation {op!r}")
    allowed = {"op", "path"} if op == "remove" else {"op", "path", "value"}
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise JsonPatchValidationError(f"{prefix}: unexpected keys {unknown}")
    if op != "remove" and "value" not in record:
        raise JsonPatchValidationError(f"{prefix}: '{op}' requires 'value'")
    try:
        return PatchOperation(
            op=op,
            path=record["path"],
            value=record.get("value"),
        )
    except JsonPatchValidationError as exc:
        raise JsonPatchValidationError(f"{prefix}: {exc}") from None


def _check_json(value: Any, where: str, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchValidationError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchValidationError(f"{where}: non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchValidationError(f"{where}: object keys must be strings")
            _check_json(item, where, depth + 1)
        return
    raise JsonPatchValidationError(
        f"{where}: unsupported type {type(value).__name__}"
    )


def _split_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchValidationError(f"path {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch != "~":
            out.append(ch)
            i += 1
            continue
        nxt = raw[i + 1] if i + 1 < len(raw) else ""
        if nxt == "0":
            out.append("~")
        elif nxt == "1":
            out.append("/")
        else:
            raise JsonPatchValidationError(f"path {pointer!r} has an invalid '~' escape")
        i += 2
    return "".join(out)


def _apply_one(doc: Any, operation: PatchOperation) -> Any:
    tokens = _split_pointer(operation.path)
    if not tokens:
        return _apply_root(doc, operation)
    parent = _resolve(doc, tokens[:-1], operation)
    last = tokens[-1]
    if isinstance(parent, dict):
        _apply_dict(parent, last, operation)
    else:
        _apply_list(parent, last, operation)
    return doc


def _apply_root(doc: Any, operation: PatchOperation) -> Any:
    if operation.op == "remove":
        raise JsonPatchApplyError("cannot remove the whole document")
    if operation.op == "test":
        _require_equal(doc, operation.value, operation.path)
        return doc
    return copy.deepcopy(operation.value)


def _resolve(doc: Any, tokens: list[str], operation: PatchOperation) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchApplyError(f"path {operation.path!r} not found")
            node = node[token]
        elif isinstance(node, list):
            index = _parse_index(token, operation.path)
            if index is None or index >= len(node):
                raise JsonPatchApplyError(f"path {operation.path!r} not found")
            node = node[index]
        else:
            raise JsonPatchApplyError(f"path {operation.path!r} not found")
    return node


def _apply_dict(parent: dict, key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
    elif operation.op == "replace":
        if key not in parent:
            raise JsonPatchApplyError(f"cannot replace missing member {operation.path!r}")
        parent[key] = copy.deepcopy(operation.value)
    elif operation.op == "remove":
        if key not in parent:
            raise JsonPatchApplyError(f"cannot remove missing member {operation.path!r}")
        del parent[key]
    else:  # test
        if key not in parent:
            raise JsonPatchApplyError(f"test path {operation.path!r} not found")
        _require_equal(parent[key], operation.value, operation.path)


def _apply_list(parent: list, token: str, operation: PatchOperation) -> None:
    if operation.op == "add" and token == "-":
        parent.append(copy.deepcopy(operation.value))
        return
    index = _parse_index(token, operation.path)
    if index is None:
        raise JsonPatchApplyError(f"invalid array index in {operation.path!r}")
    if operation.op == "add":
        if index > len(parent):
            raise JsonPatchApplyError(f"array index {index} out of range in {operation.path!r}")
        parent.insert(index, copy.deepcopy(operation.value))
        return
    if index >= len(parent):
        raise JsonPatchApplyError(f"array index {index} out of range in {operation.path!r}")
    if operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = copy.deepcopy(operation.value)
    else:  # test
        _require_equal(parent[index], operation.value, operation.path)


def _parse_index(token: str, path: str) -> int | None:
    if _INDEX_RE.fullmatch(token) is None:
        return None
    if len(token) > 18:
        # Far beyond any real sequence length; avoids huge int parsing.
        return 10**18
    return int(token)


def _require_equal(actual: Any, expected: Any, path: str) -> None:
    if not json_equal(actual, expected):
        raise JsonPatchTestError(f"test failed at {path!r}")
