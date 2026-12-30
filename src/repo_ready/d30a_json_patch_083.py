"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library (variant d30a-083).

:func:`apply_patch` applies a sequence of operations to a JSON document and
returns a new document.  The input document and the operations are never
mutated.  The patch runs on a private deep copy, so if any operation fails
the caller receives an exception and the original document is untouched
(atomic rollback).

Operations are mappings with the RFC members ``op``, ``path`` and, for
``add``, ``replace`` and ``test``, ``value``.  Unknown members, the
unsupported ``move``/``copy`` operations, and malformed JSON Pointers are
rejected.  Documents and values must be JSON-compatible: ``dict`` with
``str`` keys, ``list``, ``str``, ``int`` (not ``bool``), finite ``float``,
``bool`` and ``None``.  Tuples, sets, NaN and infinities are rejected.

Errors all derive from :class:`JsonPatchError`, which is a ``ValueError``:

- :class:`JsonPatchValidationError`: malformed patch, operation, pointer,
  document or value;
- :class:`JsonPatchOperationError`: a well-formed operation cannot be applied
  (missing path, index out of range, ...);
- :class:`JsonPatchTestFailed`: a ``test`` operation did not match.

Operation errors carry the zero-based ``index`` of the failing operation.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "OPERATIONS",
    "MAX_DEPTH",
    "JSONValue",
    "JsonPatchError",
    "JsonPatchOperationError",
    "JsonPatchTestFailed",
    "JsonPatchValidationError",
    "PatchOperation",
    "apply_patch",
    "parse_pointer",
    "parse_patch",
]

JSONValue = Union[None, bool, int, float, str, list, dict]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 256

_VALUE_OPS = frozenset({"add", "replace", "test"})
_UNSUPPORTED_OPS = frozenset({"move", "copy"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_MAX_INDEX_DIGITS = 18


class _Unset:
    """Sentinel for a ``value`` member that is absent."""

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
    """Base class for every error raised by this module."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPatchValidationError(JsonPatchError):
    """A patch, operation, pointer, document or value is malformed."""


class JsonPatchOperationError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


class JsonPatchTestFailed(JsonPatchOperationError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`UNSET` for ``remove``; it is required for ``add``,
    ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise JsonPatchValidationError(
                f"op must be a str, got {type(self.op).__name__}"
            )
        if self.op in _UNSUPPORTED_OPS:
            raise JsonPatchValidationError(
                f"unsupported operation {self.op!r}; only add, remove, "
                "replace and test are supported"
            )
        if self.op not in OPERATIONS:
            raise JsonPatchValidationError(f"unknown operation {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchValidationError(
                f"path must be a str, got {type(self.path).__name__}"
            )
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is UNSET:
                raise JsonPatchValidationError(
                    f"operation {self.op!r} requires a value"
                )
            _check_json(self.value, "value")
        elif self.value is not UNSET:
            raise JsonPatchValidationError(
                "operation 'remove' must not have a value"
            )


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens.

    The empty string denotes the whole document and yields ``()``.
    """
    if not isinstance(path, str):
        raise JsonPatchValidationError(
            f"pointer must be a str, got {type(path).__name__}"
        )
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchValidationError(
            f"pointer {path!r} must be empty or start with '/'"
        )
    tokens = []
    for raw in path[1:].split("/"):
        if _BAD_TILDE_RE.search(raw) or raw.endswith("~"):
            raise JsonPatchValidationError(
                f"pointer {path!r} has an invalid '~' escape"
            )
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _check_json(value: Any, where: str, depth: int = 0) -> None:
    """Reject anything that is not JSON-compatible, bounding depth.

    The depth bound also rejects cyclic containers.
    """
    if depth > MAX_DEPTH:
        raise JsonPatchValidationError(
            f"{where} is nested deeper than {MAX_DEPTH} levels or is cyclic"
        )
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchValidationError(f"{where} contains a non-finite float")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where, depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchValidationError(
                    f"{where} has a non-str key of type {type(key).__name__}"
                )
            _check_json(item, where, depth + 1)
        return
    raise JsonPatchValidationError(
        f"{where} contains a non-JSON value of type {type(value).__name__}"
    )


def _from_mapping(record: Any, position: int) -> PatchOperation:
    if not isinstance(record, Mapping):
        raise JsonPatchValidationError(
            f"operation must be a mapping, got {type(record).__name__}",
            index=position,
        )
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchValidationError(
                f"operation member name must be a str, got {type(key).__name__}",
                index=position,
            )
    allowed = {"op", "path", "value"}
    unknown = sorted(k for k in record if k not in allowed)
    if unknown:
        raise JsonPatchValidationError(
            f"operation has unknown members: {', '.join(unknown)}", index=position
        )
    if "op" not in record or "path" not in record:
        raise JsonPatchValidationError(
            "operation requires 'op' and 'path' members", index=position
        )
    value = record["value"] if "value" in record else UNSET
    try:
        return PatchOperation(op=record["op"], path=record["path"], value=value)
    except JsonPatchValidationError as exc:
        raise JsonPatchValidationError(str(exc), index=position) from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch (a list or tuple of operations) and return its operations.

    Each item may be a :class:`PatchOperation` or a mapping with RFC 6902
    members.  Raises :class:`JsonPatchValidationError` otherwise.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchValidationError(
            f"patch must be a list of operations, got {type(patch).__name__}"
        )
    operations: list[PatchOperation] = []
    for position, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            operations.append(record)
        else:
            operations.append(_from_mapping(record, position))
    return tuple(operations)


def _json_equal(left: Any, right: Any) -> bool:
    """Type-strict JSON equality: ``True`` != ``1``, ``1`` == ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    return False


def _index(token: str, container: list[Any], *, for_insert: bool, index: int) -> int:
    if not _INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise JsonPatchOperationError(
            f"invalid array index {token!r}", index=index
        )
    position = int(token)
    limit = len(container) if for_insert else len(container) - 1
    if position > limit:
        raise JsonPatchOperationError(
            f"array index {position} out of range", index=index
        )
    return position


def _lookup_parent(doc: Any, tokens: tuple[str, ...], index: int) -> Any:
    """Walk to the container addressed by all but the last token."""
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchOperationError(
                    f"path member {token!r} does not exist", index=index
                )
            node = node[token]
        elif isinstance(node, list):
            position = _index(token, node, for_insert=False, index=index)
            node = node[position]
        else:
            raise JsonPatchOperationError(
                f"cannot descend into a scalar at {token!r}", index=index
            )
    return node


def _apply_one(doc: Any, operation: PatchOperation, index: int) -> Any:
    """Apply one validated operation to ``doc`` (a private copy); return the new root."""
    tokens = parse_pointer(operation.path)
    op = operation.op
    if not tokens:
        if op == "remove":
            raise JsonPatchOperationError(
                "cannot remove the document root", index=index
            )
        if op == "add" or op == "replace":
            return copy.deepcopy(operation.value)
        if not _json_equal(doc, operation.value):
            raise JsonPatchTestFailed("test failed at the document root", index=index)
        return doc

    parent = _lookup_parent(doc, tokens[:-1], index)
    last = tokens[-1]

    if isinstance(parent, dict):
        if op == "add":
            parent[last] = copy.deepcopy(operation.value)
        elif last not in parent:
            raise JsonPatchOperationError(
                f"path member {last!r} does not exist", index=index
            )
        elif op == "remove":
            del parent[last]
        elif op == "replace":
            parent[last] = copy.deepcopy(operation.value)
        elif not _json_equal(parent[last], operation.value):
            raise JsonPatchTestFailed(
                f"test failed at {operation.path!r}", index=index
            )
        return doc

    if isinstance(parent, list):
        if op == "add":
            if last == "-":
                parent.append(copy.deepcopy(operation.value))
            else:
                position = _index(last, parent, for_insert=True, index=index)
                parent.insert(position, copy.deepcopy(operation.value))
            return doc
        if last == "-":
            raise JsonPatchOperationError(
                "'-' is only valid as the target of add", index=index
            )
        position = _index(last, parent, for_insert=False, index=index)
        if op == "remove":
            del parent[position]
        elif op == "replace":
            parent[position] = copy.deepcopy(operation.value)
        elif not _json_equal(parent[position], operation.value):
            raise JsonPatchTestFailed(
                f"test failed at {operation.path!r}", index=index
            )
        return doc

    raise JsonPatchOperationError(
        f"cannot address member {last!r} of a scalar", index=index
    )


def _check_document(document: Any) -> None:
    _check_json(document, "document")


def apply_patch(document: JSONValue, patch: Sequence[Any]) -> JSONValue:
    """Apply ``patch`` to ``document`` and return the resulting new document.

    The whole patch is validated before anything runs.  Operations run in
    order on a private deep copy; if one fails, its exception propagates and
    neither ``document`` nor ``patch`` has been modified.

    Raises :class:`JsonPatchValidationError` for malformed input and
    :class:`JsonPatchOperationError` / :class:`JsonPatchTestFailed` when an
    operation cannot be applied.
    """
    _check_document(document)
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for position, operation in enumerate(operations):
        working = _apply_one(working, operation, position)
    return working
