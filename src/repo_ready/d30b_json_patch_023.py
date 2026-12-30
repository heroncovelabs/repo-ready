"""RFC 6902 JSON Patch subset (variant d30b-023): add, remove, replace, test.

Pure standard library.  The public entry points are:

- :class:`PatchOperation`: one validated operation (frozen dataclass).
- :func:`parse_patch`: validate a sequence of operations or operation
  mappings and return a tuple of :class:`PatchOperation`.
- :func:`apply_patch`: apply a patch to a document and return a new document.
  The input document is never modified.  Operations run in order on a private
  copy; if any operation fails, the error is raised and the caller's document
  is left untouched (atomic rollback).

Paths are JSON Pointers (RFC 6901).  ``-`` appends to an array on ``add``.
Document and values must be JSON data: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys, nested at most
:data:`MAX_DEPTH` levels deep.

Errors:

- :class:`JsonPatchError` (a ``ValueError``) for malformed patches, records,
  pointers or values.
- :class:`PatchApplicationError` (a ``JsonPatchError``) when a well-formed
  operation cannot be applied (missing target, failed ``test``, bad index).
- ``TypeError`` for arguments of the wrong Python type.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "PatchApplicationError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

JSONValue = Union[None, bool, int, float, str, list, dict]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 256

_VALUE_OPS = frozenset({"add", "replace", "test"})
_RECORD_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """A malformed patch, operation, pointer, or JSON value."""


class PatchApplicationError(JsonPatchError):
    """A well-formed operation could not be applied to the document.

    ``index`` is the zero-based position of the failing operation.
    """

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"operation {index}: {message}")
        self.index = index


class _Missing:
    """Sentinel for an absent ``value`` member."""

    _instance: "_Missing | None" = None

    def __new__(cls) -> "_Missing":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<missing>"


_MISSING: Any = _Missing()


# --------------------------------------------------------------------------
# JSON value validation and comparison
# --------------------------------------------------------------------------


def _check_json(value: Any, where: str, depth: int = 0) -> None:
    """Raise if ``value`` is not JSON data within :data:`MAX_DEPTH`."""
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite float {value!r}")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _check_json(item, f"{where}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key {key!r} is not a string")
            _check_json(item, f"{where}.{key}", depth + 1)
        return
    raise JsonPatchError(f"{where}: unsupported JSON type {type(value).__name__}")


def _clone(value: Any) -> Any:
    """Copy a validated JSON value so no container is shared."""
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` does.

    Booleans are not numbers (``True`` differs from ``1``); numbers compare by
    value (``1 == 1.0``); objects compare by key set and values; arrays compare
    element by element in order.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if len(left) != len(right):
            return False
        for key, item in left.items():
            if key not in right or not json_equal(item, right[key]):
                return False
        return True
    return False


# --------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------


def parse_pointer(path: Any) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document and returns ``()``.  Any other pointer
    must start with ``/``; ``~`` may only be written as ``~0`` or ``~1``.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer {path!r}: must be empty or start with '/'")
    tokens = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"invalid JSON pointer {path!r}: bad '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


# --------------------------------------------------------------------------
# Operation record
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    omitted for ``remove``.  Validation runs at construction time.
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {OPERATIONS}")
        if not isinstance(self.path, str):
            raise TypeError(f"path must be str, not {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise JsonPatchError(f"{self.op!r} operation requires a 'value'")
            _check_json(self.value, f"{self.op} value")
        elif self.value is not _MISSING:
            raise JsonPatchError("'remove' operation must not have a 'value'")

    def to_dict(self) -> dict[str, Any]:
        """Return the RFC 6902 object form of this operation (values copied)."""
        record: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.value is not _MISSING:
            record["value"] = _clone(self.value)
        return record


def _record_to_operation(index: int, record: Any) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise TypeError(
            f"patch[{index}] must be a PatchOperation or mapping, not {type(record).__name__}"
        )
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchError(f"patch[{index}]: member name {key!r} is not a string")
    if "op" not in record:
        raise JsonPatchError(f"patch[{index}]: missing 'op'")
    if "path" not in record:
        raise JsonPatchError(f"patch[{index}]: missing 'path'")
    extra = set(record) - _RECORD_KEYS
    if extra:
        names = ", ".join(sorted(repr(k) for k in extra))
        raise JsonPatchError(f"patch[{index}]: unsupported member(s) {names}")
    value = record.get("value", _MISSING)
    try:
        return PatchOperation(record["op"], record["path"], value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"patch[{index}]: {exc}") from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch and return its operations as a tuple.

    ``patch`` must be a list or tuple whose items are :class:`PatchOperation`
    instances or mappings with ``op``, ``path`` and (for add/replace/test)
    ``value`` members.  Unknown members are rejected.
    """
    if not isinstance(patch, (list, tuple)):
        raise TypeError(f"patch must be a list or tuple, not {type(patch).__name__}")
    return tuple(_record_to_operation(i, record) for i, record in enumerate(patch))


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------


def _fail(index: int, message: str) -> PatchApplicationError:
    return PatchApplicationError(index, message)


def _step(container: Any, token: str, index: int) -> Any:
    """Descend one token into an existing container."""
    if isinstance(container, dict):
        if token not in container:
            raise _fail(index, f"path member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        if not _INDEX_RE.fullmatch(token):
            raise _fail(index, f"invalid array index {token!r}")
        position = int(token)
        if position >= len(container):
            raise _fail(index, f"array index {token} out of range")
        return container[position]
    raise _fail(index, "path traverses a scalar value")


def _resolve(document: Any, tokens: Sequence[str], index: int) -> Any:
    node = document
    for token in tokens:
        node = _step(node, token, index)
    return node


def _apply_one(document: Any, operation: PatchOperation, index: int) -> Any:
    """Apply one operation to ``document`` (mutated in place); return new root."""
    tokens = parse_pointer(operation.path)
    op = operation.op

    if op == "test":
        target = _resolve(document, tokens, index)
        if not json_equal(target, operation.value):
            raise _fail(index, f"test failed at {operation.path!r}")
        return document

    if not tokens:
        if op == "remove":
            raise _fail(index, "cannot remove the whole document")
        # add or replace of the root document
        return _clone(operation.value)

    parent = _resolve(document, tokens[:-1], index)
    key = tokens[-1]

    if isinstance(parent, dict):
        if op == "add":
            parent[key] = _clone(operation.value)
        elif key not in parent:
            raise _fail(index, f"{op} target {key!r} does not exist")
        elif op == "remove":
            del parent[key]
        else:  # replace
            parent[key] = _clone(operation.value)
        return document

    if isinstance(parent, list):
        if op == "add":
            if key == "-":
                parent.append(_clone(operation.value))
            else:
                if not _INDEX_RE.fullmatch(key):
                    raise _fail(index, f"invalid array index {key!r}")
                position = int(key)
                if position > len(parent):
                    raise _fail(index, f"array index {key} out of range")
                parent.insert(position, _clone(operation.value))
            return document
        if not _INDEX_RE.fullmatch(key):
            raise _fail(index, f"invalid array index {key!r}")
        position = int(key)
        if position >= len(parent):
            raise _fail(index, f"{op} target index {key} out of range")
        if op == "remove":
            del parent[position]
        else:  # replace
            parent[position] = _clone(operation.value)
        return document

    raise _fail(index, "path traverses a scalar value")


def apply_patch(document: Any, patch: Any) -> Any:
    """Return ``document`` with ``patch`` applied; the input is not modified.

    The patch is validated completely before anything runs.  Operations are
    applied in order to a private copy, so a failure at any step raises
    :class:`PatchApplicationError` and leaves the caller's document unchanged.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = _clone(document)
    for index, operation in enumerate(operations):
        working = _apply_one(working, operation, index)
    return working
