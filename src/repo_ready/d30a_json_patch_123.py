"""RFC 6902 JSON Patch subset (variant d30a-123), pure standard library.

Supported operations: ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers (``""`` addresses the whole document).

- :func:`parse_patch` validates a raw patch (a list of mappings) and returns a
  tuple of :class:`PatchOperation`.  Every operation is validated before any
  is applied.
- :func:`apply_patch` applies a patch to a document and returns a new
  document.  The input document is never mutated: the operations run on a
  private copy, so a failure part-way through leaves the caller's data as it
  was (atomic rollback).

Documents and values must be JSON data: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys, nested at most
:data:`MAX_DEPTH` levels deep.  Anything else is rejected with
:class:`InvalidPatchError` before it is used.

Errors:

- :class:`InvalidPatchError` (a ``ValueError``): the patch or a value is
  malformed.  Nothing is applied.
- :class:`PatchApplicationError`: a well-formed operation cannot be applied
  (missing target, failed ``test``, bad array index, ...).  Nothing is applied.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "InvalidPatchError",
    "PatchApplicationError",
    "MISSING",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "validate_json",
]

JsonValue = Union[None, bool, int, float, str, list, dict]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 128

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_POINTER_TOKEN = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(Exception):
    """Base class for all JSON Patch errors."""


class InvalidPatchError(JsonPatchError, ValueError):
    """A patch, operation, path or value is malformed; nothing was applied."""


class PatchApplicationError(JsonPatchError):
    """A valid operation could not be applied; nothing was applied."""


class _Missing:
    """Sentinel for an absent ``value`` member (distinct from JSON null)."""

    _instance: "_Missing | None" = None

    def __new__(cls) -> "_Missing":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required (possibly JSON ``None``) for ``add``, ``replace``
    and ``test``, and must be left as :data:`MISSING` for ``remove``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported operation: {self.op!r}")
        _check_path(self.path)
        if self.op in _VALUE_OPS:
            if self.value is MISSING:
                raise InvalidPatchError(f"{self.op} operation needs a value")
            validate_json(self.value, label=f"{self.op} value")
        elif self.value is not MISSING:
            raise InvalidPatchError("remove operation must not carry a value")


def validate_json(value: Any, *, label: str = "value") -> None:
    """Raise :class:`InvalidPatchError` unless ``value`` is JSON data."""
    _check_json(value, label, 0, set())


def _check_json(value: Any, label: str, depth: int, active: set[int]) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{label} is nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, (list, dict)):
        if id(value) in active:
            raise InvalidPatchError(f"{label} contains a reference cycle")
        active.add(id(value))
        try:
            if isinstance(value, list):
                for item in value:
                    _check_json(item, label, depth + 1, active)
            else:
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise InvalidPatchError(
                            f"{label} has a non-string key: {key!r}"
                        )
                    _check_json(item, label, depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise InvalidPatchError(f"{label} is not JSON data: {type(value).__name__}")


def _check_path(path: Any) -> None:
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    for token in path.split("/")[1:]:
        if not _POINTER_TOKEN.fullmatch(token):
            raise InvalidPatchError(f"invalid JSON pointer escape in {path!r}")


def _tokens(path: str) -> list[str]:
    """Split a validated JSON pointer into unescaped reference tokens."""
    if path == "":
        return []
    return [t.replace("~1", "/").replace("~0", "~") for t in path.split("/")[1:]]


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a ``list`` of mappings) and return its operations.

    Each mapping needs ``op`` and ``path``; ``value`` is required for ``add``,
    ``replace`` and ``test`` and forbidden for ``remove``.  Unknown members are
    rejected.  Already-built :class:`PatchOperation` instances are accepted.
    """
    if not isinstance(patch, list):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        operations.append(_parse_record(record, index))
    return tuple(operations)


def _parse_record(record: Any, index: int) -> PatchOperation:
    if isinstance(record, PatchOperation):
        try:
            return PatchOperation(record.op, record.path, record.value)
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from None
    if not isinstance(record, Mapping):
        raise InvalidPatchError(
            f"operation {index} must be a mapping, not {type(record).__name__}"
        )
    for key in record:
        if not isinstance(key, str):
            raise InvalidPatchError(f"operation {index} has a non-string member name")
    if "op" not in record or "path" not in record:
        raise InvalidPatchError(f"operation {index} needs 'op' and 'path'")
    op = record["op"]
    if not isinstance(op, str) or op not in OPERATIONS:
        raise InvalidPatchError(f"operation {index} has unsupported op: {op!r}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(set(record) - allowed)
    if unknown:
        raise InvalidPatchError(f"operation {index} has unknown members: {unknown}")
    if op in _VALUE_OPS and "value" not in record:
        raise InvalidPatchError(f"operation {index} ({op}) needs 'value'")
    try:
        return PatchOperation(op, record["path"], record.get("value", MISSING))
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"operation {index}: {exc}") from None


def apply_patch(document: Any, patch: Any) -> JsonValue:
    """Apply ``patch`` to ``document`` and return the resulting new document.

    The patch is fully validated first.  Operations then run in order on a
    private copy; if any fails, the error propagates and ``document`` is
    unchanged.  The returned document shares no mutable state with the inputs.
    """
    validate_json(document, label="document")
    operations = parse_patch(patch)
    result = _clone(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except PatchApplicationError as exc:
            raise PatchApplicationError(f"operation {index}: {exc}") from None
    return result


def _clone(value: JsonValue) -> JsonValue:
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def _apply_one(doc: JsonValue, operation: PatchOperation) -> JsonValue:
    tokens = _tokens(operation.path)
    if not tokens:
        return _apply_root(doc, operation)
    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token, operation.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, last, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, last, operation)
    else:
        raise PatchApplicationError(f"cannot address inside a scalar: {operation.path!r}")
    return doc


def _apply_root(doc: JsonValue, operation: PatchOperation) -> JsonValue:
    if operation.op in ("add", "replace"):
        return _clone(operation.value)
    if operation.op == "test":
        if not _json_equal(doc, operation.value):
            raise PatchApplicationError("test failed at the document root")
        return doc
    raise PatchApplicationError("cannot remove the whole document")


def _child(container: JsonValue, token: str, path: str) -> JsonValue:
    if isinstance(container, dict):
        if token not in container:
            raise PatchApplicationError(f"path not found: {path!r}")
        return container[token]
    if isinstance(container, list):
        index = _existing_index(container, token, path)
        return container[index]
    raise PatchApplicationError(f"cannot address inside a scalar: {path!r}")


def _existing_index(array: list, token: str, path: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    if index >= len(array):
        raise PatchApplicationError(f"array index out of range in {path!r}")
    return index


def _apply_to_object(obj: dict, key: str, operation: PatchOperation) -> None:
    op = operation.op
    if op == "add":
        obj[key] = _clone(operation.value)
    elif key not in obj:
        raise PatchApplicationError(f"path not found: {operation.path!r}")
    elif op == "replace":
        obj[key] = _clone(operation.value)
    elif op == "remove":
        del obj[key]
    else:
        if not _json_equal(obj[key], operation.value):
            raise PatchApplicationError(f"test failed at {operation.path!r}")


def _apply_to_array(array: list, token: str, operation: PatchOperation) -> None:
    op = operation.op
    if op == "add":
        if token == "-":
            index = len(array)
        else:
            if not _ARRAY_INDEX.fullmatch(token):
                raise PatchApplicationError(
                    f"invalid array index {token!r} in {operation.path!r}"
                )
            index = int(token)
            if index > len(array):
                raise PatchApplicationError(
                    f"array index out of range in {operation.path!r}"
                )
        array.insert(index, _clone(operation.value))
        return
    if token == "-":
        raise PatchApplicationError(f"'-' is only valid for add: {operation.path!r}")
    index = _existing_index(array, token, operation.path)
    if op == "replace":
        array[index] = _clone(operation.value)
    elif op == "remove":
        del array[index]
    else:
        if not _json_equal(array[index], operation.value):
            raise PatchApplicationError(f"test failed at {operation.path!r}")


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _json_equal(a: Any, b: Any) -> bool:
    """Strict JSON equality: ``1``, ``1.0``, ``true`` and ``"1"`` all differ."""
    kind = _kind(a)
    if kind != _kind(b):
        return False
    if kind == "array":
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if kind == "object":
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return a == b
