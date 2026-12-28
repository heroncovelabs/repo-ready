"""JSON Patch (RFC 6902) subset: ``add``, ``remove``, ``replace`` and ``test``.

Patches are parsed into immutable :class:`PatchOperation` records and applied
in order to a private deep copy of the document.  If any operation fails the
copy is discarded, so the caller's document is never modified and either every
operation takes effect or none does (atomic rollback).

Validation is strict: unknown operations, unknown or missing members,
malformed JSON Pointers (RFC 6901), non-canonical array indices and values
that are not JSON-compatible are all rejected with :class:`PatchError`.  A
failed ``test`` raises :class:`PatchTestFailedError`.  Comparison for ``test``
follows JSON semantics, so ``true`` never equals ``1`` and ``1`` equals
``1.0``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_ESCAPE_RE = re.compile(r"~(?![01])")


class PatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class PatchTestFailedError(PatchError):
    """Raised when a ``test`` operation does not match the document."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is only meaningful for ``add``, ``replace`` and ``test``; it
    must be ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in OPERATIONS:
            raise PatchError(f"unsupported operation: {self.op!r}")
        parse_pointer(self.path)
        if self.op == "remove" and self.value is not None:
            raise PatchError("'remove' does not take a value")
        _copy_json(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """Return the decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split a JSON Pointer into decoded reference tokens.

    ``""`` addresses the whole document and yields an empty tuple.  Raises
    :class:`PatchError` when ``pointer`` is not a string, does not start with
    ``/``, or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise PatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise PatchError(f"pointer has an invalid '~' escape: {pointer!r}")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order.

    ``patch`` must be a list of objects, each with an ``op`` and ``path``
    member, plus ``value`` for ``add``, ``replace`` and ``test``.  Any other
    member is rejected.  An empty list is a valid no-op patch.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise PatchError("patch must be a list of operations")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: object) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    ``patch`` may be a raw list of operation objects or a sequence of
    :class:`PatchOperation`.  ``document`` itself is never mutated; on any
    failure the partially patched copy is discarded and the error propagates.
    """
    operations = _coerce_operations(patch)
    result = _copy_json(document, "document")
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except PatchTestFailedError as exc:
            raise PatchTestFailedError(f"operation {index}: {exc}") from None
        except PatchError as exc:
            raise PatchError(f"operation {index}: {exc}") from None
    return result


def json_equal(left: Any, right: Any) -> bool:
    """Return whether two JSON values are equal under JSON semantics.

    Booleans are distinct from numbers, integers and floats compare
    numerically, objects compare regardless of key order and arrays compare
    element by element.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if left is None or right is None:
        return left is None and right is None
    return type(left) is type(right) and left == right


def _coerce_operations(patch: object) -> tuple[PatchOperation, ...]:
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise PatchError("patch must be a list of operations")
    if all(isinstance(item, PatchOperation) for item in patch):
        return tuple(patch)
    return parse_patch(patch)


def _parse_operation(raw: object, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise PatchError(f"operation {index}: must be an object")
    op = raw.get("op")
    if not isinstance(op, str):
        raise PatchError(f"operation {index}: 'op' must be a string")
    if op not in OPERATIONS:
        raise PatchError(f"operation {index}: unsupported operation {op!r}")
    if "path" not in raw:
        raise PatchError(f"operation {index}: missing 'path'")
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise PatchError(f"operation {index}: unexpected members {unknown}")
    if op in _VALUE_OPERATIONS and "value" not in raw:
        raise PatchError(f"operation {index}: missing 'value' for {op!r}")
    try:
        return PatchOperation(op, raw["path"], raw.get("value"))
    except PatchError as exc:
        raise PatchError(f"operation {index}: {exc}") from None


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    value = _copy_json(operation.value, "value")
    if not tokens:
        if operation.op == "remove":
            raise PatchError("cannot remove the document root")
        if operation.op == "test":
            _check_test(document, value, operation.path)
            return document
        return value

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, value, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, value, operation)
    else:
        raise PatchError(f"parent of {operation.path!r} is not a container")
    return document


def _apply_to_object(
    parent: dict[str, Any], key: str, value: Any, operation: PatchOperation
) -> None:
    if operation.op == "add":
        parent[key] = value
        return
    if key not in parent:
        raise PatchError(f"path not found: {operation.path!r}")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = value
    else:
        _check_test(parent[key], value, operation.path)


def _apply_to_array(
    parent: list[Any], key: str, value: Any, operation: PatchOperation
) -> None:
    if operation.op == "add":
        index = len(parent) if key == "-" else _array_index(key, operation.path)
        if index > len(parent):
            raise PatchError(f"array index out of range: {operation.path!r}")
        parent.insert(index, value)
        return
    index = _array_index(key, operation.path)
    if index >= len(parent):
        raise PatchError(f"path not found: {operation.path!r}")
    if operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = value
    else:
        _check_test(parent[index], value, operation.path)


def _resolve(document: Any, tokens: tuple[str, ...], pointer: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchError(f"path not found: {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            index = _array_index(token, pointer)
            if index >= len(current):
                raise PatchError(f"path not found: {pointer!r}")
            current = current[index]
        else:
            raise PatchError(f"path not found: {pointer!r}")
    return current


def _array_index(token: str, pointer: str) -> int:
    if not _ARRAY_INDEX_RE.match(token):
        raise PatchError(f"invalid array index {token!r} in {pointer!r}")
    return int(token)


def _check_test(actual: Any, expected: Any, pointer: str) -> None:
    if not json_equal(actual, expected):
        raise PatchTestFailedError(f"test failed at {pointer!r}")


def _copy_json(value: Any, label: str) -> Any:
    """Deep-copy ``value``, rejecting anything that is not JSON-compatible."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchError(f"{label} has a non-string object key")
            copied[key] = _copy_json(item, label)
        return copied
    if isinstance(value, (list, tuple)):
        return [_copy_json(item, label) for item in value]
    raise PatchError(f"{label} contains unsupported type {type(value).__name__}")
