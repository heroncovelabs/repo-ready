"""Apply an RFC 6902 JSON Patch subset (variant d28f-053).

``apply_patch(document, patch)`` applies the ``add``, ``remove``, ``replace``
and ``test`` operations, in order, to a JSON-compatible document and returns
the patched result.  The input document is never mutated: operations run on a
deep copy, so a failing operation leaves the caller's document exactly as it
was (atomic rollback) and raises :class:`JsonPatchError` naming the index of
the offending operation.

Operations are given as mappings (``{"op": "add", "path": "/a", "value": 1}``)
or :class:`PatchOperation` instances.  ``parse_patch`` validates them up front:
``op`` and ``path`` must be strings, ``value`` is required for ``add``,
``replace`` and ``test``, and every value must be JSON-compatible (``None``,
``bool``, ``int``, finite ``float``, ``str``, lists and string-keyed dicts).
Members not defined for an operation are ignored, as RFC 6902 requires.

Paths are RFC 6901 JSON Pointers.  ``""`` is the whole document, ``~1`` and
``~0`` decode to ``/`` and ``~``, array indices are canonical decimals without
leading zeros, and ``-`` names the end of an array for ``add`` only.
``test`` compares JSON values: numbers compare numerically but booleans are
never equal to numbers, and objects compare regardless of key order.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = ("add", "replace", "test")


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING: Any = _Missing()


class JsonPatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied."""

    def __init__(self, message: str, index: int | None = None) -> None:
        self.index = index
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is unset for ``remove``."""

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError(f"path must be a string, got {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise JsonPatchError(f"{self.op!r} requires a value")
            _check_json_value(self.value)

    @property
    def has_value(self) -> bool:
        return self.value is not _MISSING


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its decoded reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in their given order."""
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    operations = []
    for index, record in enumerate(patch):
        try:
            operations.append(_parse_operation(record))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Return ``document`` with ``patch`` applied; the input is never mutated."""
    _check_json_value(document)
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(record: Mapping[str, Any] | PatchOperation) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise JsonPatchError(f"operation must be a mapping, got {type(record).__name__}")
    for member in ("op", "path"):
        if member not in record:
            raise JsonPatchError(f"missing {member!r}")
    value = record.get("value", _MISSING) if record["op"] in _VALUE_OPS else _MISSING
    return PatchOperation(record["op"], record["path"], value)


def _check_json_value(value: Any) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number {value!r} is not JSON")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object key {key!r} is not a string")
            _check_json_value(item)
        return
    raise JsonPatchError(f"{type(value).__name__} is not a JSON value")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value), operation.path)
    elif operation.op == "remove":
        _pop(parent, key, operation.path)
    elif operation.op == "replace":
        _pop(parent, key, operation.path)
        _add(parent, key, copy.deepcopy(operation.value), operation.path)
    else:
        _test(_resolve(parent, (key,), operation.path), operation)
    return document


def _resolve(node: Any, tokens: tuple[str, ...], path: str) -> Any:
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"path {path!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(node, token, path, allow_end=False)]
        else:
            raise JsonPatchError(f"path {path!r} traverses a scalar")
    return node


def _index(array: list[Any], token: str, path: str, *, allow_end: bool) -> int:
    if token == "-" and allow_end:
        return len(array)
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _add(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_index(parent, key, path, allow_end=True), value)
    else:
        raise JsonPatchError(f"path {path!r} targets a scalar parent")


def _pop(parent: Any, key: str, path: str) -> None:
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"path {path!r} does not exist")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_index(parent, key, path, allow_end=False)]
    else:
        raise JsonPatchError(f"path {path!r} targets a scalar parent")


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
