"""Apply a subset of RFC 6902 JSON Patch (variant d28f-103).

Pure standard library.  :func:`parse_patch` validates a patch, given as a
sequence of mappings, into :class:`PatchOperation` records; :func:`apply_patch`
applies them in order to a JSON document.  Supported operations:

- ``add``: insert ``value`` at ``path``; ``-`` appends to an array;
- ``remove``: delete the member or element at ``path``;
- ``replace``: overwrite the existing member or element at ``path``;
- ``test``: require the value at ``path`` to equal ``value``.

Paths are RFC 6901 JSON Pointers (``""`` is the whole document, ``~0`` and
``~1`` escape ``~`` and ``/``).  ``move`` and ``copy`` are rejected as
unsupported.

Application is atomic: operations run against a deep copy, so if any of them
fails a :class:`JsonPatchError` is raised and the caller's document is left
exactly as it was.  The patched copy is returned only when every operation
succeeds.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

#: Supported operation names.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_BAD_ESCAPE = re.compile(r"~(?![01])")
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """A patch is malformed or cannot be applied; ``index`` is the failing operation."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPERATIONS:
            _check_json_value(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """The decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE.search(raw):
            raise JsonPatchError(f"invalid '~' escape in path: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(operations: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate raw patch mappings into :class:`PatchOperation` records, in order."""
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(_as_sequence(operations)))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]] | Sequence[PatchOperation]) -> Any:
    """Return a patched copy of ``document``; it is never mutated, even on failure."""
    _check_json_value(document, "document")
    operations = tuple(
        item if isinstance(item, PatchOperation) else _parse_operation(item, index)
        for index, item in enumerate(_as_sequence(patch))
    )
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as error:
            raise JsonPatchError(str(error), index) from None
    return result


def _as_sequence(patch: Any) -> Sequence[Any]:
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation mappings")
    return patch


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be a mapping, got {type(raw).__name__}", index)
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("missing 'op'", index)
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError("missing 'path'", index)
    value = None
    if isinstance(op, str) and op in _VALUE_OPERATIONS:
        value = raw.get("value", _MISSING)
        if value is _MISSING:
            raise JsonPatchError(f"'{op}' requires 'value'", index)
    try:
        return PatchOperation(op=op, path=path, value=copy.deepcopy(value))
    except JsonPatchError as error:
        raise JsonPatchError(str(error), index) from None


def _check_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, label)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} contains a non-string key {key!r}")
            _check_json_value(item, label)
        return
    raise JsonPatchError(f"{label} contains a non-JSON {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if operation.op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError(f"parent of {operation.path!r} is not a container")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"path {operation.path!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _test(parent[key], operation)


def _apply_to_array(parent: list[Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        position = len(parent) if key == "-" else _array_index(key, operation.path)
        if position > len(parent):
            raise JsonPatchError(f"index out of range in {operation.path!r}")
        parent.insert(position, copy.deepcopy(operation.value))
        return
    position = _array_index(key, operation.path)
    if position >= len(parent):
        raise JsonPatchError(f"index out of range in {operation.path!r}")
    if operation.op == "remove":
        del parent[position]
    elif operation.op == "replace":
        parent[position] = copy.deepcopy(operation.value)
    else:
        _test(parent[position], operation)


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {path!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            position = _array_index(token, path)
            if position >= len(current):
                raise JsonPatchError(f"index out of range in {path!r}")
            current = current[position]
        else:
            raise JsonPatchError(f"path {path!r} traverses a non-container")
    return current


def _array_index(token: str, path: str) -> int:
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    return int(token)


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values: booleans never equal numbers, ``1`` equals ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
