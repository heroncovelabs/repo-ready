"""Apply a subset of RFC 6902 JSON Patch (variant d29a-023).

Pure standard library.  :func:`parse_patch` validates a raw patch document,
a list of operation mappings with these members:

- ``op``: one of ``add``, ``remove``, ``replace`` or ``test``, required;
- ``path``: an RFC 6901 JSON Pointer string, required;
- ``value``: a JSON value, required for ``add``, ``replace`` and ``test`` and
  forbidden for ``remove``.

Validation is strict: unknown members (including ``from``, since ``move`` and
``copy`` are not supported), non-string keys, malformed pointers and values
that are not plain JSON (``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with string keys) raise :class:`JsonPatchError`.

:func:`apply_patch` applies the operations in order to a deep copy of the
document and returns the result.  The operation is atomic: if any operation
fails, :class:`JsonPatchError` is raised naming the zero-based index of the
failing operation, and the caller's document is left untouched.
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
_ALLOWED_MEMBERS = frozenset({"op", "path", "value"})
_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for an invalid patch or a failing operation.

    ``index`` is the zero-based position of the offending operation, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated operation; ``tokens`` is the decoded ``path``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    ``""`` refers to the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if not _TOKEN_RE.fullmatch(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(t.replace("~1", "/").replace("~0", "~") for t in tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if not isinstance(patch, list | tuple):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied; the input is never mutated.

    Either every operation succeeds or :class:`JsonPatchError` is raised and
    no change is visible to the caller.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return working


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be an object, got {type(raw).__name__}", index)
    for key in raw:
        if not isinstance(key, str):
            raise JsonPatchError(f"member names must be strings, got {key!r}", index)
    unknown = sorted(set(raw) - _ALLOWED_MEMBERS)
    if unknown:
        raise JsonPatchError(f"unknown members: {', '.join(unknown)}", index)
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("missing 'op'", index)
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op {op!r}", index)
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op == "remove" and not tokens:
        raise JsonPatchError("cannot remove the document root", index)
    value = raw.get("value", _MISSING)
    if op in _VALUE_OPERATIONS:
        if value is _MISSING:
            raise JsonPatchError(f"missing 'value' for {op!r}", index)
        try:
            _check_json(value, "value")
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    elif value is not _MISSING:
        raise JsonPatchError(f"'value' is not allowed for {op!r}", index)
    else:
        value = None
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, bool | int | str):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number: {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key: {key!r}")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if not tokens:
        if operation.op == "test":
            _test(document, operation)
            return document
        # add and replace at the root swap the whole document.
        return copy.deepcopy(operation.value)
    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, key, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, key, operation)
    else:
        raise JsonPatchError(f"cannot address a child of a scalar at {operation.path!r}")
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"path not found: {operation.path!r}")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _test(parent[key], operation)


def _apply_to_array(parent: list[Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        position = len(parent) if key == "-" else _array_index(key, len(parent), operation.path)
        parent.insert(position, copy.deepcopy(operation.value))
        return
    position = _array_index(key, len(parent) - 1, operation.path)
    if operation.op == "remove":
        del parent[position]
    elif operation.op == "replace":
        parent[position] = copy.deepcopy(operation.value)
    else:
        _test(parent[position], operation)


def _array_index(token: str, maximum: int, path: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    position = int(token)
    if position > maximum:
        raise JsonPatchError(f"array index {position} out of range in {path!r}")
    return position


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: {path!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current) - 1, path)]
        else:
            raise JsonPatchError(f"cannot address a child of a scalar at {path!r}")
    return current


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, int | float) and isinstance(right, int | float):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
