"""Apply a subset of RFC 6902 JSON Patch with atomic rollback (variant d28f-083).

Pure standard library.  :func:`apply_patch` takes a JSON document and a patch,
a sequence of operation mappings with:

- ``op``: one of ``add``, ``remove``, ``replace`` or ``test``, required;
- ``path``: an RFC 6901 JSON Pointer, required;
- ``value``: a JSON value, required for ``add``, ``replace`` and ``test`` and
  rejected for ``remove``.

Validation is strict: unknown operations (including ``move`` and ``copy``),
unknown members, non-JSON values (non-string keys, non-finite floats, tuples,
sets and so on) and malformed pointers are rejected with
:class:`JsonPatchError` before anything is applied.

Operations run in order against a deep copy of the document.  The patch is
atomic: if any operation fails, the error is raised and the caller's document
is left untouched, so no partial result is ever observable.  ``test`` compares
values with JSON semantics, so ``true`` never equals ``1`` and ``1`` equals
``1.0``.
"""

from __future__ import annotations

import copy
import math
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

#: Supported operation names, in RFC 6902 order.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ALLOWED_MEMBERS = frozenset({"op", "path", "value"})
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation, or ``None`` when the
    patch itself is malformed.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``tokens`` is the parsed ``path``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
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
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a sequence, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; ``document`` is never mutated.

    The whole patch is validated first, then applied to a deep copy.  Any
    failure raises :class:`JsonPatchError` and discards the copy, which rolls
    the patch back atomically.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be a mapping, got {type(raw).__name__}", index)
    unknown = sorted(str(key) for key in raw if key not in _ALLOWED_MEMBERS)
    if unknown:
        raise JsonPatchError(f"unknown members {unknown}", index)
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("missing 'op'", index)
    if op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op {op!r}", index)
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    value = raw.get("value", _MISSING)
    if op in _VALUE_OPERATIONS:
        if value is _MISSING:
            raise JsonPatchError(f"{op!r} requires 'value'", index)
        try:
            _check_json_value(value, "value")
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    elif value is not _MISSING:
        raise JsonPatchError(f"{op!r} does not take 'value'", index)
    else:
        value = None
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _check_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json_value(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, operation.tokens[:-1], operation.path)
    key = operation.tokens[-1]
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


def _apply_to_array(parent: list[Any], token: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        position = len(parent) if token == "-" else _array_index(token, operation.path)
        if position > len(parent):
            raise JsonPatchError(f"index in {operation.path!r} is out of range")
        parent.insert(position, copy.deepcopy(operation.value))
        return
    position = _array_index(token, operation.path)
    if position >= len(parent):
        raise JsonPatchError(f"index in {operation.path!r} is out of range")
    if operation.op == "remove":
        del parent[position]
    elif operation.op == "replace":
        parent[position] = copy.deepcopy(operation.value)
    else:
        _test(parent[position], operation)


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            position = _array_index(token, path)
            if position >= len(target):
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[position]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return target


def _array_index(token: str, path: str) -> int:
    if token == "-":
        raise JsonPatchError(f"'-' in {path!r} is only valid as the last token of 'add'")
    if not (token.isdecimal() and token.isascii()) or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    return int(token)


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
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right
