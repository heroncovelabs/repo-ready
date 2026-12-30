"""Apply a subset of RFC 6902 JSON Patch (variant d30b-063).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; ``move`` and ``copy`` are rejected.  Paths are
RFC 6901 JSON Pointers.

:func:`parse_patch` validates a raw patch document (a list of operation
objects) into :class:`PatchOperation` records, refusing unknown operations,
unknown or missing members, malformed pointers and values that are not
JSON-compatible.  :func:`apply_patch` applies the operations in order to a
deep copy of the document, so a failing operation leaves the caller's
document untouched: either every operation applies or none does.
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

#: Supported operation names, in RFC 6902 order.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_TOKEN = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(ValueError):
    """Raised for malformed patches and for operations that cannot apply.

    ``index`` is the position of the offending operation, or ``None`` when
    the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` are the decoded reference tokens of ``path``.  ``value`` is
    ``None`` for ``remove``, which carries no value.
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens.

    The empty string addresses the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if not _TOKEN.fullmatch(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document into :class:`PatchOperation` records."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never modified.

    The whole patch is validated before any operation runs.  If an operation
    fails, :class:`JsonPatchError` is raised and no partial result escapes.
    """
    _check_json(document, "document")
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
        raise JsonPatchError(f"operation must be an object, got {type(raw).__name__}", index)
    op = raw.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"unsupported op {op!r}; expected one of {', '.join(OPERATIONS)}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise JsonPatchError(f"{op!r} requires 'path'", index)
    try:
        tokens = parse_pointer(raw["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op not in _VALUE_OPERATIONS:
        return PatchOperation(op=op, path=raw["path"], tokens=tokens)
    if "value" not in raw:
        raise JsonPatchError(f"{op!r} requires 'value'", index)
    try:
        _check_json(raw["value"], "value")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=raw["path"], tokens=tokens, value=copy.deepcopy(raw["value"]))


def _check_json(value: Any, where: str) -> None:
    """Refuse values that have no JSON representation."""
    if value is None or isinstance(value, (bool, int, str)):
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
                raise JsonPatchError(f"{where} has a non-string object key: {key!r}")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, tokens = operation.op, operation.tokens
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], operation.path)
    last = tokens[-1]
    if op == "test":
        _test(_child(parent, last, operation.path), operation)
    elif op == "add":
        _add(parent, last, copy.deepcopy(operation.value), operation.path)
    elif op == "remove":
        _child(parent, last, operation.path)
        del parent[_key(parent, last, operation.path)]
    else:
        _child(parent, last, operation.path)
        parent[_key(parent, last, operation.path)] = copy.deepcopy(operation.value)
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token, path)
    return target


def _child(container: Any, token: str, path: str) -> Any:
    key = _key(container, token, path)
    if isinstance(container, dict):
        if key not in container:
            raise JsonPatchError(f"path not found: {path!r}")
        return container[key]
    if key >= len(container):
        raise JsonPatchError(f"array index {token} out of range in {path!r}")
    return container[key]


def _key(container: Any, token: str, path: str) -> str | int:
    if isinstance(container, dict):
        return token
    if isinstance(container, list):
        if not _ARRAY_INDEX.fullmatch(token):
            raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
        return int(token)
    raise JsonPatchError(f"cannot traverse into {type(container).__name__} at {path!r}")


def _add(parent: Any, token: str, value: Any, path: str) -> None:
    if isinstance(parent, list) and token == "-":
        parent.append(value)
        return
    key = _key(parent, token, path)
    if isinstance(parent, dict):
        parent[key] = value
    elif key > len(parent):
        raise JsonPatchError(f"array index {token} out of range in {path!r}")
    else:
        parent.insert(key, value)


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare with JSON semantics: booleans are never numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
