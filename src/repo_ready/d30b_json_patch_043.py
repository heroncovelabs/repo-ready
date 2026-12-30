"""RFC 6902 JSON Patch subset (add, remove, replace, test) with atomic rollback.

Variant d30b-043. Stdlib only. A patch is validated in full before any
operation runs, and operations are applied to a private deep copy of the
document, so a failing operation leaves the caller's document untouched.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})

_POINTER_RE = re.compile(r"(?:/(?:[^~/]|~[01])*)*")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, pointers, values, or failed operations.

    ``index`` is the position of the offending operation, or ``None`` when the
    error concerns the patch or document as a whole.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is only meaningful when ``has_value``."""

    op: str
    path: str
    tokens: tuple[str, ...] = field(repr=False)
    value: Any = None
    has_value: bool = False


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if not _POINTER_RE.fullmatch(pointer):
        raise JsonPatchError(f"invalid JSON pointer: {pointer!r}")
    if pointer == "":
        return ()
    return tuple(t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/"))


def _check_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string object key: {key!r}")
            _check_json_value(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be an object, got {type(raw).__name__}", index)
    op = raw.get("op")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported or missing 'op': {op!r}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise JsonPatchError("missing 'path'", index)
    path = raw["path"]
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op == "remove" and not tokens:
        raise JsonPatchError("cannot remove the document root", index)
    if op not in _VALUE_OPS:
        return PatchOperation(op=op, path=path, tokens=tokens)
    if "value" not in raw:
        raise JsonPatchError(f"missing 'value' for {op!r}", index)
    value = raw["value"]
    try:
        _check_json_value(value, "'value'")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value), has_value=True)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, i) for i, raw in enumerate(patch))


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    position = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if position > limit:
        raise JsonPatchError(f"array index out of range: {position}")
    return position


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path member not found: {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into {type(current).__name__} at {token!r}")
    return current


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        # add/replace at the root swaps the whole document.
        return copy.deepcopy(operation.value)
    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and last not in parent:
            raise JsonPatchError(f"path member not found: {last!r}")
        if operation.op == "remove":
            del parent[last]
        else:
            parent[last] = value
    elif isinstance(parent, list):
        position = _array_index(parent, last, allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(position, value)
        elif operation.op == "remove":
            del parent[position]
        else:
            parent[position] = value
    else:
        raise JsonPatchError(f"cannot modify a {type(parent).__name__} at {operation.path!r}")
    return document


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the patched copy.

    The input document is never mutated. If any operation fails, the error is
    raised and every earlier operation is discarded along with the working copy.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return working
