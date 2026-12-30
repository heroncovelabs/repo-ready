"""Atomic RFC 6902 JSON Patch subset (variant d30a-193).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers.  Validation is strict: a patch is rejected
when it is not a list of objects, when an operation has missing, mistyped or
unknown members, or when a value is not representable in JSON (non-string
object keys, NaN, infinities, tuples, sets, ...).

``apply_patch`` never mutates its input.  Operations are applied in order to a
private copy of the document; if any operation fails, a ``JsonPatchError`` is
raised and the caller's document is left exactly as it was, so the patch is
applied atomically or not at all.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_POINTER_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_APPEND_TOKEN = "-"


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers or failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is ``None`` for ``remove``; for the other operations it holds
    the (validated) JSON value, which may itself legitimately be ``None``.
    """

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
            )
        if self.op == "remove" and self.value is not None:
            raise JsonPatchError("remove does not take a value")
        parse_pointer(self.path)
        _validate_json_value(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """Decoded reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into decoded reference tokens.

    The empty string addresses the whole document and yields ``()``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _POINTER_TOKEN_RE.fullmatch(raw):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a decoded JSON Patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(item, index) for index, item in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the patched copy.

    Raises ``JsonPatchError`` (and leaves ``document`` untouched) if the
    document or patch is malformed or any operation fails.
    """
    _validate_json_value(document, "document")
    operations = parse_patch(patch)
    result = _copy_json(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _parse_operation(item: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(item, Mapping):
        raise JsonPatchError(f"{where} must be an object, got {type(item).__name__}")
    op = item.get("op")
    if not isinstance(op, str):
        raise JsonPatchError(f"{where} requires a string 'op' member")
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{where} has unsupported op {op!r}")
    if not isinstance(item.get("path"), str):
        raise JsonPatchError(f"{where} requires a string 'path' member")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in item if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{where} has unexpected member(s): {', '.join(unknown)}")
    if op in _VALUE_OPS and "value" not in item:
        raise JsonPatchError(f"{where} ({op}) requires a 'value' member")
    try:
        return PatchOperation(op=op, path=item["path"], value=_copy_json(item.get("value")))
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None


def _validate_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _validate_json_value(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_json(item) for key, item in value.items()}
    return value


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into a scalar at depth {depth}")
    return current


def _array_index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if allow_end and token == _APPEND_TOKEN:
        return len(array)
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {len(array)}")
    return index


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), operation.value):
            raise JsonPatchError("test failed: value does not match")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return _copy_json(operation.value)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = _copy_json(operation.value)
    elif isinstance(parent, list):
        index = _array_index(parent, key, allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(index, _copy_json(operation.value))
        elif operation.op == "remove":
            del parent[index]
        else:
            parent[index] = _copy_json(operation.value)
    else:
        raise JsonPatchError("parent of target is not a container")
    return document
