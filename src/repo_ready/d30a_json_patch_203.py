"""RFC 6902 JSON Patch subset (variant d30a-203).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. Patches are applied to a deep copy of the
document, so a failing operation leaves the caller's document untouched
(atomic rollback). Standard library only.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_TOKEN = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ignored for ``remove``."""

    op: str
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            _validate_json_value(self.value, "value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """The unescaped reference tokens of ``path``."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _TOKEN.fullmatch(raw):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _validate_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r} is not JSON")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key {key!r} is not a string")
            _validate_json_value(item, where)
        return
    raise JsonPatchError(f"{where}: {type(value).__name__} is not a JSON value")


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(raw, Mapping):
            raise JsonPatchError(f"{where}: must be an object, got {type(raw).__name__}")
        op = raw.get("op")
        if op not in SUPPORTED_OPS:
            raise JsonPatchError(f"{where}: unsupported op {op!r}")
        allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
        unknown = sorted(str(key) for key in raw if key not in allowed)
        if unknown:
            raise JsonPatchError(f"{where}: unexpected member(s) {unknown}")
        if "path" not in raw:
            raise JsonPatchError(f"{where}: missing 'path'")
        if op in _VALUE_OPS and "value" not in raw:
            raise JsonPatchError(f"{where}: missing 'value' for {op!r}")
        try:
            operations.append(PatchOperation(op=op, path=raw["path"], value=raw.get("value")))
        except JsonPatchError as exc:
            raise JsonPatchError(f"{where}: {exc}") from None
    return tuple(operations)


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values per RFC 6902 ``test`` semantics.

    Unlike Python ``==``, booleans never equal numbers.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"member {token!r} not found")
            target = target[token]
        elif isinstance(target, list):
            target = target[_array_index(token, len(target), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into {type(target).__name__} at {token!r}")
    return target


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if operation.op == "test":
        if not json_equal(_resolve(document, operation.tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if not operation.tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _resolve(document, operation.tokens[:-1])
    last = operation.tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if operation.op != "add" and last not in parent:
            raise JsonPatchError(f"member {last!r} not found")
        if operation.op == "remove":
            del parent[last]
        else:
            parent[last] = value
    elif isinstance(parent, list):
        index = _array_index(last, len(parent), allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(index, value)
        elif operation.op == "remove":
            del parent[index]
        else:
            parent[index] = value
    else:
        raise JsonPatchError(f"cannot modify {type(parent).__name__} at {operation.path!r}")
    return document


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    All operations succeed or none take effect: the input document is never
    mutated, and any failure raises :class:`JsonPatchError` naming the
    zero-based index of the offending operation.
    """
    _validate_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result
