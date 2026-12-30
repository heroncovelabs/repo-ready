"""RFC 6902 JSON Patch subset (variant d30a-113).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths.  Patches are applied atomically: the input
document is never mutated, and if any operation fails no partial result is
returned.

Validation is deliberately stricter than the RFC: unknown operation members
are rejected rather than ignored, and documents and values must be plain JSON
(``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list`` and ``dict``
with ``str`` keys).
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for malformed patches, pointers, documents or failed operations.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its decoded reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def _validate_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number: {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} contains a non-string key: {key!r}")
            _validate_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


@dataclass(frozen=True)
class PatchOperation:
    """A single validated JSON Patch operation."""

    op: str
    path: str
    value: Any = field(default=_MISSING)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
            )
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise JsonPatchError(f"{self.op!r} requires a 'value' member")
            _validate_json(self.value, "value")
        elif self.value is not _MISSING:
            raise JsonPatchError(f"{self.op!r} does not accept a 'value' member")

    @property
    def tokens(self) -> tuple[str, ...]:
        return parse_pointer(self.path)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"op": self.op, "path": self.path}
        if self.value is not _MISSING:
            result["value"] = copy.deepcopy(self.value)
        return result


def _parse_operation(raw: Any) -> PatchOperation:
    if isinstance(raw, PatchOperation):
        return raw
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(raw).__name__}")
    allowed = {"op", "path", "value"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unknown member(s): {', '.join(unknown)}")
    for required in ("op", "path"):
        if required not in raw:
            raise JsonPatchError(f"missing required member {required!r}")
    return PatchOperation(raw["op"], raw["path"], raw.get("value", _MISSING))


def parse_patch(patch: Sequence[Mapping[str, Any] | PatchOperation]) -> tuple[PatchOperation, ...]:
    """Validate a patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        try:
            operations.append(_parse_operation(raw))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return tuple(operations)


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {len(container)})")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path segment {depth} {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"path segment {depth} {token!r} traverses a scalar")
    return current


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


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return value

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
        elif key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        elif operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif isinstance(parent, list):
        if operation.op == "add":
            parent.insert(_array_index(parent, key, allow_end=True), value)
        else:
            index = _array_index(parent, key, allow_end=False)
            if operation.op == "remove":
                del parent[index]
            else:
                parent[index] = value
    else:
        raise JsonPatchError(f"parent of {operation.path!r} is not a container")
    return document


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The input is never mutated.  Operations run in order against a private
    deep copy, so a failure part-way through leaves no partial result: the
    caller either receives the fully patched document or a ``JsonPatchError``.
    """
    _validate_json(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_operation(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return working
