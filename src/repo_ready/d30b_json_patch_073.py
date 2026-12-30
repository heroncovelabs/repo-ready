"""RFC 6902 JSON Patch subset (variant d30b-073).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. Patches are applied atomically: operations run
against a deep copy of the input document, so if any operation fails the
caller's document is left untouched and no partial result is returned.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "JsonPatchError",
    "PatchTestFailedError",
    "PatchOperation",
    "parse_pointer",
    "parse_patch",
    "apply_patch",
]

OpName = Literal["add", "remove", "replace", "test"]

_VALID_OPS: frozenset[str] = frozenset({"add", "remove", "replace", "test"})
_VALUE_OPS: frozenset[str] = frozenset({"add", "replace", "test"})
_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised when a patch or pointer is malformed or cannot be applied."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"pointer must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if not _TOKEN_RE.fullmatch(raw):
            raise JsonPatchError(f"invalid '~' escape in pointer {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _validate_json_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r} is not valid JSON")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key {key!r} is not a string")
            _validate_json_value(item, f"{where}.{key}")
        return
    raise JsonPatchError(f"{where}: {type(value).__name__} is not a JSON type")


@dataclass(frozen=True)
class PatchOperation:
    """A single validated JSON Patch operation.

    ``value`` is ignored for ``remove`` and must be ``None`` there.
    """

    op: OpName
    path: str
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in _VALID_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op == "remove" and self.value is not None:
            raise JsonPatchError("'remove' operation does not take a value")
        _validate_json_value(self.value, f"value of {self.op} {self.path!r}")

    @property
    def tokens(self) -> tuple[str, ...]:
        return parse_pointer(self.path)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate raw patch records (e.g. from ``json.loads``) into operations."""
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    operations = []
    for index, record in enumerate(patch):
        if not isinstance(record, Mapping):
            raise JsonPatchError(f"operation {index} must be an object")
        op = record.get("op")
        if not isinstance(op, str) or op not in _VALID_OPS:
            raise JsonPatchError(f"operation {index}: unsupported op {op!r}")
        if "path" not in record:
            raise JsonPatchError(f"operation {index}: missing 'path'")
        allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
        unknown = sorted(str(key) for key in record if key not in allowed)
        if unknown:
            raise JsonPatchError(f"operation {index}: unexpected member(s) {unknown}")
        if op in _VALUE_OPS and "value" not in record:
            raise JsonPatchError(f"operation {index}: '{op}' requires 'value'")
        try:
            operations.append(PatchOperation(op, record["path"], record.get("value")))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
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


def _array_index(container: list[Any], token: str, path: str, *, allow_end: bool) -> int:
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {path!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, path, allow_end=False)]
        else:
            raise JsonPatchError(f"path {path!r} traverses a non-container value")
    return current


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    path = operation.path
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens, path), operation.value):
            raise PatchTestFailedError(f"test failed at {path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and last not in parent:
            raise JsonPatchError(f"path {path!r} does not exist")
        if operation.op == "remove":
            del parent[last]
        else:
            parent[last] = copy.deepcopy(operation.value)
    elif isinstance(parent, list):
        index = _array_index(parent, last, path, allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(index, copy.deepcopy(operation.value))
        elif operation.op == "remove":
            del parent[index]
        else:
            parent[index] = copy.deepcopy(operation.value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return document


def apply_patch(
    document: Any, patch: Sequence[PatchOperation | Mapping[str, Any]]
) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    Operations are applied in order. On any failure a :class:`JsonPatchError`
    is raised and ``document`` is left exactly as it was.
    """
    _validate_json_value(document, "document")
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operation objects")
    if all(isinstance(item, PatchOperation) for item in patch):
        operations: Sequence[PatchOperation] = patch  # type: ignore[assignment]
    else:
        operations = parse_patch(patch)  # type: ignore[arg-type]
    result = copy.deepcopy(document)
    for operation in operations:
        result = _apply_one(result, operation)
    return result
