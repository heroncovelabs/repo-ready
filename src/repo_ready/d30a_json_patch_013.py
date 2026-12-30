"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

``apply_patch`` applies a list of operations to a JSON document and returns a
new document; the input document is never mutated.  Operations run in order
against a private deep copy, so if any operation fails the whole patch is
rolled back and a :class:`JsonPatchError` is raised.

Paths are JSON Pointers (RFC 6901).  Array indices must be canonical decimal
integers (no leading zeros, no signs), ``-`` appends in ``add``, and the
``~0`` / ``~1`` escapes are validated.  Operations ``move`` and ``copy`` are
not supported and are rejected.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "JsonPatchError",
    "PatchOperation",
    "SUPPORTED_OPS",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_ALLOWED_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class _NoValue:
    """Sentinel for an operation that carries no ``value`` member."""

    _instance: "_NoValue | None" = None

    def __new__(cls) -> "_NoValue":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NO_VALUE"

    def __deepcopy__(self, memo: dict) -> "_NoValue":
        return self

    def __copy__(self) -> "_NoValue":
        return self


NO_VALUE: Any = _NoValue()


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers, or failed operations."""


def _check_json(value: Any, where: str) -> None:
    """Reject anything that is not a JSON-compatible value."""
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json(item, f"{where}.{key}")
        return
    raise JsonPatchError(f"{where} has unsupported type {type(value).__name__}")


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values strictly: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(
            json_equal(left[key], right[key]) for key in left
        )
    return False


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path {path!r} must be empty or start with '/'")
    tokens = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise JsonPatchError(f"path {path!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation."""

    op: str
    path: str
    value: Any = NO_VALUE

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
            )
        parse_pointer(self.path)
        has_value = self.value is not NO_VALUE
        if self.op in _VALUE_OPS and not has_value:
            raise JsonPatchError(f"op {self.op!r} requires a 'value' member")
        if self.op not in _VALUE_OPS and has_value:
            raise JsonPatchError(f"op {self.op!r} must not have a 'value' member")
        if has_value:
            _check_json(self.value, "value")


def _operation_from_mapping(item: Mapping[str, Any], position: int) -> PatchOperation:
    unknown = set(item) - _ALLOWED_KEYS
    if unknown:
        raise JsonPatchError(
            f"operation {position} has unknown members: {sorted(map(str, unknown))}"
        )
    if "op" not in item or "path" not in item:
        raise JsonPatchError(f"operation {position} must have 'op' and 'path' members")
    value = item["value"] if "value" in item else NO_VALUE
    return PatchOperation(op=item["op"], path=item["path"], value=value)


def parse_patch(operations: Sequence[Any]) -> tuple[PatchOperation, ...]:
    """Validate a patch document and return its operations in order.

    Each element may be a :class:`PatchOperation` or a mapping with ``op``,
    ``path`` and, for ``add``/``replace``/``test``, ``value`` members.
    """
    if isinstance(operations, (str, bytes)) or not isinstance(operations, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    result = []
    for position, item in enumerate(operations):
        try:
            if isinstance(item, PatchOperation):
                result.append(item)
            elif isinstance(item, Mapping):
                result.append(_operation_from_mapping(item, position))
            else:
                raise JsonPatchError(
                    f"operation {position} must be a mapping, not {type(item).__name__}"
                )
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc)) from exc
    return tuple(result)


def _index(token: str, length: int, *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of bounds for length {length}")
    return index


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot descend into {type(current).__name__} at {token!r}")
    return current


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        target = _resolve(document, tokens)
        if not json_equal(target, operation.value):
            raise JsonPatchError("test value does not match target")
        return document

    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return value

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
            return document
        if key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        if operation.op == "replace":
            parent[key] = value
        else:
            del parent[key]
        return document

    if isinstance(parent, list):
        if operation.op == "add":
            index = len(parent) if key == "-" else _index(key, len(parent), allow_end=True)
            parent.insert(index, value)
            return document
        index = _index(key, len(parent), allow_end=False)
        if operation.op == "replace":
            parent[index] = value
        else:
            del parent[index]
        return document

    raise JsonPatchError(f"cannot modify inside {type(parent).__name__}")


def apply_patch(document: Any, operations: Sequence[Any]) -> Any:
    """Apply ``operations`` to ``document`` and return the patched copy.

    The input is never modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    patch = parse_patch(operations)
    _check_json(document, "document")
    result = copy.deepcopy(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(
                f"operation {position} ({operation.op} {operation.path!r}) failed: {exc}"
            ) from exc
    return result
