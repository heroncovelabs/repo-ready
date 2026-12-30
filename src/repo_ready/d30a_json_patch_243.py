"""Apply a subset of RFC 6902 JSON Patch (variant d30a-243).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; ``move`` and ``copy`` are rejected.  Paths are
RFC 6901 JSON Pointers.

Validation is strict:

- a patch is a list of operation objects whose members are exactly ``op``,
  ``path`` and, for ``add``/``replace``/``test``, ``value``;
- pointers must be ``""`` or start with ``/``, and ``~`` may only appear as
  the escapes ``~0`` and ``~1``;
- array indices are ``0`` or a positive integer without leading zeros, and
  ``-`` (append) is only accepted as the last token of an ``add``;
- documents and values must be JSON compatible: ``dict`` with ``str`` keys,
  ``list``, ``str``, ``int``, finite ``float``, ``bool`` or ``None``.

:func:`apply_patch` is atomic: operations run on a deep copy of the input,
so when any operation fails a :class:`JsonPatchError` is raised and the
caller's document is left untouched.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MISSING",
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
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied."""


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


#: Marker for an operation without a ``value`` member.
MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``tokens`` is the decoded ``path``."""

    op: str
    path: str
    value: Any = MISSING
    tokens: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        has_value = self.value is not MISSING
        if self.op in _VALUE_OPERATIONS and not has_value:
            raise JsonPatchError(f"{self.op} operation requires a value")
        if self.op == "remove" and has_value:
            raise JsonPatchError("remove operation must not have a value")
        if has_value:
            _validate_json(self.value, "value")
        object.__setattr__(self, "tokens", parse_pointer(self.path))


def parse_pointer(pointer: object) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be a string, got {pointer!r}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _TOKEN_RE.fullmatch(raw):
            raise JsonPatchError(f"invalid '~' escape in path: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(raw: object) -> tuple[PatchOperation, ...]:
    """Validate a decoded JSON patch document into operations, in order."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise JsonPatchError("patch must be a list of operations")
    operations = []
    for position, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise JsonPatchError(f"operation {position} must be an object")
        op = item.get("op")
        if not isinstance(op, str) or op not in OPERATIONS:
            raise JsonPatchError(f"operation {position} has unsupported op: {op!r}")
        allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
        unknown = sorted(str(key) for key in item if key not in allowed)
        if unknown:
            raise JsonPatchError(f"operation {position} has unexpected members: {unknown}")
        if "path" not in item:
            raise JsonPatchError(f"operation {position} is missing 'path'")
        try:
            operations.append(PatchOperation(op, item["path"], item.get("value", MISSING)))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: object) -> Any:
    """Return a patched copy of ``document``; the input is never modified.

    ``patch`` is either a decoded patch list or a sequence of
    :class:`PatchOperation`.  If any operation fails, :class:`JsonPatchError`
    is raised and no partial result is exposed.
    """
    _validate_json(document, "document")
    if isinstance(patch, Sequence) and all(isinstance(op, PatchOperation) for op in patch):
        operations = tuple(patch)
    else:
        operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for position, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "test":
            _check_equal(document, value)
            return document
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return value

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
        elif key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        elif operation.op == "remove":
            del parent[key]
        elif operation.op == "replace":
            parent[key] = value
        else:
            _check_equal(parent[key], value)
    elif isinstance(parent, list):
        if operation.op == "add":
            index = len(parent) if key == "-" else _index(key, len(parent) + 1)
            parent.insert(index, value)
        else:
            index = _index(key, len(parent))
            if operation.op == "remove":
                del parent[index]
            elif operation.op == "replace":
                parent[index] = value
            else:
                _check_equal(parent[index], value)
    else:
        raise JsonPatchError(f"cannot address {key!r} inside a scalar")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} not found")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node))]
        else:
            raise JsonPatchError(f"cannot address {token!r} inside a scalar")
    return node


def _index(token: str, limit: int) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _check_equal(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"test failed: {actual!r} != {expected!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values: booleans never equal numbers, 1 equals 1.0."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _validate_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number: {value!r}")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _validate_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key: {key!r}")
            _validate_json(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where} is not JSON compatible: {type(value).__name__}")
