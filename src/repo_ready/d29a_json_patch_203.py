"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths use RFC 6901 JSON Pointer syntax.  Patches are applied atomically: the
input document is never mutated; the patch runs on a private deep copy and
the copy is returned only when every operation succeeds.  On any failure a
:class:`JsonPatchError` is raised and the caller's document is untouched.

Documents and values must be JSON-compatible: ``dict`` objects with ``str``
keys, ``list`` arrays, ``str``, ``int``, finite ``float``, ``bool`` and
``None``.  Tuples, sets, NaN and infinities are rejected.

Operations are applied in the order given, so results are deterministic.
Object member order is preserved as inserted.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_operations",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_ALLOWED_MEMBERS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, malformed documents or failed operations."""


class _Missing:
    """Sentinel for an absent ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __reduce__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    omitted (left as :data:`MISSING`) for ``remove``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError(f"path must be a string, got {type(self.path).__name__}")
        _parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op} requires a value")
            _check_json(self.value, "value")
        elif self.value is not MISSING:
            raise JsonPatchError("remove must not carry a value")


def parse_operations(raw: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a list of mappings) into :class:`PatchOperation` items."""
    if not isinstance(raw, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    return tuple(_operation_from_mapping(item, index) for index, item in enumerate(raw))


def apply_patch(document: Any, operations: Iterable[PatchOperation | Mapping[str, Any]]) -> Any:
    """Apply ``operations`` to ``document`` and return the patched copy.

    The input document is never modified.  If any operation fails, a
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(operations, Iterable):
        raise JsonPatchError("operations must be a list of operations")
    ops: list[PatchOperation] = []
    for index, item in enumerate(operations):
        ops.append(item if isinstance(item, PatchOperation) else _operation_from_mapping(item, index))
    _check_json(document, "document")
    result = copy.deepcopy(document)
    for index, op in enumerate(ops):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({op.op} {op.path!r}): {exc}") from None
    return result


def _operation_from_mapping(item: Any, index: int) -> PatchOperation:
    if not isinstance(item, Mapping):
        raise JsonPatchError(f"operation {index} must be a mapping")
    unknown = set(item) - _ALLOWED_MEMBERS
    if unknown:
        raise JsonPatchError(f"operation {index} has unknown members: {sorted(map(str, unknown))}")
    if "op" not in item:
        raise JsonPatchError(f"operation {index} is missing 'op'")
    if "path" not in item:
        raise JsonPatchError(f"operation {index} is missing 'path'")
    op = item["op"]
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"operation {index} has unsupported op: {op!r}")
    if op in _VALUE_OPS and "value" not in item:
        raise JsonPatchError(f"operation {index} ({op}) is missing 'value'")
    if op not in _VALUE_OPS and "value" in item:
        raise JsonPatchError(f"operation {index} ({op}) must not have 'value'")
    value = item["value"] if "value" in item else MISSING
    try:
        return PatchOperation(op=op, path=item["path"], value=value)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index}: {exc}") from None


def _parse_pointer(path: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if path == "":
        return []
    if not path.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if re.search(r"~(?![01])", raw) or raw.endswith("~"):
            raise JsonPatchError(f"invalid escape in pointer: {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _index(token: str, length: int, allow_end: bool) -> int:
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index: {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _child(parent: Any, token: str) -> Any:
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"path member not found: {token!r}")
        return parent[token]
    if isinstance(parent, list):
        return parent[_index(token, len(parent), allow_end=False)]
    raise JsonPatchError("cannot traverse a scalar value")


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    tokens = _parse_pointer(op.path)
    if not tokens:
        if op.op in ("add", "replace"):
            return copy.deepcopy(op.value)
        if op.op == "test":
            if not _json_equal(doc, op.value):
                raise JsonPatchError("test value does not match")
            return doc
        raise JsonPatchError("cannot remove the document root")

    parent = doc
    for token in tokens[:-1]:
        parent = _child(parent, token)
    last = tokens[-1]

    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = copy.deepcopy(op.value)
        elif last not in parent:
            raise JsonPatchError(f"path member not found: {last!r}")
        elif op.op == "replace":
            parent[last] = copy.deepcopy(op.value)
        elif op.op == "test":
            if not _json_equal(parent[last], op.value):
                raise JsonPatchError("test value does not match")
        else:
            del parent[last]
    elif isinstance(parent, list):
        if op.op == "add":
            parent.insert(_index(last, len(parent), allow_end=True), copy.deepcopy(op.value))
        else:
            index = _index(last, len(parent), allow_end=False)
            if op.op == "replace":
                parent[index] = copy.deepcopy(op.value)
            elif op.op == "test":
                if not _json_equal(parent[index], op.value):
                    raise JsonPatchError("test value does not match")
            else:
                del parent[index]
    else:
        raise JsonPatchError("cannot modify a scalar value")
    return doc


def _json_equal(left: Any, right: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    return left == right


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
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
    raise JsonPatchError(f"{where} is not JSON-compatible: {type(value).__name__}")
