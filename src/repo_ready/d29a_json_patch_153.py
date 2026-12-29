"""Apply a subset of RFC 6902 JSON Patch (``add``, ``remove``, ``replace``, ``test``).

``apply_patch(document, patch)`` validates the whole patch up front, then
applies its operations in order to a deep copy of ``document`` and returns the
result.  The input document is never mutated, so a failing operation leaves
the caller with exactly what they passed in: the patch is atomic.

Validation is deliberately stricter than the RFC:

* the patch is a list (or tuple) of mappings, never a string or a mapping;
* every operation has a string ``op`` among the four supported ones, a string
  ``path`` that is a valid RFC 6901 pointer, and a ``value`` exactly when the
  operation needs one (``add``, ``replace``, ``test``);
* unknown members (including ``from``) are rejected rather than ignored;
* documents and values must be JSON data: ``None``, ``bool``, ``int``, finite
  ``float``, ``str``, ``list`` and ``dict`` with string keys.

Array indices must be ``0`` or a decimal number without leading zeros; ``-``
(the end of the array) is accepted only as the last token of an ``add``.
``test`` compares with JSON semantics: ``1`` equals ``1.0`` but booleans never
equal numbers.  Errors are raised as :class:`JsonPatchError`, carrying the
index of the offending operation when there is one.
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

SUPPORTED_OPS: frozenset[str] = frozenset({"add", "remove", "replace", "test"})
_VALUE_OPS: frozenset[str] = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised for an invalid patch, pointer or document, or a failed operation."""

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is unset for ``remove``."""

    op: str
    path: str
    value: Any = _MISSING
    tokens: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        object.__setattr__(self, "tokens", parse_pointer(self.path))
        if self.op in _VALUE_OPS and not self.has_value:
            raise JsonPatchError(f"{self.op!r} requires a value")
        if self.op not in _VALUE_OPS and self.has_value:
            raise JsonPatchError(f"{self.op!r} does not take a value")
        if self.has_value:
            _check_json(self.value, "value")

    @property
    def has_value(self) -> bool:
        return self.value is not _MISSING


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return tuple(t.replace("~1", "/").replace("~0", "~") for t in pointer[1:].split("/"))


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        if not isinstance(raw, Mapping):
            raise JsonPatchError(f"operation must be an object, got {type(raw).__name__}", index)
        unknown = sorted(str(key) for key in raw if key not in {"op", "path", "value"})
        if unknown:
            raise JsonPatchError(f"unknown member(s) {', '.join(unknown)}", index)
        for key in ("op", "path"):
            if key not in raw:
                raise JsonPatchError(f"missing {key!r}", index)
        try:
            operations.append(PatchOperation(raw["op"], raw["path"], raw.get("value", _MISSING)))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied; the input is left untouched.

    The patch is applied all-or-nothing: any invalid or failing operation
    raises :class:`JsonPatchError` and no partial result escapes.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _apply_one(doc: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    value = copy.deepcopy(operation.value)
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _test(doc, value, operation.path)
            return doc
        return value
    parent = _resolve(doc, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = value
            return doc
        if key not in parent:
            raise JsonPatchError(f"path {operation.path!r} does not exist")
        if operation.op == "remove":
            del parent[key]
        elif operation.op == "replace":
            parent[key] = value
        else:
            _test(parent[key], value, operation.path)
        return doc
    if isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if key == "-" else _index(key, len(parent) + 1)
            parent.insert(position, value)
            return doc
        position = _index(key, len(parent))
        if operation.op == "remove":
            del parent[position]
        elif operation.op == "replace":
            parent[position] = value
        else:
            _test(parent[position], value, operation.path)
        return doc
    raise JsonPatchError(f"parent of {operation.path!r} is not a container")


def _resolve(doc: Any, tokens: tuple[str, ...]) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"member {token!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node))]
        else:
            raise JsonPatchError(f"cannot descend into a scalar at {token!r}")
    return node


def _index(token: str, limit: int) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    if position >= limit:
        raise JsonPatchError(f"array index {position} out of range")
    return position


def _test(actual: Any, expected: Any, path: str) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"test failed at {path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return type(left) is type(right) and left == right


def _check_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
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
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains a non-JSON {type(value).__name__}")
