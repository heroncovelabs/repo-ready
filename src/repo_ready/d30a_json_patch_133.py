"""Atomic RFC 6902 JSON Patch subset (variant d30a-133).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``; the
``move`` and ``copy`` operations are rejected.  Paths are RFC 6901 JSON
Pointers.  Validation is strict: every operation object must contain exactly
the members its operation defines, values must be JSON-compatible (``None``,
``bool``, ``int``, finite ``float``, ``str``, ``list`` and ``dict`` with
``str`` keys), and array indices must be canonical decimal numbers without
leading zeros.

:func:`apply_patch` is atomic: operations run in order against a deep copy of
the input document, so a failure at any step leaves the caller's document
untouched and no partially patched result is ever returned.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_OP_MEMBERS: dict[str, frozenset[str]] = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: tuple[str, ...]
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
            )
        if not isinstance(self.path, tuple) or not all(isinstance(t, str) for t in self.path):
            raise JsonPatchError("path must be a tuple of string tokens")
        if self.op == "remove":
            if self.value is not _MISSING:
                raise JsonPatchError("'remove' does not take a value")
            if not self.path:
                raise JsonPatchError("cannot remove the document root")
        elif self.value is _MISSING:
            raise JsonPatchError(f"{self.op!r} requires a value")
        else:
            object.__setattr__(self, "value", clone_json(self.value))


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def format_pointer(tokens: Sequence[str]) -> str:
    """Build an RFC 6901 JSON Pointer from reference tokens."""
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def clone_json(value: Any) -> Any:
    """Return an independent copy of ``value`` after validating it as JSON.

    Unlike :func:`copy.deepcopy`, shared sub-objects are copied separately so
    later in-place edits cannot leak between them.  Cycles, non-string object
    keys, non-finite floats and non-JSON types raise :class:`JsonPatchError`.
    """
    try:
        return _clone(value, set())
    except RecursionError:
        raise JsonPatchError("value is nested too deeply") from None


def _clone(value: Any, active: set[int]) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number is not valid JSON: {value!r}")
        return value
    if not isinstance(value, (list, dict)):
        raise JsonPatchError(f"value of type {type(value).__name__} is not valid JSON")
    if id(value) in active:
        raise JsonPatchError("value contains a reference cycle")
    active.add(id(value))
    try:
        if isinstance(value, list):
            return [_clone(item, active) for item in value]
        result: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object keys must be strings, got {key!r}")
            result[key] = _clone(child, active)
        return result
    finally:
        active.discard(id(value))


def parse_patch(raw: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw JSON Patch document and return typed operations."""
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(raw).__name__}")
    return tuple(_parse_operation(entry, index) for index, entry in enumerate(raw))


def _parse_operation(entry: Any, index: int) -> PatchOperation:
    if not isinstance(entry, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(entry).__name__}", index)
    op = entry.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("missing 'op' member", index)
    if not isinstance(op, str) or op not in _OP_MEMBERS:
        raise JsonPatchError(
            f"unsupported op {op!r}; expected one of {', '.join(SUPPORTED_OPS)}", index
        )
    allowed = _OP_MEMBERS[op]
    unknown = sorted(str(key) for key in entry if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected members for {op!r}: {', '.join(unknown)}", index)
    missing = sorted(allowed.difference(entry))
    if missing:
        raise JsonPatchError(f"missing members for {op!r}: {', '.join(missing)}", index)
    try:
        return PatchOperation(
            op=op, path=parse_pointer(entry["path"]), value=entry.get("value", _MISSING)
        )
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any] | PatchOperation]) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the new document.

    ``patch`` may hold raw operation objects or :class:`PatchOperation`
    instances.  Operations are applied in order.  The input document is never
    mutated; if any operation fails, :class:`JsonPatchError` is raised and no
    result is produced.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = [
        entry if isinstance(entry, PatchOperation) else _parse_operation(entry, index)
        for index, entry in enumerate(patch)
    ]
    result = clone_json(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    value = clone_json(operation.value) if operation.op != "remove" else None
    path = operation.path
    pointer = format_pointer(path)
    if not path:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if operation.op == "test":
            _check_equal(document, value, pointer)
            return document
        return value
    parent = _resolve(document, path[:-1])
    token = path[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[token] = value
        elif token not in parent:
            raise JsonPatchError(f"path not found: {pointer!r}")
        elif operation.op == "remove":
            del parent[token]
        elif operation.op == "replace":
            parent[token] = value
        else:
            _check_equal(parent[token], value, pointer)
    elif isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if token == "-" else _array_index(token, len(parent) + 1, pointer)
            parent.insert(position, value)
        else:
            position = _array_index(token, len(parent), pointer)
            if operation.op == "remove":
                del parent[position]
            elif operation.op == "replace":
                parent[position] = value
            else:
                _check_equal(parent[position], value, pointer)
    else:
        raise JsonPatchError(f"cannot index into scalar at {format_pointer(path[:-1])!r}")
    return document


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        pointer = format_pointer(tokens[: depth + 1])
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), pointer)]
        else:
            raise JsonPatchError(f"cannot index into scalar at {pointer!r}")
    return current


def _array_index(token: str, limit: int, pointer: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    position = int(token)
    if position >= limit:
        raise JsonPatchError(f"array index {position} out of range in {pointer!r}")
    return position


def _check_equal(actual: Any, expected: Any, pointer: str) -> None:
    if not json_equal(actual, expected):
        raise JsonPatchError(f"test failed at {pointer!r}: {actual!r} != {expected!r}")


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values per RFC 6902 ``test`` semantics.

    Numbers compare numerically (``1 == 1.0``) but booleans never equal
    numbers, and container comparison is recursive.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if type(left) is not type(right):
        return False
    return left == right
