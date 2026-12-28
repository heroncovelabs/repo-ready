"""JSON Patch (RFC 6902) subset: ``add``, ``remove``, ``replace`` and ``test``.

``apply_patch`` validates the whole patch up front, then applies every
operation to a deep copy of the document.  If any operation fails, the copy is
discarded and the caller's document is left untouched, so a patch is applied
atomically: either all operations succeed or none take effect.

Validation is strict: operations must be mappings with exactly the members
their ``op`` requires, paths must be valid JSON Pointers (RFC 6901), and
documents and values must be plain JSON data (``dict`` with ``str`` keys,
``list``, ``str``, ``int``, finite ``float``, ``bool`` or ``None``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_REQUIRED_MEMBERS = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JsonPatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation.

    ``tokens`` is the decoded JSON Pointer; ``value`` is ``None`` for
    ``remove``.
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode a JSON Pointer into its reference tokens.

    ``""`` refers to the whole document and yields ``()``.  Raises
    ``JsonPatchError`` for non-strings, pointers not starting with ``/`` and
    invalid ``~`` escapes.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("path must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid '~' escape in path: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order.

    Raises ``JsonPatchError`` naming the index of the first malformed
    operation.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a sequence of operations")
    return tuple(_parse_operation(index, item) for index, item in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a new document with ``patch`` applied to ``document``.

    ``document`` is never mutated.  Raises ``JsonPatchTestFailed`` when a
    ``test`` operation fails and ``JsonPatchError`` for any other failure; in
    both cases no partial result is produced.
    """
    _validate_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchTestFailed as exc:
            raise JsonPatchTestFailed(f"operation {index}: {exc}") from None
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result


def _parse_operation(index: int, item: object) -> PatchOperation:
    if not isinstance(item, Mapping):
        raise JsonPatchError(f"operation {index}: must be a mapping")
    op = item.get("op")
    if not isinstance(op, str):
        raise JsonPatchError(f"operation {index}: 'op' must be a string")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {index}: unsupported op {op!r}")
    required = _REQUIRED_MEMBERS[op]
    keys = set(item)
    missing = sorted(required - keys)
    if missing:
        raise JsonPatchError(f"operation {index}: missing member(s) {missing}")
    unexpected = sorted(str(key) for key in keys - required)
    if unexpected:
        raise JsonPatchError(f"operation {index}: unexpected member(s) {unexpected}")
    try:
        tokens = parse_pointer(item["path"])
        value = item.get("value")
        if "value" in required:
            _validate_json(value, "value")
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index}: {exc}") from None
    if op == "remove" and not tokens:
        raise JsonPatchError(f"operation {index}: cannot remove the document root")
    return PatchOperation(op=op, path=item["path"], tokens=tokens, value=copy.deepcopy(value))


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "test":
            _check_equal(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, operation.tokens[:-1], operation.path)
    key = operation.tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = copy.deepcopy(operation.value)
            return document
        if key not in parent:
            raise JsonPatchError(f"path does not exist: {operation.path!r}")
        if operation.op == "remove":
            del parent[key]
        elif operation.op == "replace":
            parent[key] = copy.deepcopy(operation.value)
        else:
            _check_equal(parent[key], operation)
        return document
    if isinstance(parent, list):
        if operation.op == "add":
            position = len(parent) if key == "-" else _array_index(key, operation.path)
            if position > len(parent):
                raise JsonPatchError(f"array index out of range: {operation.path!r}")
            parent.insert(position, copy.deepcopy(operation.value))
            return document
        position = _array_index(key, operation.path)
        if position >= len(parent):
            raise JsonPatchError(f"array index out of range: {operation.path!r}")
        if operation.op == "remove":
            del parent[position]
        elif operation.op == "replace":
            parent[position] = copy.deepcopy(operation.value)
        else:
            _check_equal(parent[position], operation)
        return document
    raise JsonPatchError(f"parent is not a container: {operation.path!r}")


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path does not exist: {path!r}")
            current = current[token]
        elif isinstance(current, list):
            position = _array_index(token, path)
            if position >= len(current):
                raise JsonPatchError(f"array index out of range: {path!r}")
            current = current[position]
        else:
            raise JsonPatchError(f"path does not exist: {path!r}")
    return current


def _array_index(token: str, path: str) -> int:
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r} in path {path!r}")
    return int(token)


def _check_equal(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchTestFailed(f"test failed at {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return type(left) is type(right) and left == right


def _validate_json(value: Any, label: str, ancestors: frozenset[int] = frozenset()) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if not isinstance(value, (list, dict)):
        raise JsonPatchError(f"{label} contains unsupported type {type(value).__name__}")
    if id(value) in ancestors:
        raise JsonPatchError(f"{label} contains a cyclic reference")
    ancestors = ancestors | {id(value)}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise JsonPatchError(f"{label} contains a non-string object key")
        children = value.values()
    else:
        children = value
    for child in children:
        _validate_json(child, label, ancestors)
