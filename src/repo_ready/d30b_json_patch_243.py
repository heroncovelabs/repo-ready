"""Apply an RFC 6902 JSON Patch subset (variant d30b-243).

Pure standard library.  :func:`apply_patch` takes a JSON document and a
sequence of operation mappings, each with:

- ``op``: one of ``add``, ``remove``, ``replace`` or ``test``, required;
- ``path``: an RFC 6901 JSON Pointer string, required;
- ``value``: a JSON value, required for ``add``, ``replace`` and ``test``
  and forbidden for ``remove``.

Validation is strict: unknown members, non-string keys, tuples, sets,
non-finite floats, cyclic containers, malformed pointers and array indexes
with leading zeros, signs or non-ASCII digits are all rejected with
:class:`JsonPatchError`.  The ``-`` index is accepted only by ``add`` to
append to an array.

Patches are atomic: operations run in order against a deep copy of the
document, so a failing operation raises and leaves the caller's document
untouched.  ``test`` compares by JSON semantics, so ``true`` never equals
``1`` while ``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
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
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised for a malformed patch, pointer or document, or a failed operation."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated operation; ``tokens`` is the unescaped ``path``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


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
        if _BAD_ESCAPE.search(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def parse_patch(operations: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate raw operation mappings into :class:`PatchOperation` records."""
    if isinstance(operations, (str, bytes)) or not isinstance(operations, Sequence):
        raise JsonPatchError("patch must be a sequence of operation mappings")
    return tuple(_parse_operation(index, raw) for index, raw in enumerate(operations))


def apply_patch(document: Any, operations: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never mutated."""
    _validate_json(document, "document")
    patch = parse_patch(operations)
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _parse_operation(index: int, raw: Any) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{where}: must be a mapping, got {type(raw).__name__}")
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"{where}: missing 'op'")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"{where}: unsupported op {op!r}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{where}: unexpected members {unknown}")
    path = raw.get("path", _MISSING)
    if path is _MISSING:
        raise JsonPatchError(f"{where}: missing 'path'")
    try:
        tokens = parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None
    if op not in _VALUE_OPERATIONS:
        return PatchOperation(op=op, path=path, tokens=tokens)
    value = raw.get("value", _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"{where}: missing 'value' for {op!r}")
    _validate_json(value, f"{where} value")
    return PatchOperation(op=op, path=path, tokens=tokens, value=copy.deepcopy(value))


def _validate_json(value: Any, where: str, active: frozenset[int] = frozenset()) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r}")
        return
    if not isinstance(value, (list, dict)):
        raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")
    if id(value) in active:
        raise JsonPatchError(f"{where}: cyclic container")
    active = active | {id(value)}
    if isinstance(value, list):
        for item in value:
            _validate_json(item, where, active)
        return
    for key, item in value.items():
        if not isinstance(key, str):
            raise JsonPatchError(f"{where}: object key {key!r} is not a string")
        _validate_json(item, where, active)


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        return _apply_to_root(document, operation)
    parent = _resolve(document, operation.tokens[:-1])
    token = operation.tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, token, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, token, operation)
    else:
        raise JsonPatchError("parent is not a container")
    return document


def _apply_to_root(document: Any, operation: PatchOperation) -> Any:
    if operation.op in ("add", "replace"):
        return copy.deepcopy(operation.value)
    if operation.op == "remove":
        raise JsonPatchError("cannot remove the document root")
    _check_equal(document, operation.value)
    return document


def _apply_to_object(parent: dict[str, Any], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"member {key!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[key], operation.value)


def _apply_to_array(parent: list[Any], token: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        index = len(parent) if token == "-" else _array_index(token, len(parent) + 1)
        parent.insert(index, copy.deepcopy(operation.value))
        return
    index = _array_index(token, len(parent))
    if operation.op == "remove":
        del parent[index]
    elif operation.op == "replace":
        parent[index] = copy.deepcopy(operation.value)
    else:
        _check_equal(parent[index], operation.value)


def _array_index(token: str, limit: int) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current))]
        else:
            raise JsonPatchError(f"cannot traverse into {type(current).__name__} at {token!r}")
    return current


def _check_equal(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"test failed: {actual!r} != {expected!r}")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    return type(left) is type(right) and left == right
