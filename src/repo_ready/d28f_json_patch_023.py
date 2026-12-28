"""Apply an RFC 6902 JSON Patch subset with atomic rollback (variant d28f-023).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; ``move`` and ``copy`` are rejected.  Paths are
RFC 6901 JSON Pointers (``""`` is the whole document, ``~0`` escapes ``~`` and
``~1`` escapes ``/``).

:func:`apply_patch` works on a deep copy of the document, so it is atomic: if
any operation fails, a :class:`JsonPatchError` is raised and the caller's
document is left exactly as it was.  Operations run in patch order, which
keeps the result deterministic.

Validation is strict: the patch must be a list of objects, each with a known
``op``, a string ``path`` and, for ``add``, ``replace`` and ``test``, a
``value``.  Documents and values must be JSON-compatible (``dict`` with string
keys, ``list``, ``str``, ``int``, finite ``float``, ``bool`` or ``None``).
Array indices must be decimal without leading zeros; ``-`` (append) is only
allowed for ``add``.  Members other than ``op``, ``path`` and ``value`` are
ignored, as RFC 6902 requires.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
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

_VALUE_OPS = frozenset({"add", "replace", "test"})


class JsonPatchError(ValueError):
    """Raised for a malformed patch or an operation that cannot be applied.

    ``index`` is the position of the offending operation, or ``None`` when the
    problem is with the patch or document as a whole.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path {path!r} must be empty or start with '/'")
    tokens = []
    for raw in path[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"path {path!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: list[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order."""
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        if not isinstance(record, Mapping):
            raise JsonPatchError(
                f"must be an object, got {type(record).__name__}", index
            )
        op = record.get("op")
        if op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {op!r}", index)
        if "path" not in record:
            raise JsonPatchError("missing 'path'", index)
        try:
            tokens = parse_pointer(record["path"])
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
        value = None
        if op in _VALUE_OPS:
            if "value" not in record:
                raise JsonPatchError(f"'{op}' requires a 'value'", index)
            value = record["value"]
            try:
                _check_json(value, "value")
            except JsonPatchError as exc:
                raise JsonPatchError(str(exc), index) from None
        operations.append(PatchOperation(op, record["path"], tokens, value))
    return tuple(operations)


def apply_patch(document: Any, patch: list[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never modified.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails, in which case no change is visible to the caller.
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


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if operation.op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, operation.tokens[:-1], operation.path)
    key = operation.tokens[-1]
    if operation.op == "test":
        _test(_child(parent, key, operation.path), operation)
    elif operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value), operation.path)
    elif operation.op == "remove":
        _remove(parent, key, operation.path)
    else:
        _child(parent, key, operation.path)
        _set(parent, key, copy.deepcopy(operation.value), operation.path)
    return document


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        target = _child(target, token, path)
    return target


def _child(container: Any, token: str, path: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"path {path!r}: member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, path, allow_end=False)]
    raise JsonPatchError(f"path {path!r}: cannot index into a scalar")


def _array_index(array: list[Any], token: str, path: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"path {path!r}: '-' is only valid for 'add'")
    leading_zero = len(token) > 1 and token.startswith("0")
    if not token.isascii() or not token.isdigit() or leading_zero:
        raise JsonPatchError(f"path {path!r}: invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"path {path!r}: index {index} out of range")
    return index


def _add(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, list):
        parent.insert(_array_index(parent, key, path, allow_end=True), value)
    elif isinstance(parent, dict):
        parent[key] = value
    else:
        raise JsonPatchError(f"path {path!r}: cannot add to a scalar")


def _remove(parent: Any, key: str, path: str) -> None:
    if isinstance(parent, list):
        del parent[_array_index(parent, key, path, allow_end=False)]
    else:
        _child(parent, key, path)
        del parent[key]


def _set(parent: Any, key: str, value: Any, path: str) -> None:
    if isinstance(parent, list):
        parent[_array_index(parent, key, path, allow_end=False)] = value
    else:
        parent[key] = value


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at path {operation.path!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare as JSON values: booleans never equal numbers, 1 equals 1.0."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    numbers = (int, float)
    if isinstance(left, numbers) and isinstance(right, numbers):
        return left == right
    return type(left) is type(right) and left == right


def _check_json(value: Any, label: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, label)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{label} has a non-string key {key!r}")
            _check_json(item, label)
        return
    raise JsonPatchError(f"{label} contains a non-JSON {type(value).__name__}")
