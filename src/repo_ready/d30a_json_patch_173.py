"""Apply a subset of RFC 6902 JSON Patch (variant d30a-173).

Pure standard library.  Supported operations are ``add``, ``remove``,
``replace`` and ``test``; ``move`` and ``copy`` are rejected.  A patch is a
list of operation mappings such as::

    [
        {"op": "test", "path": "/name", "value": "demo"},
        {"op": "replace", "path": "/tags/0", "value": "stable"},
        {"op": "add", "path": "/tags/-", "value": "new"},
        {"op": "remove", "path": "/draft"},
    ]

Validation is strict:

- every operation must be a mapping with a string ``op`` and ``path``;
  ``add``, ``replace`` and ``test`` need a ``value`` and ``remove`` must not
  have one; any other member is an error;
- paths are RFC 6901 JSON Pointers: empty (the whole document) or ``/``
  separated tokens where ``~`` may only appear as ``~0`` or ``~1``;
- array indexes are ``0`` or a decimal without leading zeros; ``-`` (the end
  of the array) is accepted by ``add`` only;
- documents and values must be JSON data: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with string keys.

:func:`apply_patch` is atomic: it works on a deep copy, so when any
operation fails a :class:`JsonPatchError` is raised and the caller's
document is left exactly as it was.  Object key order is preserved and a
newly added key is placed last, so results are deterministic.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: Final = frozenset({"add", "remove", "replace", "test"})

_TOKEN_RE: Final = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_MISSING: Final = object()


class JsonPatchError(ValueError):
    """Raised for a malformed patch, pointer or document, or a failed operation."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` is the decoded JSON Pointer; ``value`` is ``None`` for
    ``remove`` (check ``op`` rather than ``value`` to tell them apart).
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(path: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if not _TOKEN_RE.fullmatch(raw):
            raise JsonPatchError(f"invalid '~' escape in path {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(index, item) for index, item in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched deep copy of ``document``; the input is never modified.

    Raises :class:`JsonPatchError` if the patch is malformed or any operation
    fails, in which case no change is visible to the caller.
    """
    operations = parse_patch(patch)
    _check_json(document, "document")
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return result


def _parse_operation(index: int, item: Any) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(item, Mapping):
        raise JsonPatchError(f"{where} must be an object, got {type(item).__name__}")
    op = item.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"{where} is missing 'op'")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{where} has unsupported op {op!r}")
    if "path" not in item:
        raise JsonPatchError(f"{where} is missing 'path'")
    try:
        tokens = parse_pointer(item["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from None

    allowed = {"op", "path"} if op == "remove" else {"op", "path", "value"}
    unknown = sorted(str(key) for key in item if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{where} has unexpected members: {', '.join(unknown)}")
    if op == "remove":
        return PatchOperation(op, item["path"], tokens)
    if "value" not in item:
        raise JsonPatchError(f"{where} ({op}) is missing 'value'")
    value = item["value"]
    _check_json(value, f"{where} value")
    return PatchOperation(op, item["path"], tokens, copy.deepcopy(value))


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
    raise JsonPatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, tokens = operation.op, operation.tokens
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if op == "test":
            _test(document, operation.value)
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} does not exist")
        if op == "remove":
            del parent[key]
        elif op == "test":
            _test(parent[key], operation.value)
        else:
            parent[key] = value
    elif isinstance(parent, list):
        if op == "add":
            position = len(parent) if key == "-" else _index(key, len(parent) + 1)
            parent.insert(position, value)
        else:
            position = _index(key, len(parent))
            if op == "remove":
                del parent[position]
            elif op == "test":
                _test(parent[position], operation.value)
            else:
                parent[position] = value
    else:
        raise JsonPatchError(f"cannot address {key!r} inside a {type(parent).__name__}")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"member {token!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            target = target[_index(token, len(target))]
        else:
            raise JsonPatchError(f"cannot address {token!r} inside a {type(target).__name__}")
    return target


def _index(token: str, limit: int) -> int:
    """Parse an array index token that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    if position >= limit:
        raise JsonPatchError(f"array index {position} is out of range")
    return position


def _test(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"test failed: {actual!r} != {expected!r}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; booleans never equal numbers, ints equal floats by value."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
