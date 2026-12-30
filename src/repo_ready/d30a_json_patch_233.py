"""Apply a subset of RFC 6902 JSON Patch with atomic rollback.

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document and
every other pointer starts with ``/``; ``~0`` and ``~1`` decode to ``~`` and
``/`` and any other ``~`` escape is rejected.

Validation is strict:

* A patch is a list (or tuple) of operation objects.  Each object must hold a
  string ``op`` and ``path``; ``add``, ``replace`` and ``test`` also require
  ``value`` while ``remove`` forbids it.  Unknown members are rejected.
* Documents and values must be JSON data: ``None``, ``bool``, ``int``, finite
  ``float``, ``str``, ``list`` and ``dict`` with string keys.  Cyclic
  containers are rejected.
* Array indices must be ``0`` or a decimal number without leading zeros.
  ``-`` (the end of an array) is only valid as the last token of ``add``.

The patch is applied to a deep copy of the document, so the input is never
mutated.  If any operation fails, :class:`JsonPatchError` is raised and the
partially patched copy is discarded: either every operation applies or the
caller keeps the original document unchanged.

``test`` compares values by JSON semantics: numbers compare numerically
(``1 == 1.0``) but booleans never equal numbers, and object member order is
irrelevant.  Object member order in results follows insertion order, so
output is deterministic.

Only the Python standard library is used.
"""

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

OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch, pointer or document is invalid or cannot apply."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its decoded reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def _validate_json(value: Any, where: str, active: frozenset[int] = frozenset()) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} holds a non-finite number: {value!r}")
        return
    if isinstance(value, (list, dict)):
        if id(value) in active:
            raise JsonPatchError(f"{where} contains a cyclic reference")
        active = active | {id(value)}
        if isinstance(value, list):
            for item in value:
                _validate_json(item, where, active)
        else:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise JsonPatchError(f"{where} has a non-string object key: {key!r}")
                _validate_json(item, where, active)
        return
    raise JsonPatchError(f"{where} holds a non-JSON value of type {type(value).__name__}")


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(raw, Mapping):
            raise JsonPatchError(f"{where} must be an object, got {type(raw).__name__}")
        op = raw.get("op")
        if not isinstance(op, str) or op not in OPERATIONS:
            raise JsonPatchError(f"{where} has unsupported op: {op!r}")
        allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
        unknown = sorted(str(key) for key in raw if key not in allowed)
        if unknown:
            raise JsonPatchError(f"{where} ({op}) has unexpected members: {unknown}")
        if "path" not in raw:
            raise JsonPatchError(f"{where} is missing 'path'")
        path = raw["path"]
        try:
            tokens = parse_pointer(path)
        except JsonPatchError as exc:
            raise JsonPatchError(f"{where}: {exc}") from None
        value = None
        if op in _VALUE_OPS:
            if "value" not in raw:
                raise JsonPatchError(f"{where} ({op}) is missing 'value'")
            value = raw["value"]
            _validate_json(value, f"{where} value")
        operations.append(PatchOperation(op=op, path=path, tokens=tokens, value=value))
    return tuple(operations)


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    return type(left) is type(right) and left == right


def _array_index(token: str, size: int, *, allow_end: bool, path: str) -> int:
    if allow_end and token == "-":
        return size
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in path {path!r}")
    index = int(token)
    limit = size if allow_end else size - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in path {path!r}")
    return index


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    target = document
    for token in tokens:
        if isinstance(target, dict):
            if token not in target:
                raise JsonPatchError(f"path {path!r} does not exist")
            target = target[token]
        elif isinstance(target, list):
            target = target[_array_index(token, len(target), allow_end=False, path=path)]
        else:
            raise JsonPatchError(f"path {path!r} traverses a non-container value")
    return target


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    op, path, tokens = operation.op, operation.path, operation.tokens
    if op == "test":
        if not _json_equal(_resolve(document, tokens, path), operation.value):
            raise JsonPatchError(f"test failed at path {path!r}")
        return document
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return copy.deepcopy(operation.value)
    parent = _resolve(document, tokens[:-1], path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if op != "add" and key not in parent:
            raise JsonPatchError(f"path {path!r} does not exist")
        if op == "remove":
            del parent[key]
        else:
            parent[key] = copy.deepcopy(operation.value)
    elif isinstance(parent, list):
        index = _array_index(key, len(parent), allow_end=op == "add", path=path)
        if op == "add":
            parent.insert(index, copy.deepcopy(operation.value))
        elif op == "remove":
            del parent[index]
        else:
            parent[index] = copy.deepcopy(operation.value)
    else:
        raise JsonPatchError(f"path {path!r} traverses a non-container value")
    return document


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; raise without side effects on failure."""
    _validate_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return result
