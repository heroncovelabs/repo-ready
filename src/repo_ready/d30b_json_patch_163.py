"""Apply a strict subset of RFC 6902 JSON Patch (variant d30b-163).

``apply_patch(document, patch)`` applies the ``add``, ``remove``, ``replace``
and ``test`` operations, in order, to a copy of ``document`` and returns the
patched copy.  The input document is never mutated: if any operation fails the
whole patch is abandoned and :class:`JsonPatchError` is raised, so a failed
patch leaves no partial changes behind (atomic rollback).

Validation is strict:

* the patch is a list (or tuple) of operation records; a bare string, a
  mapping or any other iterable is refused;
* each record is a mapping holding exactly ``op`` and ``path`` plus ``value``
  for ``add``, ``replace`` and ``test``; unknown or missing members are
  refused, as is ``value`` on ``remove``;
* ``path`` is an RFC 6901 JSON Pointer: ``""`` (the whole document) or
  ``/``-separated tokens where ``~`` must be followed by ``0`` or ``1``;
* array indices are ``0`` or a decimal number without leading zeros (ASCII
  digits only); ``-`` names the end of an array and is valid only for ``add``;
* documents and values hold only JSON types: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.
  Cyclic structures are refused.

``test`` compares with JSON semantics: numbers compare by value, but booleans
never equal numbers, and object member order is irrelevant.  Removing the
whole document (``remove`` with path ``""``) is refused.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS = ("add", "remove", "replace", "test")
_VALUE_OPERATIONS = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"pointer must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"pointer {path!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(path):
        raise JsonPatchError(f"pointer {path!r} has an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in path[1:].split("/")
    )


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate raw patch records and return them as :class:`PatchOperation`."""
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError(
            f"patch must be a list of operations, got {type(patch).__name__}"
        )
    return tuple(_parse_record(index, record) for index, record in enumerate(patch))


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a patched copy of ``document``; the original is never modified."""
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result


def _parse_record(index: int, record: Any) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(record, Mapping):
        raise JsonPatchError(f"{where} must be a mapping, got {type(record).__name__}")
    op = record.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"{where} is missing 'op'")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"{where} has unsupported op {op!r}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPERATIONS else {"op", "path"}
    unknown = sorted(repr(key) for key in record if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{where} ({op}) has unexpected members: {', '.join(unknown)}")
    if "path" not in record:
        raise JsonPatchError(f"{where} ({op}) is missing 'path'")
    try:
        tokens = parse_pointer(record["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where} ({op}): {exc}") from None
    value = None
    if op in _VALUE_OPERATIONS:
        if "value" not in record:
            raise JsonPatchError(f"{where} ({op}) is missing 'value'")
        value = record["value"]
        _check_json(value, f"{where} ({op}) value")
    return PatchOperation(op=op, path=record["path"], tokens=tokens, value=value)


def _check_json(value: Any, where: str, active: frozenset[int] = frozenset()) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} holds a non-finite number {value!r}")
        return
    if not isinstance(value, (list, dict)):
        raise JsonPatchError(f"{where} holds a non-JSON value of type {type(value).__name__}")
    if id(value) in active:
        raise JsonPatchError(f"{where} is cyclic")
    active = active | {id(value)}
    if isinstance(value, list):
        for item in value:
            _check_json(item, where, active)
        return
    for key, item in value.items():
        if not isinstance(key, str):
            raise JsonPatchError(f"{where} has a non-string object key {key!r}")
        _check_json(item, where, active)


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, tokens = operation.op, operation.tokens
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if op == "test":
            _test(document, operation)
            return document
        return copy.deepcopy(operation.value)

    parent = document
    for depth, token in enumerate(tokens[:-1]):
        parent = _child(parent, token, tokens[: depth + 1])
    last = tokens[-1]

    if op == "test":
        _test(_child(parent, last, tokens), operation)
        return document
    if isinstance(parent, dict):
        if op != "add" and last not in parent:
            raise JsonPatchError(f"member {_pointer(tokens)!r} does not exist")
        if op == "remove":
            del parent[last]
        else:
            parent[last] = copy.deepcopy(operation.value)
        return document
    if isinstance(parent, list):
        if op == "add":
            position = len(parent) if last == "-" else _index(last, len(parent) + 1, tokens)
            parent.insert(position, copy.deepcopy(operation.value))
        elif op == "remove":
            del parent[_index(last, len(parent), tokens)]
        else:
            parent[_index(last, len(parent), tokens)] = copy.deepcopy(operation.value)
        return document
    raise JsonPatchError(f"parent of {_pointer(tokens)!r} is not a container")


def _child(container: Any, token: str, tokens: tuple[str, ...]) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {_pointer(tokens)!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), tokens)]
    raise JsonPatchError(f"cannot descend into a scalar at {_pointer(tokens)!r}")


def _index(token: str, limit: int, tokens: tuple[str, ...]) -> int:
    """Parse an array index that must be below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {_pointer(tokens)!r}")
    index = int(token)
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range in {_pointer(tokens)!r}")
    return index


def _test(actual: Any, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"value at {operation.path!r} does not match")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    return left is None and right is None


def _pointer(tokens: tuple[str, ...]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)
