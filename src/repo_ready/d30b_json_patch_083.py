"""Atomic RFC 6902 JSON Patch subset (variant d30b-083).

``apply_patch`` applies the ``add``, ``remove``, ``replace`` and ``test``
operations, in order, to a deep copy of a JSON document.  If any operation
fails, a :class:`JsonPatchError` is raised and the caller's document is left
untouched, so a patch is applied entirely or not at all.

Validation is deliberately stricter than the RFC:

- an operation object may only hold the members its ``op`` defines (the RFC
  says unknown members are ignored; here they are refused as likely typos);
- ``move`` and ``copy`` are refused as unsupported;
- documents and values must be plain JSON: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys;
- removing the whole document (path ``""``) is refused.

``test`` compares with JSON semantics: ``1`` equals ``1.0`` but ``true`` never
equals ``1``, and object key order is irrelevant.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_APPEND = "-"


class JsonPatchError(ValueError):
    """A malformed patch, pointer or document, or an operation that failed.

    ``index`` is the position of the offending operation, or ``None`` when
    the problem is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


class _Missing:
    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()
"""Sentinel for :attr:`PatchOperation.value` on ``remove`` operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated operation, as produced by :func:`parse_patch`."""

    op: str
    path: str
    value: object = MISSING

    @property
    def tokens(self) -> tuple[str, ...]:
        """The decoded reference tokens of ``path``."""
        return parse_pointer(self.path)


def parse_pointer(pointer: object) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has a '~' not followed by '0' or '1'")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/"))


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a patch document (a list of operation objects)."""
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def apply_patch(document: object, patch: object) -> object:
    """Return a patched deep copy of ``document``; never mutates the input.

    The whole patch is validated before any operation runs.  On failure a
    :class:`JsonPatchError` is raised and no partial result escapes.
    """
    operations = parse_patch(patch)
    _check_json(document, "document")
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(raw: object, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"must be an object, got {type(raw).__name__}", index)
    op = raw.get("op")
    if not isinstance(op, str):
        raise JsonPatchError("'op' must be a string", index)
    if op not in SUPPORTED_OPS:
        raise JsonPatchError(f"unsupported op {op!r}; expected one of {', '.join(SUPPORTED_OPS)}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise JsonPatchError("missing 'path'", index)
    try:
        tokens = parse_pointer(raw["path"])
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op == "remove":
        if not tokens:
            raise JsonPatchError("cannot remove the whole document", index)
        return PatchOperation(op, raw["path"])
    if "value" not in raw:
        raise JsonPatchError(f"missing 'value' for {op!r}", index)
    try:
        _check_json(raw["value"], "value")
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op, raw["path"], copy.deepcopy(raw["value"]))


def _check_json(value: object, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} holds a non-finite number {value!r}")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has a non-string key {key!r}")
            _check_json(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where} holds a non-JSON value of type {type(value).__name__}")


def _apply_operation(document: object, operation: PatchOperation) -> object:
    if not operation.tokens:
        if operation.op == "test":
            _expect_equal(document, operation)
            return document
        return copy.deepcopy(operation.value)
    parent = _resolve(document, operation.tokens[:-1], operation.path)
    last = operation.tokens[-1]
    if isinstance(parent, dict):
        _apply_to_object(parent, last, operation)
    elif isinstance(parent, list):
        _apply_to_array(parent, last, operation)
    else:
        raise JsonPatchError(f"path {operation.path!r} has a parent that is not a container")
    return document


def _apply_to_object(parent: dict[str, object], key: str, operation: PatchOperation) -> None:
    if operation.op == "add":
        parent[key] = copy.deepcopy(operation.value)
        return
    if key not in parent:
        raise JsonPatchError(f"path {operation.path!r} does not exist")
    if operation.op == "remove":
        del parent[key]
    elif operation.op == "replace":
        parent[key] = copy.deepcopy(operation.value)
    else:
        _expect_equal(parent[key], operation)


def _apply_to_array(parent: list[object], token: str, operation: PatchOperation) -> None:
    if operation.op == "add" and token == _APPEND:
        parent.append(copy.deepcopy(operation.value))
        return
    position = _array_index(token, operation.path)
    limit = len(parent) if operation.op == "add" else len(parent) - 1
    if position > limit:
        raise JsonPatchError(f"path {operation.path!r} index {position} is out of range")
    if operation.op == "add":
        parent.insert(position, copy.deepcopy(operation.value))
    elif operation.op == "remove":
        del parent[position]
    elif operation.op == "replace":
        parent[position] = copy.deepcopy(operation.value)
    else:
        _expect_equal(parent[position], operation)


def _resolve(document: object, tokens: tuple[str, ...], path: str) -> object:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {path!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            position = _array_index(token, path)
            if position >= len(current):
                raise JsonPatchError(f"path {path!r} index {position} is out of range")
            current = current[position]
        else:
            raise JsonPatchError(f"path {path!r} traverses a non-container value")
    return current


def _array_index(token: str, path: str) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"path {path!r} has an invalid array index {token!r}")
    return int(token)


def _expect_equal(actual: object, operation: PatchOperation) -> None:
    if not _json_equal(actual, operation.value):
        raise JsonPatchError(f"test failed at path {operation.path!r}")


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
