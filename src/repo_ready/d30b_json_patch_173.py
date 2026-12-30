"""RFC 6902 JSON Patch subset (variant d30b-173).

Supports the ``add``, ``remove``, ``replace`` and ``test`` operations with
RFC 6901 JSON Pointer paths. A patch is applied atomically: every operation
runs against a private deep copy of the document, so when any operation fails
the caller's document is left untouched and a :class:`PatchError` is raised.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PatchError",
    "PatchOperation",
    "SUPPORTED_OPS",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class PatchError(ValueError):
    """Raised for malformed patches or operations that cannot be applied."""

    def __init__(self, message: str, index: int | None = None) -> None:
        self.index = index
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)


@dataclass(frozen=True)
class PatchOperation:
    """A validated patch operation.

    ``tokens`` is the decoded JSON Pointer of ``path``; ``value`` is ``None``
    for ``remove`` (where it is unused).
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: Any = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode an RFC 6901 JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise PatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise PatchError(f"invalid '~' escape in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _validate_json(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchError(f"{where} contains a non-finite number: {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchError(f"{where} contains a non-string object key: {key!r}")
            _validate_json(item, where)
        return
    raise PatchError(f"{where} contains a non-JSON value of type {type(value).__name__}")


def _parse_operation(raw: Any, index: int) -> PatchOperation:
    if not isinstance(raw, Mapping):
        raise PatchError(f"must be an object, got {type(raw).__name__}", index)
    op = raw.get("op")
    if not isinstance(op, str):
        raise PatchError("missing or non-string 'op'", index)
    if op not in SUPPORTED_OPS:
        raise PatchError(f"unsupported op {op!r}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise PatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}", index)
    if "path" not in raw:
        raise PatchError("missing 'path'", index)
    path = raw["path"]
    try:
        tokens = parse_pointer(path)
    except PatchError as exc:
        raise PatchError(str(exc), index) from None
    value = None
    if op in _VALUE_OPS:
        if "value" not in raw:
            raise PatchError(f"missing 'value' for {op!r}", index)
        value = raw["value"]
        try:
            _validate_json(value, "value")
        except PatchError as exc:
            raise PatchError(str(exc), index) from None
    return PatchOperation(op=op, path=path, tokens=tokens, value=value)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a list of operation objects)."""
    if isinstance(patch, (str, bytes, bytearray, Mapping)) or not isinstance(
        patch, Sequence
    ):
        raise PatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_parse_operation(raw, index) for index, raw in enumerate(patch))


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    limit = len(container) if allow_end else len(container) - 1
    if token == "-":
        if allow_end:
            return len(container)
        raise PatchError("'-' is only valid as an 'add' target")
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    if index > limit:
        raise PatchError(f"array index {index} out of range (length {len(container)})")
    return index


def _resolve_parent(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens[:-1]:
        if isinstance(current, dict):
            if token not in current:
                raise PatchError(f"path segment {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise PatchError(f"cannot traverse into scalar at segment {token!r}")
    if not isinstance(current, (dict, list)):
        raise PatchError(f"target parent of {tokens[-1]!r} is not a container")
    return current


def _get(document: Any, tokens: tuple[str, ...]) -> Any:
    if not tokens:
        return document
    parent = _resolve_parent(document, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        return parent[key]
    return parent[_array_index(parent, key, allow_end=False)]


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
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, tokens = operation.op, operation.tokens
    if op == "test":
        if not _json_equal(_get(document, tokens), operation.value):
            raise PatchError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if op == "remove":
            raise PatchError("cannot remove the document root")
        return copy.deepcopy(operation.value)
    parent = _resolve_parent(document, tokens)
    key = tokens[-1]
    value = copy.deepcopy(operation.value)
    if isinstance(parent, dict):
        if op != "add" and key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        if op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif op == "add":
        parent.insert(_array_index(parent, key, allow_end=True), value)
    else:
        index = _array_index(parent, key, allow_end=False)
        if op == "remove":
            del parent[index]
        else:
            parent[index] = value
    return document


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the new document.

    The input document is never mutated. Operations run in order on a deep
    copy; the first failure raises :class:`PatchError` (carrying the failing
    operation's ``index``) and discards all partial changes.
    """
    try:
        _validate_json(document, "document")
    except PatchError as exc:
        raise PatchError(str(exc)) from None
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except PatchError as exc:
            raise PatchError(str(exc), index) from None
    return result
