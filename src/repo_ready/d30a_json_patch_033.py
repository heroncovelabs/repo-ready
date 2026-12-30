"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901 (``~0``/``~1`` escapes, ``-`` appends to arrays).
``apply_patch`` works on a deep copy of the document, so the input is never
mutated and any failure leaves the caller's data untouched (atomic rollback).

Inputs are validated strictly: only JSON values (``dict`` with ``str`` keys,
``list``, ``str``, ``int``, finite ``float``, ``bool``, ``None``) are accepted,
nesting is bounded by :data:`MAX_DEPTH`, and malformed operations raise
:class:`JsonPatchError` with the failing operation index.  Only the standard
library is used.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestFailure",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json",
]

MAX_DEPTH = 100
OPERATIONS = ("add", "remove", "replace", "test")

_MISSING: Any = object()
_VALUE_OPS = frozenset({"add", "replace", "test"})
_OP_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"(?:[^~]|~[01])*")
_MAX_INDEX_DIGITS = 18


class JsonPatchError(ValueError):
    """Raised for malformed patches, bad pointers, or inapplicable operations."""


class JsonPatchTestFailure(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is only meaningful for ``add``, ``replace`` and ``test``; for
    ``remove`` it is left as the sentinel ``_MISSING`` and must not be read.
    """

    op: str
    path: str
    value: Any = _MISSING

    def has_value(self) -> bool:
        return self.value is not _MISSING


def validate_json(value: Any, *, _depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is a bounded JSON value."""
    if _depth > MAX_DEPTH:
        raise JsonPatchError(f"JSON value nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise JsonPatchError("non-finite float is not a JSON value")
        return
    if isinstance(value, list):
        for item in value:
            validate_json(item, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(
                    f"object keys must be str, got {type(key).__name__}"
                )
            validate_json(item, _depth=_depth + 1)
        return
    raise JsonPatchError(f"unsupported JSON value type: {type(value).__name__}")


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"path must be str, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if _ESCAPE_RE.fullmatch(raw) is None:
            raise JsonPatchError(f"invalid escape in path token {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _operation_from(entry: Any, index: int) -> PatchOperation:
    if isinstance(entry, PatchOperation):
        op, path, value = entry.op, entry.path, entry.value
        if not isinstance(op, str):
            raise JsonPatchError(f"operation {index}: op must be str")
    elif isinstance(entry, Mapping):
        if any(not isinstance(k, str) for k in entry.keys()):
            raise JsonPatchError(f"operation {index}: member names must be str")
        unknown = set(entry.keys()) - _OP_KEYS
        if unknown:
            raise JsonPatchError(
                f"operation {index}: unknown member(s) {sorted(unknown)}"
            )
        if "op" not in entry or "path" not in entry:
            raise JsonPatchError(f"operation {index}: 'op' and 'path' are required")
        op, path = entry["op"], entry["path"]
        value = entry["value"] if "value" in entry else _MISSING
    else:
        raise JsonPatchError(
            f"operation {index}: must be a mapping or PatchOperation, "
            f"got {type(entry).__name__}"
        )

    if not isinstance(op, str) or op not in OPERATIONS:
        raise JsonPatchError(f"operation {index}: unsupported op {op!r}")
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index}: path must be str")
    try:
        parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index}: {exc}") from None

    if op in _VALUE_OPS:
        if value is _MISSING:
            raise JsonPatchError(f"operation {index}: '{op}' requires 'value'")
        try:
            validate_json(value)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    elif value is not _MISSING:
        raise JsonPatchError(f"operation {index}: 'remove' takes no 'value'")
    return PatchOperation(op=op, path=path, value=value)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch document (a sequence of operations) and freeze it."""
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    return tuple(_operation_from(entry, i) for i, entry in enumerate(patch))


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return False


def _index(token: str, length: int, *, allow_end: bool) -> int:
    """Resolve an array reference token to an integer index."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("'-' index is only valid for add")
    if _INDEX_RE.fullmatch(token) is None or len(token) > _MAX_INDEX_DIGITS:
        raise JsonPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = length if allow_end else length - 1
    if idx > limit:
        raise JsonPatchError(f"array index {idx} out of range")
    return idx


def _resolve_parent(doc: Any, tokens: tuple[str, ...]) -> tuple[Any, str]:
    """Walk all but the last token; return (container, last_token)."""
    current = doc
    for token in tokens[:-1]:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: missing key {token!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current), allow_end=False)]
        else:
            raise JsonPatchError("path descends into a scalar value")
    return current, tokens[-1]


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if op.op == "test":
            if not _json_equal(doc, op.value):
                raise JsonPatchTestFailure("test failed at root")
            return doc
        return copy.deepcopy(op.value)

    container, key = _resolve_parent(doc, tokens)

    if op.op == "test":
        target = _lookup(container, key)
        if not _json_equal(target, op.value):
            raise JsonPatchTestFailure(f"test failed at {op.path!r}")
    elif op.op == "add":
        if isinstance(container, dict):
            container[key] = copy.deepcopy(op.value)
        elif isinstance(container, list):
            idx = _index(key, len(container), allow_end=True)
            container.insert(idx, copy.deepcopy(op.value))
        else:
            raise JsonPatchError("add target parent is a scalar value")
    elif op.op == "replace":
        _lookup(container, key)
        if isinstance(container, dict):
            container[key] = copy.deepcopy(op.value)
        else:
            container[_index(key, len(container), allow_end=False)] = copy.deepcopy(op.value)
    elif op.op == "remove":
        _lookup(container, key)
        if isinstance(container, dict):
            del container[key]
        else:
            del container[_index(key, len(container), allow_end=False)]
    else:  # pragma: no cover - guarded by parse_patch
        raise JsonPatchError(f"unsupported op {op.op!r}")
    return doc


def _lookup(container: Any, key: str) -> Any:
    """Return the existing child ``key`` of ``container`` or raise."""
    if isinstance(container, dict):
        if key not in container:
            raise JsonPatchError(f"path not found: missing key {key!r}")
        return container[key]
    if isinstance(container, list):
        return container[_index(key, len(container), allow_end=False)]
    raise JsonPatchError("path target parent is a scalar value")


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a new document with ``patch`` applied in order.

    The input ``document`` and ``patch`` are not modified.  If any operation
    fails, :class:`JsonPatchError` (or its ``test`` subclass
    :class:`JsonPatchTestFailure`) is raised and no partial result escapes.
    """
    validate_json(document)
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, op in enumerate(operations):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({op.op}): {exc}") from None
    return working
