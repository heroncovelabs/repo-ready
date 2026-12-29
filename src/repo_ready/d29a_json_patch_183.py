"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901 (``~0`` / ``~1`` escapes, ``-`` appends to arrays).
``move`` and ``copy`` are rejected as unsupported.

Public API
----------
``PatchOperation``
    Frozen, validated dataclass describing one operation.
``parse_patch(records)``
    Validate a list of raw operation dicts and return a tuple of
    :class:`PatchOperation`.
``apply_patch(document, operations)``
    Apply operations in order to a deep copy of ``document`` and return the
    new document.  The input is never mutated.  If any operation fails the
    whole patch is abandoned (atomic): the copy is discarded and a
    :class:`JsonPatchError` is raised, so no partial result escapes.

Values are restricted to JSON data: ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.  Nesting is
limited to :data:`MAX_DEPTH` levels.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Union

__all__ = [
    "MAX_DEPTH",
    "SUPPORTED_OPERATIONS",
    "JsonPatchError",
    "JsonPatchTestFailed",
    "PatchOperation",
    "UNSET",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH = 256
SUPPORTED_OPERATIONS = ("add", "remove", "replace", "test")

_RECORD_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_POINTER_TOKEN_RE = re.compile(r"(?:[^~]|~[01])*")


class _Unset:
    """Sentinel type meaning 'no value member was given'."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()

JsonValue = Union[None, bool, int, float, str, list, dict]


class JsonPatchError(ValueError):
    """Invalid patch, invalid input, or a failed operation.

    ``index`` is the zero-based position of the failing operation when the
    error comes from applying a patch, otherwise ``None``.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class JsonPatchTestFailed(JsonPatchError):
    """A ``test`` operation compared unequal to the target value."""


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _check_json_value(value: object, where: str, depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is plain JSON data."""
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r}")
        return
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise JsonPatchError(f"{where}: string is not valid Unicode") from exc
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _check_json_value(item, f"{where}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(
                    f"{where}: object key {key!r} is not a string"
                )
            _check_json_value(item, f"{where}.{key}", depth + 1)
        return
    raise JsonPatchError(
        f"{where}: unsupported type {type(value).__name__}"
    )


def _clone(value: JsonValue) -> JsonValue:
    """Deep-copy a value that has already passed :func:`_check_json_value`."""
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def _json_equal(a: object, b: object) -> bool:
    """Structural JSON equality; booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    return False


def parse_pointer(pointer: object) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(
            f"path must be a string, not {type(pointer).__name__}"
        )
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"invalid JSON pointer {pointer!r}: must start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _POINTER_TOKEN_RE.fullmatch(raw) is None:
            raise JsonPatchError(
                f"invalid JSON pointer {pointer!r}: bad '~' escape in {raw!r}"
            )
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _parse_index(token: str, where: str) -> int:
    if _INDEX_RE.fullmatch(token) is None:
        raise JsonPatchError(f"{where}: {token!r} is not a valid array index")
    return int(token)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    left as :data:`UNSET` for ``remove``.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise JsonPatchError(
                f"op must be a string, not {type(self.op).__name__}"
            )
        if self.op not in SUPPORTED_OPERATIONS:
            raise JsonPatchError(f"unsupported operation {self.op!r}")
        parse_pointer(self.path)
        needs_value = self.op != "remove"
        if needs_value:
            if self.value is UNSET:
                raise JsonPatchError(f"{self.op} operation requires a value")
            _check_json_value(self.value, f"{self.op} value")
        elif self.value is not UNSET:
            raise JsonPatchError("remove operation must not have a value")


def _operation_from_record(record: object, position: int) -> PatchOperation:
    where = f"operation {position}"
    if not isinstance(record, dict):
        raise JsonPatchError(
            f"{where}: must be an object, not {type(record).__name__}"
        )
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchError(f"{where}: member name {key!r} is not a string")
    unknown = sorted(set(record) - _RECORD_KEYS)
    if unknown:
        raise JsonPatchError(f"{where}: unknown member(s) {', '.join(unknown)}")
    if "op" not in record:
        raise JsonPatchError(f"{where}: missing 'op'")
    if "path" not in record:
        raise JsonPatchError(f"{where}: missing 'path'")
    try:
        return PatchOperation(
            op=record["op"],
            path=record["path"],
            value=record.get("value", UNSET),
        )
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where}: {exc}") from exc


def _normalize(operations: object) -> tuple[PatchOperation, ...]:
    if not isinstance(operations, (list, tuple)):
        raise JsonPatchError(
            f"operations must be a list or tuple, not {type(operations).__name__}"
        )
    result = []
    for position, item in enumerate(operations):
        if isinstance(item, PatchOperation):
            result.append(item)
        else:
            result.append(_operation_from_record(item, position))
    return tuple(result)


def parse_patch(records: object) -> tuple[PatchOperation, ...]:
    """Validate raw operation records and return them as typed operations."""
    if not isinstance(records, (list, tuple)):
        raise JsonPatchError(
            f"patch must be a list of operations, not {type(records).__name__}"
        )
    return tuple(
        _operation_from_record(record, position)
        for position, record in enumerate(records)
    )


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def _resolve(root: JsonValue, tokens: Iterable[str]) -> JsonValue:
    node = root
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"path does not exist: no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            index = _parse_index(token, "path")
            if index >= len(node):
                raise JsonPatchError(f"path does not exist: index {index} out of range")
            node = node[index]
        else:
            raise JsonPatchError(f"path does not exist: cannot descend into {token!r}")
    return node


def _apply_one(root: JsonValue, op: PatchOperation) -> JsonValue:
    tokens = parse_pointer(op.path)

    if op.op == "test":
        target = _resolve(root, tokens)
        if not _json_equal(target, op.value):
            raise JsonPatchTestFailed(f"test failed at {op.path!r}")
        return root

    if not tokens:
        if op.op == "remove":
            raise JsonPatchError("cannot remove the document root")
        return _clone(op.value)

    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]

    if isinstance(parent, dict):
        if op.op == "add":
            parent[key] = _clone(op.value)
        elif key not in parent:
            raise JsonPatchError(f"path does not exist: no member {key!r}")
        elif op.op == "replace":
            parent[key] = _clone(op.value)
        else:
            del parent[key]
        return root

    if isinstance(parent, list):
        if op.op == "add" and key == "-":
            parent.append(_clone(op.value))
            return root
        limit = len(parent) + 1 if op.op == "add" else len(parent)
        index = _parse_index(key, "path")
        if index >= limit:
            raise JsonPatchError(f"path does not exist: index {index} out of range")
        if op.op == "add":
            parent.insert(index, _clone(op.value))
        elif op.op == "replace":
            parent[index] = _clone(op.value)
        else:
            del parent[index]
        return root

    raise JsonPatchError(f"path does not exist: cannot modify scalar at {op.path!r}")


def apply_patch(document: object, operations: object) -> JsonValue:
    """Apply ``operations`` in order to a copy of ``document``.

    Returns the patched document.  On any failure a :class:`JsonPatchError`
    is raised (``JsonPatchTestFailed`` for a failed ``test``) and the working
    copy is discarded, so neither the input nor a partial result is visible.
    """
    _check_json_value(document, "document")
    ops = _normalize(operations)
    working: JsonValue = _clone(document)  # type: ignore[assignment]
    for index, op in enumerate(ops):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            cls = JsonPatchTestFailed if isinstance(exc, JsonPatchTestFailed) else JsonPatchError
            raise cls(f"operation {index} ({op.op} {op.path!r}): {exc}", index=index) from exc
    return working
