"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901: ``""`` addresses the whole document, otherwise the
pointer is a sequence of ``/``-prefixed reference tokens in which ``~1`` means
``/`` and ``~0`` means ``~``.  Array indexes are canonical decimal integers
(no leading zeros); ``-`` addresses the position after the last element and is
only valid for ``add``.

Atomicity
---------
:func:`apply_patch` never mutates its input.  It validates every operation
first, then applies the operations in order to a deep copy of the document and
returns that copy.  If any operation fails, the exception propagates and the
caller's document is untouched, so there is nothing to roll back.

Validation
----------
* ``document`` and every value must be JSON data: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` or ``dict`` with ``str`` keys.  Nesting is
  limited to :data:`MAX_DEPTH`.
* A patch is a ``list`` or ``tuple`` of :class:`PatchOperation` instances or of
  plain ``dict`` records with exactly the keys ``op`` and ``path`` plus
  ``value`` for ``add``, ``replace`` and ``test`` (``value`` is forbidden for
  ``remove``).

Errors
------
Wrong top-level container types raise :class:`TypeError`.  Every other invalid
input or failed operation raises :class:`JsonPatchError` (a ``ValueError``),
whose ``index`` attribute gives the zero-based operation position when known.

Only the Python standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

__all__ = [
    "MAX_DEPTH",
    "NO_VALUE",
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_operation",
    "parse_pointer",
    "validate_json_value",
]

MAX_DEPTH = 512
OPERATIONS = frozenset({"add", "remove", "replace", "test"})
_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPED_RE = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(ValueError):
    """Invalid JSON Patch input or a failed patch operation."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


class _NoValue:
    """Sentinel type for an absent ``value`` member."""

    _instance: _NoValue | None = None

    def __new__(cls) -> _NoValue:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NO_VALUE"

    def __reduce__(self) -> str:
        return "NO_VALUE"


NO_VALUE: Any = _NoValue()


def validate_json_value(value: object, *, _depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless *value* is plain JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError("non-finite float is not JSON")
        return
    if _depth >= MAX_DEPTH:
        raise JsonPatchError(f"JSON nesting deeper than {MAX_DEPTH}")
    if isinstance(value, list):
        for item in value:
            validate_json_value(item, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(
                    f"object key must be str, not {type(key).__name__}"
                )
            validate_json_value(item, _depth=_depth + 1)
        return
    raise JsonPatchError(f"value of type {type(value).__name__} is not JSON")


def json_equal(left: object, right: object) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` does.

    Booleans never equal numbers, ``1`` equals ``1.0``, and objects compare
    without regard to member order.
    """
    lk, rk = _kind(left), _kind(right)
    if lk != rk:
        return False
    if lk == "null":
        return True
    if lk in ("boolean", "number", "string"):
        return left == right
    if lk == "array":
        assert isinstance(left, list) and isinstance(right, list)
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    assert isinstance(left, dict) and isinstance(right, dict)
    return left.keys() == right.keys() and all(
        json_equal(left[k], right[k]) for k in left
    )


def _kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise JsonPatchError(f"value of type {type(value).__name__} is not JSON")


def parse_pointer(path: object) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be str, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if _ESCAPED_RE.fullmatch(raw) is None:
            raise JsonPatchError(f"invalid '~' escape in path {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`NO_VALUE` when absent; it must be present for ``add``,
    ``replace`` and ``test`` and absent for ``remove``.
    """

    op: str
    path: str
    value: Any = NO_VALUE
    tokens: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise JsonPatchError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        object.__setattr__(self, "tokens", parse_pointer(self.path))
        if self.op in _OPS_WITH_VALUE:
            if self.value is NO_VALUE:
                raise JsonPatchError(f"op {self.op!r} requires a value")
            validate_json_value(self.value)
        elif self.value is not NO_VALUE:
            raise JsonPatchError("op 'remove' must not have a value")


def parse_operation(record: object) -> PatchOperation:
    """Build a :class:`PatchOperation` from a plain ``dict`` record."""
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise JsonPatchError(
            f"operation must be a dict, not {type(record).__name__}"
        )
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchError("operation member names must be str")
    keys = set(record)
    if "op" not in keys or "path" not in keys:
        raise JsonPatchError("operation requires 'op' and 'path' members")
    op = record["op"]
    if not isinstance(op, str):
        raise JsonPatchError(f"op must be str, not {type(op).__name__}")
    allowed = {"op", "path"} | ({"value"} if op in _OPS_WITH_VALUE else set())
    unknown = keys - allowed
    if unknown:
        raise JsonPatchError(
            f"unexpected members for op {op!r}: {sorted(unknown)!r}"
        )
    value = record["value"] if "value" in keys else NO_VALUE
    return PatchOperation(op=op, path=record["path"], value=value)


def apply_patch(document: object, patch: Iterable[object]) -> Any:
    """Apply *patch* to *document* and return the patched copy.

    All operations are validated before any is applied.  The input document
    and patch are never modified; on failure the exception propagates and no
    partial result escapes.
    """
    if not isinstance(patch, (list, tuple)):
        raise TypeError(f"patch must be a list or tuple, not {type(patch).__name__}")
    validate_json_value(document)
    operations = []
    for index, record in enumerate(patch):
        try:
            operations.append(parse_operation(record))
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index=index) from None

    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index=index) from None
    return result


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    tokens = op.tokens
    if not tokens:
        if op.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        if op.op == "test":
            if not json_equal(doc, op.value):
                raise JsonPatchError("test failed at ''")
            return doc
        return copy.deepcopy(op.value)

    parent = _walk(doc, tokens[:-1], op.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if op.op == "add":
            parent[key] = copy.deepcopy(op.value)
        elif key not in parent:
            raise JsonPatchError(f"path not found: {op.path!r}")
        elif op.op == "remove":
            del parent[key]
        elif op.op == "replace":
            parent[key] = copy.deepcopy(op.value)
        elif not json_equal(parent[key], op.value):
            raise JsonPatchError(f"test failed at {op.path!r}")
        return doc

    assert isinstance(parent, list)
    if op.op == "add" and key == "-":
        parent.append(copy.deepcopy(op.value))
        return doc
    limit = len(parent) if op.op == "add" else len(parent) - 1
    index = _index(key, limit, op.path)
    if op.op == "add":
        parent.insert(index, copy.deepcopy(op.value))
    elif op.op == "remove":
        del parent[index]
    elif op.op == "replace":
        parent[index] = copy.deepcopy(op.value)
    elif not json_equal(parent[index], op.value):
        raise JsonPatchError(f"test failed at {op.path!r}")
    return doc


def _index(token: str, limit: int, path: str) -> int:
    if _INDEX_RE.fullmatch(token) is None:
        raise JsonPatchError(f"invalid array index {token!r} in {path!r}")
    index = int(token)
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {path!r}")
    return index


def _walk(doc: Any, tokens: tuple[str, ...], path: str) -> Any:
    """Return the container addressed by *tokens*, failing if it is missing."""
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"path not found: {path!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node) - 1, path)]
        else:
            raise JsonPatchError(f"path traverses a scalar: {path!r}")
    if not isinstance(node, (dict, list)):
        raise JsonPatchError(f"path parent is a scalar: {path!r}")
    return node
