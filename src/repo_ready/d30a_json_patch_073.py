"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers.  :func:`apply_patch` never mutates its
input: every operation runs against a private deep copy, so a failure at any
step (a bad path, a failing ``test`` operation, a malformed record) discards
the copy and leaves the caller's document untouched.  That is the atomic
rollback guarantee.

Operations may be given as :class:`PatchOperation` instances or as mappings
with exactly the keys ``op``, ``path`` and (for ``add``, ``replace`` and
``test`` only) ``value``.  Unknown keys, wrong types, non-finite floats,
non-string object keys and cyclic or overly deep documents are rejected with
:class:`JsonPatchError` before any work is done.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Union

__all__ = [
    "ADD",
    "MAX_DEPTH",
    "OPERATIONS",
    "REMOVE",
    "REPLACE",
    "TEST",
    "JsonPatchError",
    "PatchOperation",
    "PatchTestFailed",
    "apply_patch",
    "parse_pointer",
]

ADD: Final = "add"
REMOVE: Final = "remove"
REPLACE: Final = "replace"
TEST: Final = "test"
OPERATIONS: Final = (ADD, REMOVE, REPLACE, TEST)

#: Maximum nesting depth accepted for documents and operation values.
MAX_DEPTH: Final = 256

_VALUE_OPS: Final = frozenset({ADD, REPLACE, TEST})
_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")

OpName = Literal["add", "remove", "replace", "test"]
JsonValue = Union[None, bool, int, float, str, list, dict]


class JsonPatchError(ValueError):
    """Raised for malformed patches, bad pointers, or operations that do not apply."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation compares unequal to the target value."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch step.

    ``value`` is ``None`` for ``remove``; for the other operations it holds the
    JSON value to add, replace with, or compare against.  Use
    :meth:`from_mapping` to build one from a raw record.
    """

    op: OpName
    path: str
    value: JsonValue = None

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in OPERATIONS:
            raise JsonPatchError(f"unknown operation: {self.op!r}")
        if type(self.path) is not str:
            raise JsonPatchError(f"path must be a string, got {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            _check_json(self.value, f"{self.op} value")
        elif self.value is not None:
            raise JsonPatchError("remove operation must not carry a value")

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> PatchOperation:
        """Build an operation from a mapping with keys ``op``, ``path`` and ``value``."""
        if not isinstance(record, Mapping):
            raise JsonPatchError(f"operation record must be a mapping, got {type(record).__name__}")
        for key in record:
            if type(key) is not str or key not in ("op", "path", "value"):
                raise JsonPatchError(f"unknown key in operation record: {key!r}")
        if "op" not in record or "path" not in record:
            raise JsonPatchError("operation record requires 'op' and 'path'")
        op = record["op"]
        if type(op) is not str or op not in OPERATIONS:
            raise JsonPatchError(f"unknown operation: {op!r}")
        if op in _VALUE_OPS:
            if "value" not in record:
                raise JsonPatchError(f"'{op}' operation requires 'value'")
            value = record["value"]
        else:
            if "value" in record:
                raise JsonPatchError("remove operation must not carry a value")
            value = None
        return cls(op=op, path=record["path"], value=value)  # type: ignore[arg-type]


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens.

    ``""`` denotes the whole document and yields ``()``.  Any other pointer
    must start with ``/``; ``~`` may only appear as ``~0`` or ``~1``.
    """
    if type(pointer) is not str:
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        out = []
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                nxt = raw[i + 1] if i + 1 < len(raw) else ""
                if nxt == "0":
                    out.append("~")
                elif nxt == "1":
                    out.append("/")
                else:
                    raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
                i += 2
            else:
                out.append(ch)
                i += 1
        tokens.append("".join(out))
    return tuple(tokens)


def apply_patch(document: Any, operations: Sequence[Any]) -> Any:
    """Apply ``operations`` in order and return the patched document.

    ``document`` is any JSON value; the input is never modified.  All
    operations are validated up front, then applied to a private copy.  If any
    step fails, :class:`JsonPatchError` (or :class:`PatchTestFailed`) is raised
    and no result is returned, so the caller's data stays unchanged.
    """
    _check_json(document, "document")
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(operations, Sequence):
        raise JsonPatchError("operations must be a list or tuple of operations")
    ops = [_coerce(item, index) for index, item in enumerate(operations)]

    working = copy.deepcopy(document)
    for index, op in enumerate(ops):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index} ({op.op} {op.path!r}): {exc}") from None
    return working


def _coerce(item: Any, index: int) -> PatchOperation:
    try:
        if isinstance(item, PatchOperation):
            return item
        return PatchOperation.from_mapping(item)
    except JsonPatchError as exc:
        raise JsonPatchError(f"operation {index}: {exc}") from None


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    tokens = parse_pointer(op.path)
    if op.op == TEST:
        if not json_equal(_lookup(doc, tokens), op.value):
            raise PatchTestFailed("value does not match")
        return doc
    if not tokens:
        # Whole-document target.
        if op.op == REMOVE:
            raise JsonPatchError("cannot remove the whole document")
        return copy.deepcopy(op.value)

    parent = _lookup(doc, tokens[:-1])
    last = tokens[-1]
    value = copy.deepcopy(op.value)
    if isinstance(parent, dict):
        if op.op == ADD or op.op == REPLACE:
            if op.op == REPLACE and last not in parent:
                raise JsonPatchError(f"no member {last!r} to replace")
            parent[last] = value
        else:
            if last not in parent:
                raise JsonPatchError(f"no member {last!r} to remove")
            del parent[last]
    elif isinstance(parent, list):
        if op.op == ADD:
            index = _index_for_insert(last, len(parent))
            parent.insert(index, value)
        elif op.op == REPLACE:
            parent[_index_for_existing(last, len(parent))] = value
        else:
            del parent[_index_for_existing(last, len(parent))]
    else:
        raise JsonPatchError("parent of target is not an object or array")
    return doc


def _index_for_existing(token: str, length: int) -> int:
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= length:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _index_for_insert(token: str, length: int) -> int:
    if token == "-":
        return length
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    if index > length:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _lookup(doc: Any, tokens: Sequence[str]) -> Any:
    """Return the value at ``tokens``; every step must exist."""
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index_for_existing(token, len(node))]
        else:
            raise JsonPatchError("cannot descend into a scalar value")
    return node


def json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON values as RFC 6902 does.

    Numbers compare by numeric value (``1 == 1.0``) but booleans never equal
    numbers, and objects compare by key set and member values regardless of order.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if _is_number(a) and _is_number(b):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    return False


def _is_number(value: Any) -> bool:
    return type(value) in (int, float)


def _check_json(value: Any, label: str) -> None:
    """Reject anything that is not a plain JSON value, cycles and excess depth included."""
    _walk(value, label, 0, set())


def _walk(value: Any, label: str, depth: int, active: set[int]) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{label} nested deeper than {MAX_DEPTH} levels")
    if value is None or type(value) is bool or type(value) is str:
        return
    if type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise JsonPatchError(f"{label} contains a non-finite number")
        return
    if type(value) in (list, dict):
        if id(value) in active:
            raise JsonPatchError(f"{label} contains a reference cycle")
        active.add(id(value))
        try:
            if type(value) is list:
                for item in value:
                    _walk(item, label, depth + 1, active)
            else:
                for key, item in value.items():
                    if type(key) is not str:
                        raise JsonPatchError(
                            f"{label} has a non-string object key: {key!r}"
                        )
                    _walk(item, label, depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise JsonPatchError(f"{label} holds unsupported type {type(value).__name__}")
