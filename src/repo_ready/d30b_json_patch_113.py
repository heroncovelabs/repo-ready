"""RFC 6902 JSON Patch subset (variant d30b-113).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
``move`` and ``copy`` are intentionally not implemented.

Paths are RFC 6901 JSON Pointers.  Array indexes must be canonical
non-negative decimal integers (no sign, no leading zeros); ``-`` is accepted
only as the append position of ``add``.

``apply_patch`` never mutates its inputs.  The patch runs against a private
copy of the document, and the copy is only returned when every operation
succeeds; any failure raises :class:`JsonPatchError` and leaves the caller's
document untouched (atomic rollback).

Only the standard library is used.  Documents and operation values must be
JSON-compatible: ``dict`` with ``str`` keys, ``list``, ``str``, ``int``,
finite ``float``, ``bool`` and ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
import math
from dataclasses import dataclass, field
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "operations_from_json",
    "parse_pointer",
    "validate_json_value",
]

MAX_DEPTH: Final[int] = 256
"""Maximum nesting depth accepted for documents and operation values."""

OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OP_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid JSON values and failed operations."""


class _Missing:
    """Type of the sentinel used for an omitted operation ``value``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated RFC 6902 operation.

    ``value`` must be given for ``add``, ``replace`` and ``test`` and must be
    omitted (left as :data:`MISSING`) for ``remove``.
    """

    op: str
    path: str
    value: Any = field(default=MISSING)

    def __post_init__(self) -> None:
        if type(self.op) is not str:
            raise TypeError("op must be a str")
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        if type(self.path) is not str:
            raise TypeError("path must be a str")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise JsonPatchError("remove must not carry a value")
        else:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op} requires a value")
            validate_json_value(self.value)


def validate_json_value(value: Any, *, _depth: int = 0) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is JSON-compatible.

    Non-finite floats, non-string object keys, tuples, sets and any other
    unsupported type are rejected, as is nesting deeper than :data:`MAX_DEPTH`.
    """
    if _depth > MAX_DEPTH:
        raise JsonPatchError(f"nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError("non-finite float is not JSON-compatible")
        return
    if isinstance(value, list):
        for item in value:
            validate_json_value(item, _depth=_depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchError(f"object key must be str, got {type(key).__name__}")
            validate_json_value(item, _depth=_depth + 1)
        return
    raise JsonPatchError(f"unsupported value type: {type(value).__name__}")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.  Any other pointer
    must start with ``/``.  ``~`` may only appear as ``~0`` or ``~1``.
    """
    if type(pointer) is not str:
        raise TypeError("pointer must be a str")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        token = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                nxt = raw[i + 1 : i + 2]
                if nxt == "0":
                    token.append("~")
                elif nxt == "1":
                    token.append("/")
                else:
                    raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


def json_equal(left: Any, right: Any, *, _depth: int = 0) -> bool:
    """Structural JSON equality where ``bool`` never equals a number.

    Numbers compare by value (``1 == 1.0``).  Objects compare by key set and
    values, arrays by length and order.
    """
    if _depth > MAX_DEPTH:
        raise JsonPatchError(f"nesting deeper than {MAX_DEPTH} levels")
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b, _depth=_depth + 1) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k], _depth=_depth + 1) for k in left)
    return False


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _index(token: str, container: list[Any], *, allow_append: bool, where: str) -> int:
    if token == "-" and allow_append:
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"{where}: invalid array index {token!r}")
    idx = int(token)
    limit = len(container) if allow_append else len(container) - 1
    if idx > limit:
        raise JsonPatchError(f"{where}: array index {idx} out of range")
    return idx


def _resolve(doc: Any, tokens: Sequence[str], where: str) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"{where}: path not found at {token!r}")
            node = node[token]
        elif isinstance(node, list):
            idx = _index(token, node, allow_append=False, where=where)
            node = node[idx]
        else:
            raise JsonPatchError(f"{where}: cannot descend into scalar at {token!r}")
    return node


def _apply_one(doc: Any, op: PatchOperation, where: str) -> Any:
    tokens = parse_pointer(op.path)

    if not tokens:
        if op.op == "remove":
            raise JsonPatchError(f"{where}: cannot remove the document root")
        if op.op == "test":
            if not json_equal(doc, op.value):
                raise JsonPatchError(f"{where}: test failed at root")
            return doc
        return _copy(op.value)  # add / replace of the root

    parent = _resolve(doc, tokens[:-1], where)
    last = tokens[-1]

    if op.op == "test":
        if isinstance(parent, dict):
            if last not in parent:
                raise JsonPatchError(f"{where}: test path not found")
            target = parent[last]
        elif isinstance(parent, list):
            target = parent[_index(last, parent, allow_append=False, where=where)]
        else:
            raise JsonPatchError(f"{where}: cannot descend into scalar")
        if not json_equal(target, op.value):
            raise JsonPatchError(f"{where}: test failed at {op.path!r}")
        return doc

    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = _copy(op.value)
        elif op.op == "replace":
            if last not in parent:
                raise JsonPatchError(f"{where}: replace target not found: {last!r}")
            parent[last] = _copy(op.value)
        else:  # remove
            if last not in parent:
                raise JsonPatchError(f"{where}: remove target not found: {last!r}")
            del parent[last]
    elif isinstance(parent, list):
        if op.op == "add":
            idx = _index(last, parent, allow_append=True, where=where)
            parent.insert(idx, _copy(op.value))
        elif op.op == "replace":
            idx = _index(last, parent, allow_append=False, where=where)
            parent[idx] = _copy(op.value)
        else:
            idx = _index(last, parent, allow_append=False, where=where)
            del parent[idx]
    else:
        raise JsonPatchError(f"{where}: cannot modify a scalar at {op.path!r}")
    return doc


def apply_patch(document: Any, operations: Sequence[PatchOperation]) -> Any:
    """Apply ``operations`` in order and return the patched document.

    The input ``document`` and the operations are never mutated.  If any
    operation fails, :class:`JsonPatchError` is raised and no partial result
    escapes (atomic rollback).
    """
    validate_json_value(document)
    if not isinstance(operations, (list, tuple)):
        raise TypeError("operations must be a list or tuple")
    ops: list[PatchOperation] = []
    for item in operations:
        if not isinstance(item, PatchOperation):
            raise TypeError("every operation must be a PatchOperation")
        if item.value is not MISSING:
            validate_json_value(item.value)  # value may have been mutated after construction
        ops.append(item)

    working: Any = _copy(document)
    for index, op in enumerate(ops):
        working = _apply_one(working, op, f"operation {index}")
    return working


def operations_from_json(records: Any) -> list[PatchOperation]:
    """Build operations from a JSON-style list of ``{"op", "path", "value"}`` dicts.

    Each record must be a ``dict`` whose keys are a subset of
    ``op``/``path``/``value`` and which contains ``op`` and ``path``.
    Anything else raises :class:`JsonPatchError` (or :class:`TypeError` for
    a wrong container type).
    """
    if not isinstance(records, list):
        raise TypeError("patch must be a list of operation objects")
    result: list[PatchOperation] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        unknown = set(record) - _OP_KEYS
        if unknown:
            raise JsonPatchError(f"operation {index} has unknown keys: {sorted(unknown)}")
        if "op" not in record or "path" not in record:
            raise JsonPatchError(f"operation {index} requires 'op' and 'path'")
        value = record.get("value", MISSING)
        try:
            result.append(PatchOperation(record["op"], record["path"], value))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result
