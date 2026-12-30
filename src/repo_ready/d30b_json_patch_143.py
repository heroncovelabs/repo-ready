"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library (variant d30b-143).

- :func:`parse_patch` validates a patch document (a ``list`` of records) and
  returns a tuple of :class:`PatchOperation`.  A record is a ``dict`` with
  ``op``, ``path`` and, where the operation needs one, ``value``.  Unknown
  members are rejected.
- :func:`apply_patch` applies a validated patch to a JSON document and returns
  a new document.  The input document and patch are never mutated.  The patch
  runs on a private deep copy, so a failure at any operation leaves the caller's
  document untouched (atomic rollback).
- :func:`parse_pointer` splits an RFC 6901 JSON Pointer into reference tokens.

JSON values are ``dict`` (with ``str`` keys), ``list``, ``str``, ``int``,
finite ``float``, ``bool`` and ``None``.  Nesting deeper than
:data:`MAX_DEPTH` is rejected.  Every malformed input raises
:class:`JsonPatchError`, a subclass of :class:`ValueError`.

Ordering is deterministic: operations run in the order given, and object
members keep their insertion order.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Final, Sequence

__all__ = [
    "MAX_DEPTH",
    "MISSING",
    "SUPPORTED_OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPERATIONS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")
MAX_DEPTH: Final[int] = 256

_VALUE_OPS: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
# A list index longer than this cannot name an existing element.
_MAX_INDEX_DIGITS: Final[int] = 18


class _Missing:
    """Sentinel type for an absent ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __reduce__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


class JsonPatchError(ValueError):
    """Raised for a malformed patch, pointer or value, or a failed operation."""


@dataclass(frozen=True)
class PatchOperation:
    """A validated JSON Patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and must be given for the other
    operations.  Construction validates every field.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise JsonPatchError(f"op must be a str, got {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError(f"path must be a str, got {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op} requires a value")
            _check_json_value(self.value, "value", 0, ())
        elif self.value is not MISSING:
            raise JsonPatchError("remove must not have a value")


def parse_pointer(pointer: object) -> tuple[str, ...]:
    """Return the reference tokens of an RFC 6901 JSON Pointer.

    ``""`` designates the whole document and yields ``()``.  Otherwise the
    pointer must start with ``/``; ``~1`` decodes to ``/`` and ``~0`` to ``~``,
    and any other ``~`` escape is an error.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if "~" in raw and not re.fullmatch(r"(?:[^~]|~[01])*", raw):
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values strictly: ``True`` is not ``1``, ``1`` equals ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(json_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[k], right[k]) for k in left
        )
    return False


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a patch document and return its operations in order.

    ``patch`` must be a ``list``.  Each item is a ``dict`` record or an
    already-built :class:`PatchOperation`.  Every record is checked before any
    operation is applied.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        try:
            operations.append(_parse_record(record))
        except JsonPatchError as exc:
            raise JsonPatchError(f"invalid patch record {index}: {exc}") from exc
    return tuple(operations)


def _parse_record(record: object) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, dict):
        raise JsonPatchError(f"record must be a dict, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise JsonPatchError(f"record key must be a str, got {type(key).__name__}")
    unknown = set(record) - _RECORD_KEYS
    if unknown:
        raise JsonPatchError(f"unknown record members: {sorted(unknown)}")
    if "op" not in record or "path" not in record:
        raise JsonPatchError("record requires 'op' and 'path'")
    value = record["value"] if "value" in record else MISSING
    return PatchOperation(op=record["op"], path=record["path"], value=value)


def apply_patch(document: object, patch: object) -> Any:
    """Apply ``patch`` to ``document`` and return the resulting new document.

    The patch is validated completely before it runs.  Operations run on a deep
    copy, so if any operation fails, :class:`JsonPatchError` is raised and the
    caller's ``document`` is unchanged.
    """
    operations = parse_patch(patch)
    _check_json_value(document, "document", 0, ())
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(
                f"operation {index} ({operation.op} {operation.path!r}) failed: {exc}"
            ) from exc
    return working


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        target = _lookup(document, tokens)
        if not json_equal(target, operation.value):
            raise JsonPatchError("test value does not match")
        return document
    if operation.op == "add":
        if not tokens:
            return copy.deepcopy(operation.value)
        parent = _lookup(document, tokens[:-1])
        last = tokens[-1]
        value = copy.deepcopy(operation.value)
        if isinstance(parent, dict):
            parent[last] = value
        elif isinstance(parent, list):
            position = _index(last, len(parent), inclusive_end=True)
            parent.insert(position, value)
        else:
            raise JsonPatchError("cannot add into a scalar value")
        return document
    if operation.op == "replace":
        if not tokens:
            return copy.deepcopy(operation.value)
        parent = _lookup(document, tokens[:-1])
        last = tokens[-1]
        value = copy.deepcopy(operation.value)
        if isinstance(parent, dict):
            if last not in parent:
                raise JsonPatchError(f"member {last!r} does not exist")
            parent[last] = value
        elif isinstance(parent, list):
            parent[_index(last, len(parent), inclusive_end=False)] = value
        else:
            raise JsonPatchError("cannot replace inside a scalar value")
        return document
    # remove
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _lookup(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, len(parent), inclusive_end=False)]
    else:
        raise JsonPatchError("cannot remove from a scalar value")
    return document


def _lookup(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current), inclusive_end=False)]
        else:
            raise JsonPatchError("path traverses a scalar value")
    return current


def _index(token: str, length: int, *, inclusive_end: bool) -> int:
    """Resolve an array index token.

    ``-`` means the position after the last element and is allowed only when
    ``inclusive_end`` is true (``add``).  Otherwise the index must address an
    existing element.
    """
    if token == "-":
        if inclusive_end:
            return length
        raise JsonPatchError("'-' index is out of range")
    if not _INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise JsonPatchError(f"invalid array index {token!r}")
    position = int(token)
    limit = length if inclusive_end else length - 1
    if position > limit:
        raise JsonPatchError(f"array index {position} is out of range")
    return position


def _check_json_value(value: Any, where: str, depth: int, active: tuple[int, ...]) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where} is nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite float")
        return
    if isinstance(value, (dict, list)):
        if id(value) in active:
            raise JsonPatchError(f"{where} contains a reference cycle")
        inner = active + (id(value),)
        if isinstance(value, dict):
            for key, member in value.items():
                if not isinstance(key, str):
                    raise JsonPatchError(
                        f"{where} has a non-str key of type {type(key).__name__}"
                    )
                _check_json_value(member, where, depth + 1, inner)
        else:
            for item in value:
                _check_json_value(item, where, depth + 1, inner)
        return
    raise JsonPatchError(f"{where} holds a non-JSON value of type {type(value).__name__}")
