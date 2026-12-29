"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers (``~0`` and ``~1`` escapes, ``""`` for the
whole document).  ``apply_patch`` never mutates its inputs: it works on a
validated private copy and returns a new document, so a failing operation
leaves the caller's document untouched (atomic rollback).

Only the standard library is used.  Argument types are checked before any
work is done: wrong Python types raise :class:`TypeError`, while malformed
patch content and failing operations raise :class:`PatchError` (a
:class:`ValueError` subclass) carrying the zero-based index of the operation.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "ADD",
    "MAX_DEPTH",
    "OPERATIONS",
    "REMOVE",
    "REPLACE",
    "TEST",
    "PatchError",
    "PatchOperation",
    "UNSET",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

ADD: Final = "add"
REMOVE: Final = "remove"
REPLACE: Final = "replace"
TEST: Final = "test"
OPERATIONS: Final = (ADD, REMOVE, REPLACE, TEST)

#: Maximum nesting depth accepted for any JSON value.
MAX_DEPTH: Final = 256

_VALUE_OPS: Final = frozenset({ADD, REPLACE, TEST})
_OP_KEYS: Final = frozenset({"op", "path", "value"})
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")


class _Unset:
    """Sentinel type meaning "no value given" (``None`` is a valid JSON value)."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Final = _Unset()

JsonValue = Union[None, bool, int, float, str, list, dict]


class PatchError(ValueError):
    """Raised for malformed patches and for operations that cannot be applied.

    ``index`` is the zero-based position of the offending operation, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` must be :data:`UNSET` for ``remove`` and must be given for
    ``add``, ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise PatchError(f"unsupported operation {self.op!r}")
        if not isinstance(self.path, str):
            raise TypeError(f"path must be str, not {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is UNSET:
                raise PatchError(f"{self.op} requires a value")
            check_json_value(self.value)
        elif self.value is not UNSET:
            raise PatchError("remove must not carry a value")


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise TypeError(f"path must be str, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchError(f"JSON pointer must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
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
                    raise PatchError(f"invalid '~' escape in pointer {path!r}")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


def check_json_value(value: Any) -> None:
    """Validate that ``value`` is a JSON-compatible tree.

    Accepted: ``None``, ``bool``, ``int`` (any size), finite ``float``,
    ``str``, ``list`` and ``dict`` with ``str`` keys.  Nesting is limited to
    :data:`MAX_DEPTH` and cycles are rejected.
    """
    _check(value, 0, set())


def _check(value: Any, depth: int, stack: set[int]) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchError("non-finite float is not valid JSON")
        return
    if isinstance(value, (list, dict)):
        if depth >= MAX_DEPTH:
            raise PatchError(f"JSON value nested deeper than {MAX_DEPTH}")
        if id(value) in stack:
            raise PatchError("cyclic JSON value")
        stack.add(id(value))
        try:
            if isinstance(value, list):
                for item in value:
                    _check(item, depth + 1, stack)
            else:
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"object keys must be str, not {type(key).__name__}"
                        )
                    _check(item, depth + 1, stack)
        finally:
            stack.discard(id(value))
        return
    raise TypeError(f"unsupported JSON value type {type(value).__name__}")


def _copy(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    return value


def json_equal(left: Any, right: Any) -> bool:
    """RFC 6902 equality: numbers compare by value, booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[k], right[k]) for k in left
        )
    if type(left) is not type(right):
        return False
    return left == right


def _operation_from_mapping(item: Mapping[str, Any], index: int) -> PatchOperation:
    unknown = set(item) - _OP_KEYS
    if unknown:
        raise PatchError(
            f"operation {index} has unsupported members {sorted(map(str, unknown))}",
            index,
        )
    if "op" not in item or "path" not in item:
        raise PatchError(f"operation {index} requires 'op' and 'path'", index)
    kwargs: dict[str, Any] = {"op": item["op"], "path": item["path"]}
    if "value" in item:
        kwargs["value"] = item["value"]
    try:
        return PatchOperation(**kwargs)
    except PatchError as exc:
        raise PatchError(f"operation {index}: {exc}", index) from None


def parse_patch(patch: Sequence[Any]) -> tuple[PatchOperation, ...]:
    """Validate a patch given as a list/tuple of dicts or :class:`PatchOperation`."""
    if not isinstance(patch, (list, tuple)):
        raise TypeError(f"patch must be a list or tuple, not {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, item in enumerate(patch):
        if isinstance(item, PatchOperation):
            operations.append(item)
        elif isinstance(item, Mapping):
            operations.append(_operation_from_mapping(item, index))
        else:
            raise TypeError(
                f"operation {index} must be a dict or PatchOperation, "
                f"not {type(item).__name__}"
            )
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply ``patch`` to ``document`` and return the new document.

    The inputs are never mutated.  If any operation fails, a
    :class:`PatchError` is raised and no partial result is returned.
    """
    operations = parse_patch(patch)
    check_json_value(document)
    current = _copy(document)
    for index, operation in enumerate(operations):
        try:
            current = _apply_one(current, operation)
        except PatchError as exc:
            raise PatchError(
                f"operation {index} ({operation.op} {operation.path!r}): {exc}",
                index,
            ) from None
    return current


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    op = operation.op

    if op == TEST:
        target = _resolve(document, tokens)
        if not json_equal(target, operation.value):
            raise PatchError("test value does not match")
        return document

    if not tokens:
        if op == REMOVE:
            raise PatchError("cannot remove the whole document")
        return _copy(operation.value)

    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    value = _copy(operation.value)

    if isinstance(parent, dict):
        if op == ADD:
            parent[last] = value
        elif last not in parent:
            raise PatchError(f"member {last!r} does not exist")
        elif op == REPLACE:
            parent[last] = value
        else:
            del parent[last]
        return document

    if isinstance(parent, list):
        if op == ADD and last == "-":
            parent.append(value)
            return document
        if op == ADD:
            index = _index(last, len(parent) + 1)
            parent.insert(index, value)
            return document
        index = _index(last, len(parent))
        if op == REPLACE:
            parent[index] = value
        else:
            del parent[index]
        return document

    raise PatchError("cannot address a member of a scalar value")


def _index(token: str, limit: int) -> int:
    """Parse an array index token that must be strictly below ``limit``."""
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    if index >= limit:
        raise PatchError(f"array index {index} out of range")
    return index


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current))]
        else:
            raise PatchError("cannot traverse into a scalar value")
    return current
