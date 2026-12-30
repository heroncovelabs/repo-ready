"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  :func:`apply_patch` applies a list of operations to a
JSON document and returns a new document; the input is never modified.  The
work is done on a private copy, so a failing operation raises and leaves
nothing behind (atomic rollback).

Paths are JSON Pointers (RFC 6901).  Array indices must be canonical
non-negative integers; ``-`` (append) is accepted only by ``add``.

JSON values are restricted to ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys.  Tuples, subclasses, NaN,
infinities and nesting deeper than :data:`MAX_DEPTH` are rejected.  Cyclic
containers are rejected as well.

Errors:

- :class:`InvalidPatchError`: malformed operations, paths or values, or an
  unsupported document (all raised before anything is applied).
- :class:`PatchApplyError`: an operation cannot be applied to the document.
- :class:`PatchTestError`: a ``test`` operation found a different value.

All of them derive from :class:`JsonPatchError`, which is a :class:`ValueError`.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "MISSING",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplyError",
    "PatchOperation",
    "PatchTestError",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

#: Maximum number of nested containers in a JSON value (document or operation value).
MAX_DEPTH = 100

#: Supported operation names.
OPERATIONS = ("add", "remove", "replace", "test")

_OPERATION_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_MAX_INDEX_DIGITS = 18


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation, path, value or document is malformed."""


class PatchApplyError(JsonPatchError):
    """An operation cannot be applied to the document."""


class PatchTestError(PatchApplyError):
    """A ``test`` operation found a value that differs from the expected one."""


class _Missing:
    """Sentinel for an absent ``value`` member; a singleton."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __copy__(self) -> _Missing:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _Missing:
        return self

    def __reduce__(self) -> str:
        return "MISSING"


#: Marks an operation that has no ``value`` member (required for remove only).
MISSING: Any = _Missing()


def validate_json_value(value: Any, *, what: str = "value") -> None:
    """Raise :class:`InvalidPatchError` unless ``value`` is a plain JSON value.

    Container nesting is limited to :data:`MAX_DEPTH`, and cycles are
    rejected.  Each container is checked once, so shared sub-structures do
    not make the check exponential.
    """
    done: set[int] = set()
    on_stack: set[int] = set()

    def visit(node: Any, depth: int, where: str) -> None:
        kind = type(node)
        if node is None or kind is bool or kind is str or kind is int:
            return
        if kind is float:
            if node != node or node in (float("inf"), float("-inf")):
                raise InvalidPatchError(f"{where}: non-finite float is not JSON")
            return
        if kind is not list and kind is not dict:
            raise InvalidPatchError(f"{where}: unsupported type {kind.__name__}")
        if depth >= MAX_DEPTH:
            raise InvalidPatchError(f"{where}: nesting deeper than {MAX_DEPTH}")
        ident = id(node)
        if ident in on_stack:
            raise InvalidPatchError(f"{where}: cyclic container")
        if ident in done:
            return
        on_stack.add(ident)
        if kind is list:
            for index, item in enumerate(node):
                visit(item, depth + 1, f"{where}[{index}]")
        else:
            for key, item in node.items():
                if type(key) is not str:
                    raise InvalidPatchError(f"{where}: object key {key!r} is not a string")
                visit(item, depth + 1, f"{where}.{key}")
        on_stack.discard(ident)
        done.add(ident)

    visit(value, 0, what)


def parse_pointer(path: Any) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields an empty tuple.
    """
    if type(path) is not str:
        raise InvalidPatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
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
                    raise InvalidPatchError(f"invalid escape '~{nxt}' in path {path!r}")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and must be given for ``add``,
    ``replace`` and ``test``.  The value is stored as a private deep copy.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op {self.op!r}; expected one of {OPERATIONS}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise InvalidPatchError("remove must not have a value")
            if self.path == "":
                raise InvalidPatchError("remove cannot target the whole document")
        else:
            if self.value is MISSING:
                raise InvalidPatchError(f"{self.op} requires a value")
            validate_json_value(self.value, what=f"{self.op} value")
            object.__setattr__(self, "value", copy.deepcopy(self.value))


def _operation_from_mapping(record: Mapping[Any, Any], index: int) -> PatchOperation:
    where = f"operation {index}"
    unknown = [k for k in record if type(k) is not str or k not in _OPERATION_KEYS]
    if unknown:
        raise InvalidPatchError(f"{where}: unsupported member(s) {unknown!r}")
    if "op" not in record or "path" not in record:
        raise InvalidPatchError(f"{where}: 'op' and 'path' are required")
    op = record["op"]
    path = record["path"]
    if type(op) is not str:
        raise InvalidPatchError(f"{where}: 'op' must be a string")
    try:
        if "value" in record:
            return PatchOperation(op=op, path=path, value=record["value"])
        return PatchOperation(op=op, path=path)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"{where}: {exc}") from None


def parse_patch(operations: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch and return its operations as :class:`PatchOperation`.

    ``operations`` must be a list or tuple whose items are either
    :class:`PatchOperation` instances or mappings with the RFC 6902 members
    ``op``, ``path`` and (except for ``remove``) ``value``.
    """
    if type(operations) not in (list, tuple):
        raise InvalidPatchError(f"patch must be a list of operations, got {type(operations).__name__}")
    parsed = []
    for index, item in enumerate(operations):
        if type(item) is PatchOperation:
            parsed.append(item)
        elif isinstance(item, Mapping):
            parsed.append(_operation_from_mapping(item, index))
        else:
            raise InvalidPatchError(f"operation {index} must be a mapping, got {type(item).__name__}")
    return tuple(parsed)


def _json_equal(left: Any, right: Any) -> bool:
    """Equality for JSON values: ``true`` never equals ``1``, and ``1`` equals ``1.0``."""
    lk, rk = type(left), type(right)
    if lk is bool or rk is bool:
        return lk is rk and left == right
    if lk in (int, float) and rk in (int, float):
        return left == right
    if lk is not rk:
        return False
    if lk is list:
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if lk is dict:
        if left.keys() != right.keys():
            return False
        return all(_json_equal(left[k], right[k]) for k in left)
    return left == right


def _index(token: str, length: int, allow_end: bool, path: str) -> int:
    """Resolve an array token to a position; ``length`` means one past the end."""
    if token == "-":
        if allow_end:
            return length
        raise PatchApplyError(f"'-' is not a valid index here in {path!r}")
    if len(token) > _MAX_INDEX_DIGITS or _INDEX_RE.fullmatch(token) is None:
        raise PatchApplyError(f"invalid array index {token!r} in {path!r}")
    position = int(token)
    limit = length if allow_end else length - 1
    if position > limit:
        raise PatchApplyError(f"array index {position} out of range in {path!r}")
    return position


def _child(container: Any, token: str, path: str) -> Any:
    if type(container) is dict:
        if token not in container:
            raise PatchApplyError(f"member {token!r} not found in {path!r}")
        return container[token]
    if type(container) is list:
        return container[_index(token, len(container), False, path)]
    raise PatchApplyError(f"cannot descend into a scalar at {token!r} in {path!r}")


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    """Apply one operation to ``document`` (a private copy); return the new root."""
    path = operation.path
    tokens = parse_pointer(path)
    if not tokens:
        if operation.op == "test":
            if not _json_equal(document, operation.value):
                raise PatchTestError(f"test failed at {path!r}")
            return document
        return copy.deepcopy(operation.value)

    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, path)
    last = tokens[-1]

    if operation.op == "test":
        target = _child(parent, last, path)
        if not _json_equal(target, operation.value):
            raise PatchTestError(f"test failed at {path!r}")
        return document

    if type(parent) is dict:
        if operation.op == "add":
            parent[last] = copy.deepcopy(operation.value)
        else:
            if last not in parent:
                raise PatchApplyError(f"member {last!r} not found in {path!r}")
            if operation.op == "remove":
                del parent[last]
            else:
                parent[last] = copy.deepcopy(operation.value)
    elif type(parent) is list:
        if operation.op == "add":
            position = _index(last, len(parent), True, path)
            parent.insert(position, copy.deepcopy(operation.value))
        elif operation.op == "remove":
            del parent[_index(last, len(parent), False, path)]
        else:
            position = _index(last, len(parent), False, path)
            parent[position] = copy.deepcopy(operation.value)
    else:
        raise PatchApplyError(f"cannot modify a scalar at {path!r}")
    return document


def apply_patch(document: Any, operations: Any) -> Any:
    """Apply RFC 6902 ``operations`` to ``document`` and return the result.

    The arguments are validated first, and the document is copied before any
    operation runs.  If an operation fails, :class:`PatchApplyError` (or
    :class:`PatchTestError`) is raised and the caller's ``document`` is left
    unchanged.  Operations run in order; each sees the effects of the ones
    before it.
    """
    validate_json_value(document, what="document")
    ops = parse_patch(operations)
    result = copy.deepcopy(document)
    for index, operation in enumerate(ops):
        try:
            result = _apply_one(result, operation)
        except PatchApplyError as exc:
            raise type(exc)(f"operation {index} ({operation.op}): {exc}") from None
    return result
