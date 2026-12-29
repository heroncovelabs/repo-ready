"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901 (``~0`` and ``~1`` escapes, ``-`` appends to arrays).
``apply_patch`` never mutates its inputs: it works on a deep copy and returns a
new document, so a failing operation leaves the caller's document untouched
(atomic rollback).  Inputs are validated strictly before any work is done:
documents and values must be JSON-compatible (``dict`` with ``str`` keys,
``list``, ``str``, ``int``, finite ``float``, ``bool`` or ``None``); tuples,
sets, NaN and infinities are rejected.  Equality for ``test`` is type-aware:
``True`` never equals ``1``, while numbers compare by value (``1 == 1.0``).

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "ADD",
    "MISSING",
    "REMOVE",
    "REPLACE",
    "SUPPORTED_OPS",
    "TEST",
    "InvalidPatchError",
    "InvalidPointerError",
    "JsonPatchError",
    "JsonValue",
    "PatchApplyError",
    "PatchOperation",
    "PatchTestFailedError",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

ADD: Final = "add"
REMOVE: Final = "remove"
REPLACE: Final = "replace"
TEST: Final = "test"
SUPPORTED_OPS: Final = (ADD, REMOVE, REPLACE, TEST)

JsonValue = Union[None, bool, int, float, str, list, dict]

_MAX_DEPTH: Final = 512
_ARRAY_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")

class _Missing:
    """Sentinel type meaning "member not supplied" (distinct from JSON null)."""

    def __repr__(self) -> str:
        return "MISSING"

MISSING: Final = _Missing()

class JsonPatchError(Exception):
    """Base class for every error raised by this module."""

class InvalidPatchError(JsonPatchError, ValueError):
    """The patch document or one of its operations is malformed."""

class InvalidPointerError(JsonPatchError, ValueError):
    """A JSON Pointer string is malformed."""

class PatchApplyError(JsonPatchError):
    """An operation cannot be applied to the target document."""

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"operation {index}: {message}")
        self.index = index

class PatchTestFailedError(PatchApplyError):
    """A ``test`` operation found a value different from the expected one."""

@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and is required for ``add``,
    ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in SUPPORTED_OPS:
            raise InvalidPatchError(f"unsupported op: {self.op!r}")
        if type(self.path) is not str:
            raise InvalidPatchError("path must be a string")
        parse_pointer(self.path)
        if self.op == REMOVE:
            if self.value is not MISSING:
                raise InvalidPatchError("remove must not carry a value")
        else:
            if self.value is MISSING:
                raise InvalidPatchError(f"{self.op} requires a value")
            _validate_json(self.value, "value")

def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if type(pointer) is not str:
        raise InvalidPointerError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        token = _unescape(raw, pointer)
        tokens.append(token)
    return tuple(tokens)

def _unescape(raw: str, pointer: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(raw):
        char = raw[i]
        if char == "~":
            if i + 1 >= len(raw) or raw[i + 1] not in ("0", "1"):
                raise InvalidPointerError(f"invalid '~' escape in pointer {pointer!r}")
            out.append("~" if raw[i + 1] == "0" else "/")
            i += 2
        else:
            out.append(char)
            i += 1
    return "".join(out)

def _validate_json(value: Any, where: str, depth: int = 0, stack: frozenset[int] = frozenset()) -> None:
    """Raise InvalidPatchError unless ``value`` is strictly JSON-compatible."""
    if depth > _MAX_DEPTH:
        raise InvalidPatchError(f"{where}: nesting deeper than {_MAX_DEPTH}")
    kind = type(value)
    if value is None or kind is bool or kind is str or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise InvalidPatchError(f"{where}: non-finite float is not JSON")
        return
    if kind is list or kind is dict:
        if id(value) in stack:
            raise InvalidPatchError(f"{where}: circular reference")
        inner = stack | {id(value)}
        if kind is list:
            for position, item in enumerate(value):
                _validate_json(item, f"{where}[{position}]", depth + 1, inner)
        else:
            for key, item in value.items():
                if type(key) is not str:
                    raise InvalidPatchError(f"{where}: object keys must be strings")
                _validate_json(item, f"{where}.{key}", depth + 1, inner)
        return
    raise InvalidPatchError(f"{where}: unsupported type {kind.__name__}")

def _json_equal(left: Any, right: Any) -> bool:
    """Type-aware JSON equality: booleans never equal numbers, and null is distinct."""
    lk, rk = type(left), type(right)
    if lk is bool or rk is bool:
        return lk is rk and left == right
    if left is None or right is None:
        return left is right
    if lk in (int, float) and rk in (int, float):
        return left == right
    if lk is not rk:
        return False
    if lk is str:
        return left == right
    if lk is list:
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if lk is dict:
        if left.keys() != right.keys():
            return False
        return all(_json_equal(left[k], right[k]) for k in left)
    return False

def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw JSON Patch (a list of objects) into operations.

    Each object must have exactly the members ``op`` and ``path``, plus
    ``value`` for ``add``, ``replace`` and ``test``.  Unknown members are
    rejected rather than silently ignored.
    """
    if type(patch) is not list:
        raise InvalidPatchError("patch must be a list of operations")
    operations: list[PatchOperation] = []
    for index, entry in enumerate(patch):
        where = f"operation {index}"
        if type(entry) is not dict:
            raise InvalidPatchError(f"{where}: must be a JSON object")
        for key in entry:
            if type(key) is not str:
                raise InvalidPatchError(f"{where}: member names must be strings")
        if "op" not in entry or "path" not in entry:
            raise InvalidPatchError(f"{where}: 'op' and 'path' are required")
        allowed = {"op", "path", "value"} if entry["op"] in (ADD, REPLACE, TEST) else {"op", "path"}
        unknown = set(entry) - allowed
        if unknown:
            raise InvalidPatchError(f"{where}: unexpected member(s) {sorted(unknown)!r}")
        value = entry.get("value", MISSING)
        try:
            operations.append(PatchOperation(entry["op"], entry["path"], value))
        except (InvalidPatchError, InvalidPointerError) as exc:
            raise InvalidPatchError(f"{where}: {exc}") from None
    return tuple(operations)

def apply_patch(document: JsonValue, patch: Any) -> JsonValue:
    """Apply ``patch`` to ``document`` and return the new document.

    ``patch`` is a raw list of operation objects or a sequence of
    :class:`PatchOperation`.  The input document is never modified; on any
    error an exception is raised and no partial result escapes.
    """
    _validate_json(document, "document")
    if type(patch) in (list, tuple) and all(type(p) is PatchOperation for p in patch):
        operations = tuple(patch)
    else:
        operations = parse_patch(patch)

    working = copy.deepcopy(document)
    for index, op in enumerate(operations):
        working = _apply_one(working, op, index)
    return working

def _apply_one(document: Any, op: PatchOperation, index: int) -> Any:
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == REMOVE:
            raise PatchApplyError(index, "cannot remove the whole document")
        if op.op == TEST:
            if not _json_equal(document, op.value):
                raise PatchTestFailedError(index, "test failed at root")
            return document
        return copy.deepcopy(op.value)

    parent = _resolve_parent(document, tokens, index)
    last = tokens[-1]
    if op.op == TEST:
        current = _get_member(parent, last, index)
        if not _json_equal(current, op.value):
            raise PatchTestFailedError(index, f"test failed at {op.path!r}")
    elif op.op == ADD:
        if isinstance(parent, list):
            position = _array_position(last, len(parent), index, allow_end=True)
            parent.insert(position, copy.deepcopy(op.value))
        else:
            parent[last] = copy.deepcopy(op.value)
    elif op.op == REPLACE:
        _get_member(parent, last, index)
        if isinstance(parent, list):
            parent[_array_position(last, len(parent), index, allow_end=False)] = copy.deepcopy(op.value)
        else:
            parent[last] = copy.deepcopy(op.value)
    elif op.op == REMOVE:
        _get_member(parent, last, index)
        if isinstance(parent, list):
            del parent[_array_position(last, len(parent), index, allow_end=False)]
        else:
            del parent[last]
    return document

def _resolve_parent(document: Any, tokens: tuple[str, ...], index: int) -> Any:
    node = document
    for token in tokens[:-1]:
        node = _get_member(node, token, index)
    if not isinstance(node, (dict, list)):
        raise PatchApplyError(index, "parent location is not a container")
    return node

def _get_member(node: Any, token: str, index: int) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise PatchApplyError(index, f"member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_position(token, len(node), index, allow_end=False)]
    raise PatchApplyError(index, "cannot descend into a scalar value")

def _array_position(token: str, length: int, index: int, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return length
        raise PatchApplyError(index, "'-' is only valid for add")
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise PatchApplyError(index, f"invalid array index {token!r}")
    if len(token) > 18:  # far beyond any real array; also avoids int() digit limits
        raise PatchApplyError(index, "array index out of range")
    position = int(token)
    limit = length if allow_end else length - 1
    if position > limit:
        raise PatchApplyError(index, f"array index {position} out of range")
    return position
