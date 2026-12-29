"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers.  Documents and values must be JSON-compatible
(``dict`` with ``str`` keys, ``list``, ``str``, ``int``, finite ``float``,
``bool`` and ``None``); anything else is rejected before it is touched.

``apply_patch`` never mutates its input.  Operations run in order on a private
copy of the document, and the copy is returned only when every operation
succeeds.  If any operation fails, the caller's document is unchanged, which
gives atomic rollback without partial state.

``test`` compares JSON values strictly: booleans equal only booleans (so
``True`` does not match ``1``), numbers compare by value, and ``null`` matches
only ``null``.  Only the standard library is used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "JsonPointerError",
    "PatchOperation",
    "PatchTestFailed",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
MAX_DEPTH: Final[int] = 256

_VALUE_REQUIRED: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_ALLOWED_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})


class JsonPatchError(ValueError):
    """Raised for malformed patches, malformed documents and failed operations."""


class JsonPointerError(JsonPatchError):
    """Raised for malformed JSON Pointer strings."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match the document."""


class _Missing:
    """Sentinel type marking an absent ``value`` member (``None`` is valid JSON)."""

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and is a JSON-compatible value
    (including ``None``) for ``add``, ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported operation: {self.op!r}")
        if type(self.path) is not str:
            raise JsonPatchError("path must be a str")
        parse_pointer(self.path)
        if self.op in _VALUE_REQUIRED:
            if self.value is MISSING:
                raise JsonPatchError(f"{self.op} operation requires a value")
            validate_json_value(self.value)
        elif self.value is not MISSING:
            raise JsonPatchError("remove operation must not have a value")


def validate_json_value(value: Any) -> None:
    """Raise :class:`JsonPatchError` unless ``value`` is JSON-compatible.

    Containers are checked for cycles and for nesting deeper than
    :data:`MAX_DEPTH`.  Floats must be finite.  Dict keys must be ``str``.
    """
    _validate(value, 0, set())


def _validate(value: Any, depth: int, active: set[int]) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"JSON value nested deeper than {MAX_DEPTH}")
    kind = type(value)
    if value is None or kind is bool or kind is str or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise JsonPatchError("non-finite float is not valid JSON")
        return
    if kind is dict:
        ident = id(value)
        if ident in active:
            raise JsonPatchError("cyclic structure is not valid JSON")
        active.add(ident)
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchError("object keys must be str")
            _validate(item, depth + 1, active)
        active.discard(ident)
        return
    if kind is list:
        ident = id(value)
        if ident in active:
            raise JsonPatchError("cyclic structure is not valid JSON")
        active.add(ident)
        for item in value:
            _validate(item, depth + 1, active)
        active.discard(ident)
        return
    raise JsonPatchError(f"unsupported JSON value type: {kind.__name__}")


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into reference tokens.

    ``""`` addresses the whole document and yields ``()``.  Any other pointer
    must start with ``/``.  ``~1`` decodes to ``/`` and ``~0`` to ``~``; any
    other ``~`` sequence is an error.
    """
    if type(pointer) is not str:
        raise JsonPointerError("pointer must be a str")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        token: list[str] = []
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
                    raise JsonPointerError(f"invalid escape in pointer: {pointer!r}")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


def _parse_index(token: str, pointer: str) -> int:
    if not token.isascii() or not token.isdigit():
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    if len(token) > 1 and token[0] == "0":
        raise JsonPointerError(f"array index has leading zero: {token!r}")
    return int(token)


def _copy(value: Any) -> Any:
    """Return a fresh copy of already-validated JSON data."""
    kind = type(value)
    if kind is dict:
        return {key: _copy(item) for key, item in value.items()}
    if kind is list:
        return [_copy(item) for item in value]
    return value


def json_equal(left: Any, right: Any) -> bool:
    """Strict JSON equality: booleans never equal numbers."""
    lk, rk = type(left), type(right)
    if lk is bool or rk is bool:
        return lk is rk and left == right
    if left is None or right is None:
        return left is right
    if lk is str or rk is str:
        return lk is rk and left == right
    if lk in (int, float) and rk in (int, float):
        return left == right
    if lk is dict and rk is dict:
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    if lk is list and rk is list:
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    return False


def _resolve_parent(doc: Any, tokens: tuple[str, ...], path: str) -> tuple[Any, str]:
    """Return ``(parent, last_token)`` for a non-empty token tuple."""
    node = doc
    for token in tokens[:-1]:
        if type(node) is dict:
            if token not in node:
                raise JsonPatchError(f"path does not exist: {path!r}")
            node = node[token]
        elif type(node) is list:
            idx = _parse_index(token, path)
            if idx >= len(node):
                raise JsonPatchError(f"path does not exist: {path!r}")
            node = node[idx]
        else:
            raise JsonPatchError(f"path does not exist: {path!r}")
    return node, tokens[-1]


def _op_add(doc: Any, tokens: tuple[str, ...], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _resolve_parent(doc, tokens, path)
    if type(parent) is dict:
        parent[last] = value
    elif type(parent) is list:
        if last == "-":
            parent.append(value)
        else:
            idx = _parse_index(last, path)
            if idx > len(parent):
                raise JsonPatchError(f"array index out of range: {path!r}")
            parent.insert(idx, value)
    else:
        raise JsonPatchError(f"cannot address member {last!r} inside a scalar: {path!r}")
    return doc


def _op_remove(doc: Any, tokens: tuple[str, ...], path: str) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent, last = _resolve_parent(doc, tokens, path)
    if type(parent) is dict:
        if last not in parent:
            raise JsonPatchError(f"path does not exist: {path!r}")
        del parent[last]
    elif type(parent) is list:
        idx = _parse_index(last, path)
        if idx >= len(parent):
            raise JsonPatchError(f"path does not exist: {path!r}")
        del parent[idx]
    else:
        raise JsonPatchError(f"cannot address member {last!r} inside a scalar: {path!r}")
    return doc


def _op_replace(doc: Any, tokens: tuple[str, ...], path: str, value: Any) -> Any:
    if not tokens:
        return value
    parent, last = _resolve_parent(doc, tokens, path)
    if type(parent) is dict:
        if last not in parent:
            raise JsonPatchError(f"path does not exist: {path!r}")
        parent[last] = value
    elif type(parent) is list:
        idx = _parse_index(last, path)
        if idx >= len(parent):
            raise JsonPatchError(f"path does not exist: {path!r}")
        parent[idx] = value
    else:
        raise JsonPatchError(f"cannot address member {last!r} inside a scalar: {path!r}")
    return doc


def _op_test(doc: Any, tokens: tuple[str, ...], path: str, value: Any) -> Any:
    node = doc
    for token in tokens:
        if type(node) is dict:
            if token not in node:
                raise JsonPatchError(f"path does not exist: {path!r}")
            node = node[token]
        elif type(node) is list:
            idx = _parse_index(token, path)
            if idx >= len(node):
                raise JsonPatchError(f"path does not exist: {path!r}")
            node = node[idx]
        else:
            raise JsonPatchError(f"path does not exist: {path!r}")
    if not json_equal(node, value):
        raise PatchTestFailed(f"test failed at {path!r}")
    return doc


def parse_patch(raw: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch given as a sequence of mappings or ``PatchOperation``.

    Each mapping must contain ``op`` and ``path``, plus ``value`` for
    ``add``/``replace``/``test`` and no ``value`` for ``remove``.  Unknown
    members (including ``from``, which belongs to the unsupported ``move`` and
    ``copy``) are rejected.  A ``list`` or ``tuple`` is required at top level.
    """
    if type(raw) not in (list, tuple):
        raise JsonPatchError("patch must be a list or tuple of operations")
    ops: list[PatchOperation] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, PatchOperation):
            ops.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise JsonPatchError(f"operation {index} must be a mapping")
        for key in entry:
            if type(key) is not str or key not in _ALLOWED_KEYS:
                raise JsonPatchError(f"operation {index} has unknown member {key!r}")
        if "op" not in entry or "path" not in entry:
            raise JsonPatchError(f"operation {index} requires 'op' and 'path'")
        value = entry["value"] if "value" in entry else MISSING
        ops.append(PatchOperation(op=entry["op"], path=entry["path"], value=value))
    return tuple(ops)


def apply_patch(document: Any, operations: Sequence[Any]) -> Any:
    """Apply ``operations`` in order and return the patched document.

    ``document`` must be JSON-compatible and is never mutated.  ``operations``
    is validated with :func:`parse_patch`.  On any failure a
    :class:`JsonPatchError` (or subclass) is raised and no result is returned,
    so the caller's document remains exactly as it was.
    """
    validate_json_value(document)
    ops = parse_patch(operations)
    result = _copy(document)
    for op in ops:
        tokens = parse_pointer(op.path)
        if op.op == "add":
            result = _op_add(result, tokens, op.path, _copy(op.value))
        elif op.op == "remove":
            result = _op_remove(result, tokens, op.path)
        elif op.op == "replace":
            result = _op_replace(result, tokens, op.path, _copy(op.value))
        else:
            result = _op_test(result, tokens, op.path, op.value)
    return result
