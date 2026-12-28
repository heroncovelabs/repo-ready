"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  Paths are RFC 6901 JSON Pointers.

Public API
----------
:class:`PatchOperation`
    Frozen, validated record of one operation.
:func:`parse_pointer`
    Split a JSON Pointer into unescaped reference tokens.
:func:`parse_patch`
    Validate a JSON Patch document (a list of mappings or operations).
:func:`apply_patch`
    Return a patched copy of a document.  The input is never modified.

Error model
-----------
:class:`InvalidPatchError` (a :class:`JsonPatchError`, hence ``ValueError``)
    The patch, an operation, a pointer or a JSON value is malformed.
:class:`PatchApplyError` (a :class:`JsonPatchError`)
    A well-formed operation cannot be applied: missing target, index out of
    range, failed ``test``, or an attempt to remove the whole document.

Atomicity
---------
:func:`apply_patch` validates everything first, then applies the operations in
order to a private deep copy.  If any operation fails the copy is discarded and
the exception propagates, so the caller's document is left untouched (rollback
by construction).  On success a new document is returned.

Values
------
JSON values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys.  Tuples, sets, NaN and infinities are
rejected.  Documents nested deeper than :data:`MAX_DEPTH` or containing cycles
are rejected.  Output never aliases the patch's values.

Ordering is fully deterministic: operations run in list order, and object keys
keep their insertion order.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplyError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

#: Maximum nesting depth accepted for JSON values.
MAX_DEPTH = 512

#: Operations supported by this subset.
OPERATIONS = frozenset({"add", "remove", "replace", "test"})

_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_OP_KEYS = frozenset({"op", "path", "value"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation, pointer or JSON value is malformed."""


class PatchApplyError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


class _Unset:
    """Type of the :data:`UNSET` sentinel ("no value member was given")."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


# ---------------------------------------------------------------------------
# JSON value helpers
# ---------------------------------------------------------------------------

def _check_json(value: Any, where: str, depth: int = 0, active: frozenset[int] = frozenset()) -> None:
    """Raise :class:`InvalidPatchError` unless ``value`` is a JSON value."""
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{where}: nesting deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{where}: non-finite number {value!r}")
        return
    if isinstance(value, (list, dict)):
        ident = id(value)
        if ident in active:
            raise InvalidPatchError(f"{where}: cyclic reference")
        inner = active | {ident}
        if isinstance(value, list):
            for i, item in enumerate(value):
                _check_json(item, f"{where}/{i}", depth + 1, inner)
        else:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise InvalidPatchError(f"{where}: object key {key!r} is not a string")
                _check_json(item, f"{where}/{key}", depth + 1, inner)
        return
    raise InvalidPatchError(f"{where}: unsupported JSON value of type {type(value).__name__}")


def _clone(value: Any) -> Any:
    """Deep-copy a value already validated by :func:`_check_json`."""
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def _json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON values; ``True`` is never equal to ``1``."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list)
            and isinstance(b, list)
            and len(a) == len(b)
            and all(_json_equal(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return False


# ---------------------------------------------------------------------------
# Pointers
# ---------------------------------------------------------------------------

def parse_pointer(path: Any) -> tuple[str, ...]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` denotes the whole document and yields ``()``.  Any other pointer must
    start with ``/``; ``~1`` decodes to ``/`` and ``~0`` to ``~``.  Other ``~``
    escapes are rejected.
    """
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path {path!r} must be empty or start with '/'")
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
                    raise InvalidPatchError(f"path {path!r} has an invalid '~' escape")
                i += 2
            else:
                token.append(ch)
                i += 1
        tokens.append("".join(token))
    return tuple(tokens)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`UNSET` when no value member was given.  It must be
    given for ``add``, ``replace`` and ``test`` and must be absent for
    ``remove``.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise InvalidPatchError(f"op must be a string, not {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _OPS_WITH_VALUE:
            if self.value is UNSET:
                raise InvalidPatchError(f"{self.op} at {self.path!r} requires a value")
            _check_json(self.value, f"{self.op} value at {self.path!r}")
        elif self.value is not UNSET:
            raise InvalidPatchError(f"remove at {self.path!r} must not carry a value")


PatchLike = Union[PatchOperation, Mapping]


def _to_operation(item: Any, index: int) -> PatchOperation:
    if isinstance(item, PatchOperation):
        return item
    if not isinstance(item, Mapping):
        raise InvalidPatchError(f"operation {index} must be a mapping, not {type(item).__name__}")
    unknown = sorted((repr(k) for k in item.keys() if k not in _OP_KEYS))
    if unknown:
        raise InvalidPatchError(f"operation {index} has unknown member(s) {', '.join(unknown)}")
    for required in ("op", "path"):
        if required not in item:
            raise InvalidPatchError(f"operation {index} is missing {required!r}")
    value = item["value"] if "value" in item else UNSET
    try:
        return PatchOperation(op=item["op"], path=item["path"], value=value)
    except JsonPatchError as exc:
        raise InvalidPatchError(f"operation {index}: {exc}") from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch document and return its operations in order.

    ``patch`` must be a list or tuple whose items are mappings with the members
    ``op``, ``path`` and, where applicable, ``value``; or :class:`PatchOperation`
    instances.  Unknown members are rejected.
    """
    if not isinstance(patch, (list, tuple)):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    return tuple(_to_operation(item, i) for i, item in enumerate(patch))


def _index(token: str, path_desc: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchApplyError(f"{path_desc}: {token!r} is not a valid array index")
    return int(token)


def _child(container: Any, token: str, path_desc: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PatchApplyError(f"{path_desc}: key {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        idx = _index(token, path_desc)
        if idx >= len(container):
            raise PatchApplyError(f"{path_desc}: index {idx} out of range")
        return container[idx]
    raise PatchApplyError(f"{path_desc}: cannot descend into a {type(container).__name__} value")


def _apply_one(root: Any, op: PatchOperation, desc: str) -> Any:
    """Apply one operation to ``root`` (a private copy) and return the new root."""
    tokens = parse_pointer(op.path)

    if not tokens:
        if op.op in ("add", "replace"):
            return _clone(op.value)
        if op.op == "test":
            if not _json_equal(root, op.value):
                raise PatchApplyError(f"{desc}: test failed at the document root")
            return root
        raise PatchApplyError(f"{desc}: cannot remove the document root")

    parent = root
    for token in tokens[:-1]:
        parent = _child(parent, token, desc)
    last = tokens[-1]

    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = _clone(op.value)
        elif last not in parent:
            raise PatchApplyError(f"{desc}: key {last!r} does not exist")
        elif op.op == "replace":
            parent[last] = _clone(op.value)
        elif op.op == "remove":
            del parent[last]
        else:  # test
            if not _json_equal(parent[last], op.value):
                raise PatchApplyError(f"{desc}: test failed at {op.path!r}")
        return root

    if isinstance(parent, list):
        if op.op == "add":
            if last == "-":
                idx = len(parent)
            else:
                idx = _index(last, desc)
                if idx > len(parent):
                    raise PatchApplyError(f"{desc}: index {idx} out of range")
            parent.insert(idx, _clone(op.value))
            return root
        if last == "-":
            raise PatchApplyError(f"{desc}: '-' is only valid for add")
        idx = _index(last, desc)
        if idx >= len(parent):
            raise PatchApplyError(f"{desc}: index {idx} out of range")
        if op.op == "replace":
            parent[idx] = _clone(op.value)
        elif op.op == "remove":
            del parent[idx]
        else:  # test
            if not _json_equal(parent[idx], op.value):
                raise PatchApplyError(f"{desc}: test failed at {op.path!r}")
        return root

    raise PatchApplyError(f"{desc}: cannot index into a {type(parent).__name__} value")


def apply_patch(document: Any, patch: Any) -> Any:
    """Return ``document`` with the JSON Patch ``patch`` applied.

    Everything is validated before anything is applied.  Operations run in
    order on a private copy; on any error the copy is dropped, the error is
    raised, and ``document`` is left unchanged.  ``document`` must be a JSON
    value (see module docstring).
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = _clone(document)
    for index, op in enumerate(operations):
        desc = f"operation {index} ({op.op} {op.path!r})"
        working = _apply_one(working, op, desc)
    return working
