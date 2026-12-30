"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  :func:`apply_patch` takes a JSON document and a
sequence of operations and returns a *new* document; the input is never
mutated.  Operations are applied in order to a private copy, so a failing
operation discards that copy and leaves the caller's document untouched
(atomic rollback).

Each operation is a mapping (or :class:`PatchOperation`) with exactly these
members:

- ``op``: one of ``"add"``, ``"remove"``, ``"replace"``, ``"test"``;
- ``path``: an RFC 6901 JSON Pointer (``""`` addresses the whole document);
- ``value``: required for ``add``, ``replace`` and ``test``, forbidden for
  ``remove``.

JSON values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys, nested at most
:data:`MAX_DEPTH` levels.  Tuples, sets, NaN and infinities are rejected.

Errors:

- :class:`InvalidPatchError` (a :class:`JsonPatchError`): malformed
  operations, pointers, values or documents;
- :class:`PatchApplyError` (a :class:`JsonPatchError`): a well-formed
  operation that cannot be applied (missing target, bad index, failed
  ``test``).

Object members keep their insertion order and ``add`` appends new members,
so the result is deterministic for a given input.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "NO_VALUE",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplyError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "validate_json",
]

OPERATIONS: tuple[str, ...] = ("add", "remove", "replace", "test")
MAX_DEPTH = 200

_OPERATION_MEMBERS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_MAX_INDEX_DIGITS = 18


class NoValueType:
    """Sentinel type for an absent ``value`` member."""

    _instance: NoValueType | None = None

    def __new__(cls) -> NoValueType:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "NO_VALUE"

    def __reduce__(self) -> str:
        return "NO_VALUE"


NO_VALUE: Any = NoValueType()


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation, pointer, value or document is malformed."""


class PatchApplyError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


# ---------------------------------------------------------------------------
# JSON value validation and copying
# ---------------------------------------------------------------------------


def validate_json(value: Any, *, what: str = "value") -> None:
    """Raise :class:`InvalidPatchError` unless *value* is a JSON value."""
    _check_json(value, what, 0)


def _check_json(value: Any, what: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{what} nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{what} must be a finite number, got {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json(item, f"{what}[{index}]", depth + 1)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(
                    f"{what} object keys must be str, got {type(key).__name__}"
                )
            _check_json(item, f"{what}.{key}", depth + 1)
        return
    raise InvalidPatchError(f"{what} has unsupported type {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    """Return a plain, fully independent copy of an already-validated value."""
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _copy_json(item) for key, item in value.items()}
    return value


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values as RFC 6902 ``test`` does.

    ``bool`` never equals a number, so ``true`` is not ``1``; ``int`` and
    ``float`` compare by numeric value, so ``1`` equals ``1.0``.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(
            json_equal(left[key], right[key]) for key in left
        )
    return False


# ---------------------------------------------------------------------------
# JSON Pointer (RFC 6901)
# ---------------------------------------------------------------------------


def parse_pointer(path: Any) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` gives ``()`` (the whole document); ``"/"`` gives ``("",)``.
    """
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be str, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        tokens.append(_unescape(raw, path))
    return tuple(tokens)


def _unescape(raw: str, path: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        char = raw[i]
        if char != "~":
            out.append(char)
            i += 1
            continue
        if i + 1 >= len(raw) or raw[i + 1] not in "01":
            raise InvalidPatchError(f"invalid '~' escape in path {path!r}")
        out.append("/" if raw[i + 1] == "1" else "~")
        i += 2
    return "".join(out)


def _array_index(token: str, path: str, *, allow_dash: bool) -> int | None:
    """Return the list index named by *token*, or ``None`` for ``"-"``."""
    if token == "-" and allow_dash:
        return None
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplyError(f"invalid array index {token!r} in path {path!r}")
    if len(token) > _MAX_INDEX_DIGITS:
        raise PatchApplyError(f"array index {token!r} out of range in path {path!r}")
    return int(token)


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PatchOperation:
    """One validated RFC 6902 operation.

    ``value`` is a private JSON copy for ``add``, ``replace`` and ``test``,
    and :data:`NO_VALUE` for ``remove``.
    """

    op: str
    path: str
    value: Any = NO_VALUE

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise InvalidPatchError(f"op must be str, got {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise InvalidPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(OPERATIONS)}"
            )
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not NO_VALUE:
                raise InvalidPatchError("remove operation must not have a value")
            return
        if self.value is NO_VALUE:
            raise InvalidPatchError(f"{self.op} operation requires a value")
        validate_json(self.value, what="value")
        object.__setattr__(self, "value", _copy_json(self.value))


def _parse_operation(record: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, Mapping):
        raise InvalidPatchError(f"{where} must be a mapping, got {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise InvalidPatchError(f"{where} member names must be str")
    unknown = set(record) - _OPERATION_MEMBERS
    if unknown:
        raise InvalidPatchError(f"{where} has unknown members: {sorted(unknown)}")
    for member in ("op", "path"):
        if member not in record:
            raise InvalidPatchError(f"{where} is missing '{member}'")
    value = record["value"] if "value" in record else NO_VALUE
    try:
        return PatchOperation(record["op"], record["path"], value)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"{where}: {exc}") from None


def _locate(doc: Any, tokens: Sequence[str], path: str) -> Any:
    """Return the node addressed by *tokens*; every step must exist."""
    node = doc
    for token in tokens:
        if isinstance(node, list):
            node = node[_checked_index(token, node, path, allow_end=False)]
        elif isinstance(node, dict) and token in node:
            node = node[token]
        else:
            raise PatchApplyError(f"path {path!r} does not exist")
    return node


def _checked_index(token: str, items: list[Any], path: str, *, allow_end: bool) -> int:
    index = _array_index(token, path, allow_dash=False)
    limit = len(items) if allow_end else len(items) - 1
    if index is None or index > limit:
        raise PatchApplyError(f"array index {token!r} out of range in path {path!r}")
    return index


def _apply_one(doc: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    path = operation.path
    kind = operation.op

    if kind == "test":
        target = _locate(doc, tokens, path)
        if not json_equal(target, operation.value):
            raise PatchApplyError(f"test failed at path {path!r}")
        return doc

    if not tokens:
        if kind == "remove":
            raise PatchApplyError("cannot remove the whole document")
        return _copy_json(operation.value)

    parent = _locate(doc, tokens[:-1], path)
    last = tokens[-1]

    if isinstance(parent, dict):
        if kind == "add":
            parent[last] = _copy_json(operation.value)
        elif last not in parent:
            raise PatchApplyError(f"path {path!r} does not exist")
        elif kind == "remove":
            del parent[last]
        else:
            parent[last] = _copy_json(operation.value)
        return doc

    if isinstance(parent, list):
        if kind == "add":
            index = _checked_index_for_add(last, parent, path)
            parent.insert(index, _copy_json(operation.value))
        elif kind == "remove":
            del parent[_checked_index(last, parent, path, allow_end=False)]
        else:
            index = _checked_index(last, parent, path, allow_end=False)
            parent[index] = _copy_json(operation.value)
        return doc

    raise PatchApplyError(f"path {path!r} does not exist")


def _checked_index_for_add(token: str, items: list[Any], path: str) -> int:
    index = _array_index(token, path, allow_dash=True)
    if index is None:
        return len(items)
    if index > len(items):
        raise PatchApplyError(f"array index {token!r} out of range in path {path!r}")
    return index


def apply_patch(document: Any, operations: Any) -> Any:
    """Apply RFC 6902 *operations* to *document* and return the new document.

    *operations* must be a list or tuple of mappings or
    :class:`PatchOperation` values.  An empty sequence returns a copy of
    *document*.  The input is never mutated; if any operation fails, the
    error is raised and no partial result escapes.

    Raises :class:`InvalidPatchError` for malformed input (checked before
    anything is applied) and :class:`PatchApplyError` for an operation that
    cannot be applied, naming its index.
    """
    validate_json(document, what="document")
    if not isinstance(operations, (list, tuple)):
        raise InvalidPatchError(
            f"operations must be a list or tuple, got {type(operations).__name__}"
        )
    parsed = [_parse_operation(record, index) for index, record in enumerate(operations)]

    working = _copy_json(document)
    for index, operation in enumerate(parsed):
        try:
            working = _apply_one(working, operation)
        except PatchApplyError as exc:
            raise PatchApplyError(f"operation {index} ({operation.op}) failed: {exc}") from None
    return working
