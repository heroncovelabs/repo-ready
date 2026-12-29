"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  The public API is:

- :class:`PatchOperation`: a validated, frozen operation record.
- :func:`parse_patch`: validate a raw JSON patch document (a list of mappings)
  into a tuple of :class:`PatchOperation`.
- :func:`apply_patch`: apply operations to a JSON document and return a new
  document.  The input document is never mutated.  Application is atomic: the
  operations run against a deep copy, so on any failure the caller's document
  is untouched and no partial result is returned.
- :func:`parse_pointer`: split an RFC 6901 JSON Pointer into reference tokens.
- :func:`json_equal`: JSON-aware equality (``true`` is not ``1``).

JSON values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys.  Anything else, cyclic structures and
nesting deeper than :data:`MAX_DEPTH` are rejected with
:class:`InvalidPatchError`.  Operations that cannot be applied (missing
member, index out of range, failed ``test``) raise
:class:`PatchApplicationError`, or :class:`PatchTestFailure` for ``test``.
Both carry the zero-based ``index`` of the failing operation.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplicationError",
    "PatchOperation",
    "PatchTestFailure",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH: Final[int] = 200
OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_VALUE_OPS: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"~(?![01])")


class _Unset:
    """Sentinel type meaning "no value member given" (``None`` is valid JSON)."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Final[Any] = _Unset()


class JsonPatchError(Exception):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError, ValueError):
    """A document, pointer, value or operation record is malformed."""


class PatchApplicationError(JsonPatchError):
    """An operation cannot be applied to the document it was given."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


class PatchTestFailure(PatchApplicationError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    left unset for ``remove``.  Unhashable values make the record unhashable.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise InvalidPatchError(f"op must be a str, got {type(self.op).__name__}")
        if self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is UNSET:
                raise InvalidPatchError(f"{self.op} requires a value")
            _check_json(self.value, "value")
        elif self.value is not UNSET:
            raise InvalidPatchError("remove must not carry a value")

    @property
    def has_value(self) -> bool:
        return self.value is not UNSET


def parse_pointer(path: object) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if type(path) is not str:
        raise InvalidPatchError(f"path must be a str, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise InvalidPatchError(f"invalid '~' escape in path {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def json_equal(a: object, b: object) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) or isinstance(b, str):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


def _check_json(value: object, where: str, _depth: int = 0, _stack: frozenset[int] = frozenset()) -> None:
    """Raise :class:`InvalidPatchError` unless ``value`` is a JSON value."""
    if _depth > MAX_DEPTH:
        raise InvalidPatchError(f"{where} nested deeper than {MAX_DEPTH} levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{where} contains a non-finite float")
        return
    if isinstance(value, (list, dict)):
        if id(value) in _stack:
            raise InvalidPatchError(f"{where} contains a cycle")
        stack = _stack | {id(value)}
        if isinstance(value, list):
            for i, item in enumerate(value):
                _check_json(item, f"{where}[{i}]", _depth + 1, stack)
        else:
            for key, item in value.items():
                if type(key) is not str:
                    raise InvalidPatchError(f"{where} has a non-str key {key!r}")
                _check_json(item, f"{where}.{key}", _depth + 1, stack)
        return
    raise InvalidPatchError(f"{where} has unsupported type {type(value).__name__}")


def _operation_from_record(record: object, index: int) -> PatchOperation:
    if not isinstance(record, Mapping):
        raise InvalidPatchError(f"operation {index} must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise InvalidPatchError(f"operation {index} has unknown members {sorted(map(repr, unknown))}")
    if "op" not in record or "path" not in record:
        raise InvalidPatchError(f"operation {index} requires 'op' and 'path'")
    try:
        return PatchOperation(
            op=record["op"],
            path=record["path"],
            value=record["value"] if "value" in record else UNSET,
        )
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"operation {index}: {exc}") from None


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a list of mappings) into operations."""
    if not isinstance(patch, (list, tuple)):
        raise InvalidPatchError(f"patch must be a list, got {type(patch).__name__}")
    return tuple(_operation_from_record(rec, i) for i, rec in enumerate(patch))


def _normalize(operations: object) -> tuple[PatchOperation, ...]:
    if not isinstance(operations, (list, tuple)):
        raise InvalidPatchError(f"operations must be a list, got {type(operations).__name__}")
    result = []
    for i, item in enumerate(operations):
        if isinstance(item, PatchOperation):
            result.append(item)
        else:
            result.append(_operation_from_record(item, i))
    return tuple(result)


def _index(token: str, *, allow_end: bool, path: str) -> int | None:
    """Return the list index for ``token``; ``None`` means the ``-`` end marker."""
    if token == "-":
        if allow_end:
            return None
        raise PatchApplicationError(f"'-' is not a valid index here in {path!r}")
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r} in {path!r}")
    return int(token)


def _resolve(doc: Any, tokens: Sequence[str], path: str) -> Any:
    current = doc
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplicationError(f"member {token!r} not found for {path!r}")
            current = current[token]
        elif isinstance(current, list):
            idx = _index(token, allow_end=False, path=path)
            assert idx is not None
            if idx >= len(current):
                raise PatchApplicationError(f"index {idx} out of range for {path!r}")
            current = current[idx]
        else:
            raise PatchApplicationError(f"cannot descend into scalar for {path!r}")
    return current


def _apply_one(doc: Any, op: PatchOperation, path: str) -> Any:
    """Apply one operation to ``doc`` (mutating it) and return the new root."""
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise PatchApplicationError("cannot remove the whole document")
        if op.op == "test":
            if not json_equal(doc, op.value):
                raise PatchTestFailure(f"test failed at {path!r}")
            return doc
        return copy.deepcopy(op.value)

    parent = _resolve(doc, tokens[:-1], path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = copy.deepcopy(op.value)
            return doc
        if last not in parent:
            raise PatchApplicationError(f"member {last!r} not found for {path!r}")
        if op.op == "replace":
            parent[last] = copy.deepcopy(op.value)
        elif op.op == "remove":
            del parent[last]
        else:
            if not json_equal(parent[last], op.value):
                raise PatchTestFailure(f"test failed at {path!r}")
        return doc
    if isinstance(parent, list):
        if op.op == "add":
            idx = _index(last, allow_end=True, path=path)
            if idx is None:
                idx = len(parent)
            if idx > len(parent):
                raise PatchApplicationError(f"index {idx} out of range for {path!r}")
            parent.insert(idx, copy.deepcopy(op.value))
            return doc
        idx = _index(last, allow_end=False, path=path)
        assert idx is not None
        if idx >= len(parent):
            raise PatchApplicationError(f"index {idx} out of range for {path!r}")
        if op.op == "replace":
            parent[idx] = copy.deepcopy(op.value)
        elif op.op == "remove":
            del parent[idx]
        else:
            if not json_equal(parent[idx], op.value):
                raise PatchTestFailure(f"test failed at {path!r}")
        return doc
    raise PatchApplicationError(f"cannot descend into scalar for {path!r}")


def apply_patch(document: object, operations: object) -> Any:
    """Apply operations in order and return a new document.

    ``operations`` is a list or tuple whose items are :class:`PatchOperation`
    instances or raw mappings with ``op``, ``path`` and ``value`` members.
    The input ``document`` is never modified.  If any operation fails, the
    exception is raised and no result is returned, so the caller's data is
    left as it was.
    """
    _check_json(document, "document")
    ops = _normalize(operations)
    working = copy.deepcopy(document)
    for index, op in enumerate(ops):
        try:
            working = _apply_one(working, op, op.path)
        except PatchApplicationError as exc:
            exc.index = index
            raise
    return working
