"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Patch documents are validated completely before any operation runs, and
operations are applied to a deep copy of the target document.  If any
operation fails the original document is left untouched, so a failed patch
is always rolled back atomically.

Pointers follow RFC 6901: ``""`` addresses the whole document and ``/a/0``
addresses member ``a`` followed by array index ``0``.  ``~1`` and ``~0`` are
the only valid escapes.  Array indices must be canonical non-negative
integers (no sign, no leading zeros); ``-`` is accepted only by ``add`` and
appends to an array.

Values must be JSON-compatible: ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with string keys.  ``move`` and ``copy`` are not
supported and are rejected as unknown operations.

Errors
------
:class:`InvalidPatchError`
    The patch document, a record, a pointer or a value is malformed.
:class:`PatchApplicationError`
    An operation cannot be applied to the document (missing path, bad index,
    ...).  :class:`PatchTestFailedError` is raised for a failed ``test``.
All errors derive from :class:`JsonPatchError`, which is a :class:`ValueError`.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "SUPPORTED_OPS",
    "JsonPatchError",
    "InvalidPatchError",
    "PatchApplicationError",
    "PatchTestFailedError",
    "PatchOperation",
    "parse_pointer",
    "parse_patch",
    "apply_operations",
    "apply_patch",
]

SUPPORTED_OPS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")

_VALUE_OPS: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch document, record, pointer or value is malformed."""


class PatchApplicationError(JsonPatchError):
    """An operation cannot be applied to the target document."""


class PatchTestFailedError(PatchApplicationError):
    """A ``test`` operation found a value different from the expected one."""


class _Missing:
    """Sentinel for an absent ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<missing>"

    def __reduce__(self) -> str:
        return "_MISSING"


_MISSING: Final[Any] = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`_MISSING` for ``remove`` and must be present for
    ``add``, ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise InvalidPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise InvalidPatchError(f"op {self.op!r} requires a value")
            _check_json(self.value, "value")
        elif self.value is not _MISSING:
            raise InvalidPatchError(f"op {self.op!r} must not have a value")


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path {path!r} must be empty or start with '/'")
    tokens: list[str] = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise InvalidPatchError(f"path {path!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw JSON patch (a list of operation objects).

    Returns the operations as a tuple in their original order.
    """
    if not isinstance(patch, list):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    return tuple(_parse_record(record, index) for index, record in enumerate(patch))


def _parse_record(record: object, index: int) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(record, dict):
        raise InvalidPatchError(f"{where}: must be an object")
    for key in ("op", "path"):
        if key not in record:
            raise InvalidPatchError(f"{where}: missing member {key!r}")
    op = record["op"]
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise InvalidPatchError(f"{where}: unsupported op {op!r}")
    allowed = {"op", "path"} | ({"value"} if op in _VALUE_OPS else set())
    unknown = sorted(str(key) for key in record if key not in allowed)
    if unknown:
        raise InvalidPatchError(f"{where}: unexpected member(s) {', '.join(unknown)}")
    if op in _VALUE_OPS and "value" not in record:
        raise InvalidPatchError(f"{where}: op {op!r} requires a value")
    value = record["value"] if op in _VALUE_OPS else _MISSING
    try:
        return PatchOperation(op=op, path=record["path"], value=value)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"{where}: {exc}") from exc


def _check_json(value: object, where: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{where}: non-finite number")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(f"{where}: object keys must be strings")
            _check_json(item, f"{where}.{key}")
        return
    raise InvalidPatchError(f"{where}: unsupported type {type(value).__name__}")


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right


def _index(token: str, length: int, *, end: bool = False, dash: bool = False) -> int:
    """Resolve an array token.  ``end`` allows ``length``; ``dash`` allows ``-``."""
    if dash and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r}")
    position = int(token)
    limit = length if end else length - 1
    if position > limit:
        raise PatchApplicationError(f"array index {position} out of range")
    return position


def _walk(document: Any, tokens: tuple[str, ...]) -> Any:
    """Return the value addressed by ``tokens``; it must exist."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplicationError(f"path member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current))]
        else:
            raise PatchApplicationError(f"cannot descend into scalar at {token!r}")
    return current


def _parent(document: Any, tokens: tuple[str, ...]) -> Any:
    """Return the container holding the final token of a non-empty ``tokens``."""
    parent = _walk(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise PatchApplicationError("parent of target is not a container")
    return parent


def _add(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_index(last, len(parent), end=True, dash=True), value)
    return document


def _remove(document: Any, tokens: tuple[str, ...]) -> Any:
    if not tokens:
        raise PatchApplicationError("cannot remove the document root")
    parent = _parent(document, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchApplicationError(f"path member {last!r} does not exist")
        del parent[last]
    else:
        del parent[_index(last, len(parent))]
    return document


def _replace(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchApplicationError(f"path member {last!r} does not exist")
        parent[last] = value
    else:
        parent[_index(last, len(parent))] = value
    return document


def _test(document: Any, tokens: tuple[str, ...], value: Any) -> Any:
    actual = _walk(document, tokens)
    if not _json_equal(actual, value):
        raise PatchTestFailedError(f"test failed at {'/' + '/'.join(tokens)!r}")
    return document


def apply_operations(document: Any, operations: tuple[PatchOperation, ...]) -> Any:
    """Apply validated operations in order and return the new document.

    The input document is never modified.  If any operation fails, the
    exception propagates and no partial result is returned.
    """
    _check_json(document, "document")
    if not isinstance(operations, tuple) or not all(
        isinstance(item, PatchOperation) for item in operations
    ):
        raise InvalidPatchError("operations must be a tuple of PatchOperation")
    working = copy.deepcopy(document)
    for operation in operations:
        tokens = parse_pointer(operation.path)
        if operation.op == "remove":
            working = _remove(working, tokens)
        else:
            value = copy.deepcopy(operation.value)
            if operation.op == "add":
                working = _add(working, tokens, value)
            elif operation.op == "replace":
                working = _replace(working, tokens, value)
            else:
                working = _test(working, tokens, value)
    return working


def apply_patch(document: Any, patch: object) -> Any:
    """Validate a raw JSON patch and apply it to ``document``.

    Returns the patched copy.  The patch is fully validated before any
    operation runs, and the original ``document`` is never modified.
    """
    return apply_operations(document, parse_patch(patch))
