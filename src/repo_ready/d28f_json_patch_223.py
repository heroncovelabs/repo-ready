"""Apply a subset of RFC 6902 JSON Patch (``add``, ``remove``, ``replace``, ``test``).

Pure standard library.  Paths are RFC 6901 JSON Pointers.  Operations are
applied in the order given, to a deep copy of the document, so the input is
never mutated and a failing operation leaves nothing behind: either every
operation succeeds and the patched copy is returned, or a
:class:`PatchApplyError` is raised and no result is produced (atomic rollback).

Operation records are mappings with exactly the keys ``op`` and ``path`` plus
``value`` for ``add``, ``replace`` and ``test``.  ``remove`` takes no value.
``move``, ``copy`` and the ``from`` key are not supported and are rejected.
Values must be JSON data: ``None``, ``bool``, finite ``float``, ``int``,
``str``, ``list`` and ``dict`` with ``str`` keys.

Errors derive from :class:`PatchError` (a ``ValueError``):

- :class:`PatchValidationError`: the records or pointers are malformed;
- :class:`PatchApplyError`: a well-formed operation does not fit the document.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "OPERATIONS",
    "MISSING",
    "PatchApplyError",
    "PatchError",
    "PatchOperation",
    "PatchValidationError",
    "apply_patch",
    "parse_operation",
    "parse_pointer",
]

#: Supported operation names, in the order given by RFC 6902.
OPERATIONS: Final = ("add", "remove", "replace", "test")

_RECORD_KEYS: Final = frozenset({"op", "path", "value"})
_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final = re.compile(r"~(?![01])")


class PatchError(ValueError):
    """Base class for every JSON Patch failure."""


class PatchValidationError(PatchError):
    """A patch record, operation or JSON Pointer is malformed."""


class PatchApplyError(PatchError):
    """A well-formed operation cannot be applied to the document."""


class _Missing:
    """Sentinel type for an absent ``value``."""

    def __repr__(self) -> str:
        return "MISSING"


#: Sentinel meaning "no value supplied".
MISSING: Final = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation."""

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise PatchValidationError(
                f"unsupported op {self.op!r}; expected one of {', '.join(OPERATIONS)}"
            )
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise PatchValidationError("'remove' does not take a value")
        else:
            if self.value is MISSING:
                raise PatchValidationError(f"{self.op!r} requires a value")
            _check_json(self.value, "value")


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.
    """
    if not isinstance(path, str):
        raise PatchValidationError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchValidationError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise PatchValidationError(f"invalid '~' escape in path {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_operation(record: Any) -> PatchOperation:
    """Build a :class:`PatchOperation` from a mapping record.

    Unknown keys, missing ``op`` or ``path``, and non-mapping records are
    rejected with :class:`PatchValidationError`.
    """
    if not isinstance(record, Mapping):
        raise PatchValidationError(
            f"operation must be a mapping, not {type(record).__name__}"
        )
    unknown = sorted((repr(key) for key in record if key not in _RECORD_KEYS))
    if unknown:
        raise PatchValidationError(f"unknown operation keys: {', '.join(unknown)}")
    for key in ("op", "path"):
        if key not in record:
            raise PatchValidationError(f"operation is missing {key!r}")
    value = record["value"] if "value" in record else MISSING
    return PatchOperation(op=record["op"], path=record["path"], value=value)


def apply_patch(document: Any, operations: Iterable[Any]) -> Any:
    """Return a patched copy of ``document``; the input is never modified.

    ``operations`` is an iterable of :class:`PatchOperation` objects or of
    mapping records accepted by :func:`parse_operation`.  All records are
    validated before anything is applied.  If any operation fails, a
    :class:`PatchApplyError` is raised and no partial result is returned.
    """
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(
        operations, Iterable
    ):
        raise PatchValidationError("operations must be a list of operation records")
    ops = [
        op if isinstance(op, PatchOperation) else parse_operation(op)
        for op in operations
    ]

    result = copy.deepcopy(document)
    for index, operation in enumerate(ops):
        try:
            result = _apply_one(result, operation)
        except PatchApplyError as exc:
            raise PatchApplyError(
                f"operation {index} ({operation.op} {operation.path!r}) failed: {exc}"
            ) from None
    return result


def _check_json(value: Any, where: str) -> None:
    """Reject anything that is not plain JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError(f"{where} must be a finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchValidationError(f"{where} has a non-string object key")
            _check_json(item, where)
        return
    raise PatchValidationError(
        f"{where} is not JSON data: {type(value).__name__}"
    )


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; ``true`` never equals ``1`` and ``false`` never equals ``0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _index(token: str, length: int, *, allow_end: bool) -> int:
    """Resolve an array token; ``allow_end`` permits ``-`` and the slot past the end."""
    if token == "-":
        if allow_end:
            return length
        raise PatchApplyError("'-' is only valid as the index for 'add'")
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplyError(f"invalid array index {token!r}")
    position = int(token)
    limit = length if allow_end else length - 1
    if position > limit:
        raise PatchApplyError(f"array index {position} out of range")
    return position


def _get(document: Any, tokens: tuple[str, ...]) -> Any:
    """Return the value addressed by ``tokens``."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplyError(f"path member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_index(token, len(current), allow_end=False)]
        else:
            raise PatchApplyError(f"cannot descend into a scalar at {token!r}")
    return current


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)

    if operation.op == "test":
        if not _json_equal(_get(document, tokens), operation.value):
            raise PatchApplyError("value does not match")
        return document

    if not tokens:
        if operation.op == "remove":
            raise PatchApplyError("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _get(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = copy.deepcopy(operation.value)
        elif key not in parent:
            raise PatchApplyError(f"path member {key!r} does not exist")
        elif operation.op == "replace":
            parent[key] = copy.deepcopy(operation.value)
        else:
            del parent[key]
    elif isinstance(parent, list):
        if operation.op == "add":
            parent.insert(
                _index(key, len(parent), allow_end=True),
                copy.deepcopy(operation.value),
            )
        else:
            position = _index(key, len(parent), allow_end=False)
            if operation.op == "replace":
                parent[position] = copy.deepcopy(operation.value)
            else:
                del parent[position]
    else:
        raise PatchApplyError("parent location is not an object or array")
    return document
