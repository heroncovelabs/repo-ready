"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers.  ``apply_patch`` never mutates its input:
the document is validated, copied, and the operations run in order against
the copy.  If any operation fails, the copy is discarded and the caller's
document is untouched (all-or-nothing).  The result is the patched copy.

Operations are :class:`PatchOperation` records; plain mappings with the keys
``op``, ``path`` and (for ``add``/``replace``/``test``) ``value`` are accepted
too and validated by :func:`parse_patch`.  The ``move`` and ``copy`` operations
are not part of this subset and are rejected.

Only JSON values are accepted: ``dict`` with ``str`` keys, ``list``, ``str``,
``int`` and ``bool`` (``bool`` is never treated as an integer), ``float``
(finite only) and ``None``.  Nesting deeper than :data:`MAX_DEPTH` and cyclic
containers are rejected.  Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "UNSET",
    "JsonPatchError",
    "PatchOperation",
    "PatchOperationError",
    "PatchValidationError",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

MAX_DEPTH: Final[int] = 256
OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_OPS_WITH_VALUE: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})

_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"(?:[^~]|~[01])*")
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_MAX_INDEX_DIGITS: Final[int] = 18


class _Unset:
    """Sentinel type for an omitted ``value``; distinct from JSON ``null``."""

    def __repr__(self) -> str:
        return "UNSET"

    def __copy__(self) -> _Unset:
        return self

    def __deepcopy__(self, memo: object) -> _Unset:
        return self


UNSET: Final[Any] = _Unset()


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class PatchValidationError(JsonPatchError):
    """Malformed document, operation record, path or value."""


class PatchOperationError(JsonPatchError):
    """A well-formed operation could not be applied to the document.

    ``index`` is the position of the failing operation in the patch.
    """

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is :data:`UNSET` when omitted.  It is required for ``add``,
    ``replace`` and ``test`` and must be omitted for ``remove``.
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise PatchValidationError(f"unsupported op: {self.op!r}")
        parse_pointer(self.path)
        if self.op in _OPS_WITH_VALUE:
            if self.value is UNSET:
                raise PatchValidationError(f"{self.op!r} requires a value")
            validate_json_value(self.value)
        elif self.value is not UNSET:
            raise PatchValidationError("'remove' must not carry a value")


def validate_json_value(value: object) -> None:
    """Raise :class:`PatchValidationError` unless ``value`` is plain JSON data."""
    _validate(value, depth=0, active=set())


def _validate(value: object, depth: int, active: set[int]) -> None:
    if depth > MAX_DEPTH:
        raise PatchValidationError(f"nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError("non-finite float is not JSON")
        return
    if isinstance(value, (dict, list)):
        if id(value) in active:
            raise PatchValidationError("cyclic container")
        active.add(id(value))
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise PatchValidationError(
                            f"object key must be str, got {type(key).__name__}"
                        )
                    _validate(item, depth + 1, active)
            else:
                for item in value:
                    _validate(item, depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise PatchValidationError(f"not a JSON value: {type(value).__name__}")


def parse_pointer(path: object) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise PatchValidationError(f"path must be str, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchValidationError(f"path must be empty or start with '/': {path!r}")
    tokens: list[str] = []
    for raw in path[1:].split("/"):
        if not _ESCAPE_RE.fullmatch(raw):
            raise PatchValidationError(f"invalid escape in path token: {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a list/tuple of operations (records or :class:`PatchOperation`)."""
    if not isinstance(patch, (list, tuple)):
        raise PatchValidationError(f"patch must be a list, got {type(patch).__name__}")
    return tuple(_parse_record(item, i) for i, item in enumerate(patch))


def _parse_record(record: object, index: int) -> PatchOperation:
    if isinstance(record, PatchOperation):
        return record
    if not isinstance(record, dict):
        raise PatchValidationError(
            f"operation {index} must be a PatchOperation or object, "
            f"got {type(record).__name__}"
        )
    unknown = sorted(
        (k for k in record if not isinstance(k, str) or k not in _RECORD_KEYS),
        key=repr,
    )
    if unknown:
        raise PatchValidationError(f"operation {index} has unknown keys: {unknown!r}")
    for required in ("op", "path"):
        if required not in record:
            raise PatchValidationError(f"operation {index} is missing {required!r}")
    value = record["value"] if "value" in record else UNSET
    return PatchOperation(op=record["op"], path=record["path"], value=value)


def apply_patch(document: object, patch: object) -> Any:
    """Return ``document`` with ``patch`` applied; the input is never modified.

    Raises :class:`PatchValidationError` for malformed input and
    :class:`PatchOperationError` when an operation cannot be applied (for
    example a missing path, an out-of-range index, or a failed ``test``).
    """
    validate_json_value(document)
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except _Failure as exc:
            raise PatchOperationError(index, str(exc)) from None
    return result


class _Failure(Exception):
    """Internal: an operation cannot be applied."""


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        target = _resolve(document, tokens)
        if not json_equal(target, operation.value):
            raise _Failure(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise _Failure("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add" or operation.op == "replace":
            if operation.op == "replace" and key not in parent:
                raise _Failure(f"no member {key!r} to replace")
            parent[key] = copy.deepcopy(operation.value)
        else:  # remove
            if key not in parent:
                raise _Failure(f"no member {key!r} to remove")
            del parent[key]
        return document

    if not isinstance(parent, list):
        raise _Failure(f"cannot modify inside {type(parent).__name__} at {key!r}")
    if operation.op == "add":
        position = len(parent) if key == "-" else _index(key, len(parent), inclusive=True)
        parent.insert(position, copy.deepcopy(operation.value))
    elif operation.op == "replace":
        position = _index(key, len(parent), inclusive=False)
        parent[position] = copy.deepcopy(operation.value)
    else:  # remove
        position = _index(key, len(parent), inclusive=False)
        del parent[position]
    return document


def _index(token: str, length: int, *, inclusive: bool) -> int:
    """Parse an array index token; ``inclusive`` allows ``length`` itself."""
    if token == "-" or not _INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise _Failure(f"invalid array index {token!r}")
    position = int(token)
    limit = length if inclusive else length - 1
    if position > limit:
        raise _Failure(f"array index {position} out of range")
    return position


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise _Failure(f"no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node), inclusive=False)]
        else:
            raise _Failure(f"cannot descend into {type(node).__name__} at {token!r}")
    return node


def json_equal(left: object, right: object) -> bool:
    """Structural JSON equality: ``bool`` never equals a number; ``1 == 1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_equal(left[k], right[k]) for k in left
        )
    return False
