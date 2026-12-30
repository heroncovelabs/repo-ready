"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Public API:

* :class:`Operation` - frozen dataclass describing one validated patch record.
* :func:`parse_patch` - validate a raw patch (a list of dict records) and
  return a tuple of :class:`Operation` objects.
* :func:`apply_patch` - apply a patch to a JSON document and return the
  resulting document.  The input document is never mutated.  The patch is
  applied to a private copy, so when any operation fails nothing is changed
  and :class:`PatchApplyError` is raised (atomic rollback).

Paths are JSON Pointers (RFC 6901).  Documents and values must be plain JSON
data: ``dict`` with ``str`` keys, ``list``, ``str``, ``int``, ``float`` (finite
only), ``bool`` and ``None``.  Nesting deeper than :data:`MAX_DEPTH` and
cyclic containers are rejected.

Errors:

* :class:`PatchValidationError` (a :class:`PatchError` and :class:`ValueError`)
  for malformed patches, paths and JSON data.
* :class:`PatchApplyError` (a :class:`PatchError`) when a well-formed operation
  cannot be applied, e.g. a missing path or a failed ``test``.

Only the standard library is used.  Behaviour is fully deterministic: the
operations run strictly in order and dictionary key order is preserved.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "Operation",
    "PatchApplyError",
    "PatchError",
    "PatchValidationError",
    "apply_patch",
    "parse_patch",
]

#: Maximum nesting depth of containers accepted in documents and values.
MAX_DEPTH: Final[int] = 200

#: Supported operation names.
OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})

_OPS_WITH_VALUE: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_MISSING: Final[object] = object()


class PatchError(Exception):
    """Base class for every error raised by this module."""


class PatchValidationError(PatchError, ValueError):
    """A patch record, JSON pointer or JSON value is malformed."""


class PatchApplyError(PatchError):
    """A well-formed operation could not be applied to the document.

    Attributes:
        index: zero-based position of the failing operation in the patch.
        op: operation name of the failing operation.
        path: JSON pointer of the failing operation.
    """

    def __init__(self, index: int, op: str, path: str, reason: str) -> None:
        self.index = index
        self.op = op
        self.path = path
        super().__init__(f"operation {index} ({op} {path!r}) failed: {reason}")


@dataclass(frozen=True)
class Operation:
    """One validated JSON Patch record.

    ``value`` is ``_MISSING`` for ``remove`` (which takes no value) and holds
    the JSON value for ``add``, ``replace`` and ``test``.
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in OPERATIONS:
            raise PatchValidationError(f"unsupported operation: {self.op!r}")
        if type(self.path) is not str:
            raise PatchValidationError(f"path must be a str, not {type(self.path).__name__}")
        _validate_pointer(self.path)
        if self.op in _OPS_WITH_VALUE:
            if self.value is _MISSING:
                raise PatchValidationError(f"{self.op!r} requires a value")
            _validate_json(self.value, depth=0, stack=set())
        elif self.value is not _MISSING:
            raise PatchValidationError("'remove' must not carry a value")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_json(value: Any, depth: int, stack: set[int]) -> None:
    """Raise :class:`PatchValidationError` unless ``value`` is plain JSON data."""
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError("non-finite float is not valid JSON")
        return
    if isinstance(value, (dict, list)):
        if depth >= MAX_DEPTH:
            raise PatchValidationError(f"nesting deeper than {MAX_DEPTH} levels")
        ident = id(value)
        if ident in stack:
            raise PatchValidationError("cyclic container is not valid JSON")
        stack.add(ident)
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise PatchValidationError(
                            f"object keys must be str, not {type(key).__name__}"
                        )
                    _validate_json(item, depth + 1, stack)
            else:
                for item in value:
                    _validate_json(item, depth + 1, stack)
        finally:
            stack.discard(ident)
        return
    raise PatchValidationError(f"unsupported JSON value type: {type(value).__name__}")


def _validate_pointer(path: str) -> None:
    """Raise unless ``path`` is a syntactically valid RFC 6901 pointer."""
    if path == "":
        return
    if not path.startswith("/"):
        raise PatchValidationError(f"JSON pointer must be empty or start with '/': {path!r}")
    for token in path[1:].split("/"):
        _unescape_token(token, path)


def _unescape_token(token: str, path: str) -> str:
    """Unescape one reference token, rejecting invalid ``~`` sequences."""
    out: list[str] = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise PatchValidationError(f"invalid '~' escape in JSON pointer {path!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_path(path: str) -> list[str]:
    """Return the unescaped reference tokens of a validated, non-empty pointer."""
    return [_unescape_token(tok, path) for tok in path[1:].split("/")]


def parse_patch(patch: Any) -> tuple[Operation, ...]:
    """Validate a raw patch and return its operations in order.

    ``patch`` must be a ``list`` or ``tuple`` of ``dict`` records.  Each record
    needs ``"op"`` and ``"path"``; ``"value"`` is required for ``add``,
    ``replace`` and ``test`` and forbidden for ``remove``.  Unknown members are
    rejected.
    """
    if not isinstance(patch, (list, tuple)):
        raise PatchValidationError(f"patch must be a list, not {type(patch).__name__}")
    operations: list[Operation] = []
    for position, record in enumerate(patch):
        if not isinstance(record, dict):
            raise PatchValidationError(
                f"patch record {position} must be a dict, not {type(record).__name__}"
            )
        for key in record:
            if not isinstance(key, str):
                raise PatchValidationError(f"patch record {position} has a non-str key")
        unknown = set(record) - _RECORD_KEYS
        if unknown:
            raise PatchValidationError(
                f"patch record {position} has unknown members: {sorted(unknown)!r}"
            )
        for required in ("op", "path"):
            if required not in record:
                raise PatchValidationError(f"patch record {position} lacks {required!r}")
        op = record["op"]
        if type(op) is not str or op not in OPERATIONS:
            raise PatchValidationError(f"patch record {position} has unsupported op: {op!r}")
        path = record["path"]
        if type(path) is not str:
            raise PatchValidationError(f"patch record {position} path must be a str")
        value = record.get("value", _MISSING)
        try:
            operations.append(Operation(op=op, path=path, value=value))
        except PatchValidationError as exc:
            raise PatchValidationError(f"patch record {position}: {exc}") from None
    return tuple(operations)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def _copy_json(value: Any) -> Any:
    """Deep-copy already validated JSON data."""
    if isinstance(value, dict):
        return {key: _copy_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def _json_equal(left: Any, right: Any) -> bool:
    """RFC 6902 equality: numbers compare by value, booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    return False


def _index(token: str, length: int, allow_end: bool, path: str) -> int:
    """Convert an array reference token to a position within ``length`` elements."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise ValueError(f"invalid array index {token!r} in {path!r}")
    position = int(token)
    limit = length if allow_end else length - 1
    if position > limit:
        raise ValueError(f"array index {position} out of range in {path!r}")
    return position


def _descend(container: Any, token: str, path: str) -> Any:
    """Return the child of ``container`` named by ``token`` (must exist)."""
    if isinstance(container, dict):
        if token not in container:
            raise ValueError(f"member {token!r} not found in {path!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), allow_end=False, path=path)]
    raise ValueError(f"cannot descend into a scalar at {token!r} in {path!r}")


def _resolve_parent(doc: Any, tokens: list[str], path: str) -> Any:
    """Walk every token except the last and return the parent container."""
    node = doc
    for token in tokens[:-1]:
        node = _descend(node, token, path)
    return node


def _apply_one(doc: Any, operation: Operation) -> Any:
    """Apply one operation to the working copy and return the new root."""
    op, path, value = operation.op, operation.path, operation.value
    if path == "":
        if op == "remove":
            raise ValueError("cannot remove the document root")
        if op == "test":
            if not _json_equal(doc, value):
                raise ValueError("test value does not match")
            return doc
        return _copy_json(value)  # add / replace of the whole document

    tokens = _split_path(path)
    last = tokens[-1]
    parent = _resolve_parent(doc, tokens, path)

    if op == "test":
        if not _json_equal(_descend(parent, last, path), value):
            raise ValueError("test value does not match")
        return doc

    if isinstance(parent, dict):
        if op == "add":
            parent[last] = _copy_json(value)
        elif op == "replace":
            if last not in parent:
                raise ValueError(f"member {last!r} not found in {path!r}")
            parent[last] = _copy_json(value)
        else:  # remove
            if last not in parent:
                raise ValueError(f"member {last!r} not found in {path!r}")
            del parent[last]
        return doc

    if isinstance(parent, list):
        if op == "add":
            if last == "-":
                parent.append(_copy_json(value))
            else:
                parent.insert(
                    _index(last, len(parent), allow_end=True, path=path), _copy_json(value)
                )
        elif op == "replace":
            if last == "-":
                raise ValueError("'-' is not an existing array element")
            parent[_index(last, len(parent), allow_end=False, path=path)] = _copy_json(value)
        else:  # remove
            if last == "-":
                raise ValueError("'-' is not an existing array element")
            del parent[_index(last, len(parent), allow_end=False, path=path)]
        return doc

    raise ValueError(f"cannot modify a scalar at {path!r}")


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the resulting document.

    The arguments are validated first (:class:`PatchValidationError`).  The
    operations then run in order on a private copy of ``document``.  If any
    operation fails, :class:`PatchApplyError` is raised and the original
    document is left untouched; otherwise the new document is returned.  The
    returned value never shares containers with ``document`` or ``patch``.
    """
    _validate_json(document, depth=0, stack=set())
    operations = parse_patch(patch)
    work = _copy_json(document)
    for index, operation in enumerate(operations):
        try:
            work = _apply_one(work, operation)
        except ValueError as exc:
            raise PatchApplyError(index, operation.op, operation.path, str(exc)) from None
    return work
