"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  The public API is:

- :class:`PatchOperation`: a frozen, validated patch record;
- :func:`parse_patch`: turn a JSON patch document (a list of mappings) into a
  tuple of :class:`PatchOperation`;
- :func:`apply_patch`: apply operations to a JSON document and return the new
  document.

Atomicity: :func:`apply_patch` never mutates its input.  It works on a deep
copy and only returns that copy when every operation succeeded, so a failure
at any step leaves the caller's document untouched (rollback by discarding).

Validation: patch records, JSON Pointers (RFC 6901) and documents are checked
before use.  Accepted JSON values are ``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` and ``dict`` with ``str`` keys; anything else
(including tuples, sets, NaN and infinities, cyclic or over-deep containers)
raises :class:`InvalidDocumentError` or :class:`InvalidPatchError`.

Errors:

- :class:`InvalidPatchError`: a malformed patch record or JSON Pointer;
- :class:`InvalidDocumentError`: a document or value that is not JSON-like;
- :class:`PatchApplicationError`: an operation that cannot be applied to the
  current document (missing target, out-of-range index, failed ``test``).

All of them derive from :class:`JsonPatchError`, which derives from
:class:`ValueError`.

Ordering: operations are applied strictly in the order given, and object
members keep their insertion order, so results and error reports are
deterministic.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JsonPatchError",
    "InvalidPatchError",
    "InvalidDocumentError",
    "PatchApplicationError",
    "PatchOperation",
    "SUPPORTED_OPS",
    "parse_patch",
    "apply_patch",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

# Guard against pathological nesting, well below the interpreter recursion limit.
MAX_DEPTH = 256

_ALLOWED_RECORD_KEYS = frozenset({"op", "path", "value"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch record, operation list or JSON Pointer is malformed."""


class InvalidDocumentError(JsonPatchError):
    """A document or operation value is not a JSON-like value."""


class PatchApplicationError(JsonPatchError):
    """An operation cannot be applied to the current document.

    Attributes:
        index: zero-based position of the failing operation.
        op: the operation name.
        path: the JSON Pointer the operation targets.
    """

    def __init__(self, message: str, *, index: int, op: str, path: str) -> None:
        super().__init__(f"operation {index} ({op} {path!r}): {message}")
        self.index = index
        self.op = op
        self.path = path


class _Unset:
    """Sentinel meaning "no value member was given"."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


@dataclass(frozen=True, eq=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is :data:`UNSET` for ``remove`` and must be given for ``add``,
    ``replace`` and ``test`` (``None`` is a valid JSON value).
    """

    op: str
    path: str
    value: Any = UNSET

    def __post_init__(self) -> None:
        if type(self.op) is not str:
            raise InvalidPatchError(f"op must be a str, got {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPS:
            raise InvalidPatchError(
                f"unsupported op {self.op!r}; supported: {', '.join(SUPPORTED_OPS)}"
            )
        _parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not UNSET:
                raise InvalidPatchError("remove must not carry a value")
        else:
            if self.value is UNSET:
                raise InvalidPatchError(f"{self.op} requires a value")
            _check_json(self.value, "value", InvalidPatchError)

    @property
    def has_value(self) -> bool:
        """Whether this operation carries a value member."""
        return self.value is not UNSET


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a JSON patch document and return its operations in order.

    ``patch`` must be a list whose items are mappings with a ``str`` key
    ``op``, a ``str`` key ``path`` and, except for ``remove``, a ``value``.
    Unknown members, ``move``/``copy`` and malformed values are rejected.

    Raises:
        InvalidPatchError: if the patch is not a list of valid records.
    """
    if not isinstance(patch, list):
        raise InvalidPatchError(
            f"patch must be a list of operations, got {type(patch).__name__}"
        )
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        if not isinstance(record, Mapping):
            raise InvalidPatchError(
                f"operation {index} must be a mapping, got {type(record).__name__}"
            )
        unknown = [key for key in record if key not in _ALLOWED_RECORD_KEYS]
        if unknown:
            raise InvalidPatchError(
                f"operation {index} has unsupported members: "
                + ", ".join(repr(key) for key in unknown)
            )
        if "op" not in record:
            raise InvalidPatchError(f"operation {index} is missing 'op'")
        if "path" not in record:
            raise InvalidPatchError(f"operation {index} is missing 'path'")
        try:
            operations.append(
                PatchOperation(
                    op=record["op"],
                    path=record["path"],
                    value=record["value"] if "value" in record else UNSET,
                )
            )
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, operations: Any) -> Any:
    """Apply a sequence of operations to ``document`` and return the result.

    ``operations`` may be a list of :class:`PatchOperation` or of raw patch
    records (mappings), which are validated with :func:`parse_patch`.
    ``document`` may be any JSON value, including ``None``.

    The input document and the operation values are never mutated or aliased
    by the result.  If any operation fails, the error is raised and nothing is
    returned, so the caller's document is unchanged.

    Raises:
        InvalidDocumentError: if ``document`` is not a JSON-like value.
        InvalidPatchError: if ``operations`` is malformed.
        PatchApplicationError: if an operation cannot be applied.
    """
    _check_json(document, "document", InvalidDocumentError)
    ops = _coerce_operations(operations)
    result = copy.deepcopy(document)
    for index, operation in enumerate(ops):
        result = _apply_one(result, operation, index)
    return result


def _coerce_operations(operations: Any) -> tuple[PatchOperation, ...]:
    if isinstance(operations, (str, bytes, Mapping)) or not isinstance(
        operations, Iterable
    ):
        raise InvalidPatchError(
            f"operations must be a sequence, got {type(operations).__name__}"
        )
    items = list(operations)
    if all(isinstance(item, PatchOperation) for item in items):
        return tuple(items)
    if any(isinstance(item, PatchOperation) for item in items):
        raise InvalidPatchError("operations must be all PatchOperation or all records")
    return parse_patch(items)


def _apply_one(doc: Any, operation: PatchOperation, index: int) -> Any:
    tokens = _parse_pointer(operation.path)
    op = operation.op
    try:
        if op == "add":
            return _add(doc, tokens, copy.deepcopy(operation.value))
        if op == "replace":
            return _replace(doc, tokens, copy.deepcopy(operation.value))
        if op == "remove":
            return _remove(doc, tokens)
        _test(doc, tokens, operation.value)
        return doc
    except PatchApplicationError:
        raise
    except _Failure as exc:
        raise PatchApplicationError(
            str(exc), index=index, op=op, path=operation.path
        ) from None


class _Failure(Exception):
    """Internal: a single operation cannot be applied."""


def _parse_pointer(pointer: Any) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if type(pointer) is not str:
        raise InvalidPatchError(f"path must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"path {pointer!r} must be empty or start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _BAD_TILDE.search(token):
            raise InvalidPatchError(f"path {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Resolve a reference token used as an array index."""
    if allow_end and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise _Failure(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise _Failure(f"array index {index} out of range")
    return index


def _step(container: Any, token: str) -> Any:
    """Return the child of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise _Failure(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise _Failure(f"cannot descend into a {_kind(container)} with {token!r}")


def _locate_parent(doc: Any, tokens: list[str]) -> Any:
    parent = doc
    for token in tokens[:-1]:
        parent = _step(parent, token)
    if not isinstance(parent, (dict, list)):
        raise _Failure(f"parent of target is a {_kind(parent)}, not a container")
    return parent


def _add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _locate_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_array_index(last, len(parent), allow_end=True), value)
    return doc


def _replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _locate_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise _Failure(f"member {last!r} does not exist")
        parent[last] = value
    else:
        parent[_array_index(last, len(parent), allow_end=False)] = value
    return doc


def _remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise _Failure("cannot remove the document root")
    parent = _locate_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise _Failure(f"member {last!r} does not exist")
        del parent[last]
    else:
        del parent[_array_index(last, len(parent), allow_end=False)]
    return doc


def _test(doc: Any, tokens: list[str], value: Any) -> None:
    target = doc
    for token in tokens:
        target = _step(target, token)
    if not json_equal(target, value):
        raise _Failure("test failed: value differs from expected")


def _kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values by RFC 6902 semantics.

    Numbers compare by value (``1`` equals ``1.0``); booleans never equal
    numbers; object comparison ignores member order.
    """
    kind_left, kind_right = _kind(left), _kind(right)
    if kind_left != kind_right:
        return False
    if kind_left == "array":
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if kind_left == "object":
        return left.keys() == right.keys() and all(
            json_equal(left[key], right[key]) for key in left
        )
    return left == right


def _check_json(value: Any, where: str, error: type[JsonPatchError]) -> None:
    """Raise ``error`` unless ``value`` is a finite, acyclic JSON value."""
    active: set[int] = set()

    def visit(node: Any, depth: int, path: str) -> None:
        if depth > MAX_DEPTH:
            raise error(f"{where}{path} is nested deeper than {MAX_DEPTH}")
        if node is None or isinstance(node, (bool, int, str)):
            return
        if isinstance(node, float):
            if not math.isfinite(node):
                raise error(f"{where}{path} is not a finite number")
            return
        if isinstance(node, (list, dict)):
            if id(node) in active:
                raise error(f"{where}{path} contains a reference cycle")
            active.add(id(node))
            try:
                if isinstance(node, list):
                    for position, item in enumerate(node):
                        visit(item, depth + 1, f"{path}/{position}")
                else:
                    for key, item in node.items():
                        if type(key) is not str:
                            raise error(
                                f"{where}{path} has a non-str key {key!r}"
                            )
                        visit(item, depth + 1, f"{path}/{key}")
            finally:
                active.discard(id(node))
            return
        raise error(f"{where}{path} has unsupported type {type(node).__name__}")

    visit(value, 0, "")
