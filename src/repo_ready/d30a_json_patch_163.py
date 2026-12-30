"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

A patch is a list of operation objects such as
``{"op": "add", "path": "/a/0", "value": 1}``.  Paths are RFC 6901 JSON
Pointers.  :func:`parse_patch` validates a raw patch into immutable
:class:`PatchOperation` records and :func:`apply_patch` applies them.

Application is atomic: the input document is never mutated.  Operations run
against a private deep copy that is only returned once every operation has
succeeded, so a failing operation rolls back all earlier ones.

Validation is deliberately stricter than the RFC:

* only the four operations above are supported;
* operation objects may contain only ``op``, ``path`` and ``value``, and
  ``remove`` must not carry a ``value``;
* documents and values must be plain JSON data (``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys) without
  reference cycles;
* removing the document root is rejected.

Array indices must be canonical decimal integers (``0`` or no leading
zeros); ``-`` addresses the end of an array and is accepted only by ``add``.
Equality for ``test`` follows JSON semantics: ``1 == 1.0`` but ``true != 1``.
Error messages name the operation index and path but never echo values.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

OPERATIONS: Final = ("add", "remove", "replace", "test")

_VALUE_OPERATIONS: Final = frozenset({"add", "replace", "test"})
_MEMBERS: Final = frozenset({"op", "path", "value"})
_ARRAY_INDEX_RE: Final = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final = re.compile(r"~(?![01])")


class _Missing:
    """Sentinel type marking an absent ``value`` (``None`` is JSON null)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final = _Missing()


class JsonPatchError(ValueError):
    """Base class for all JSON Patch errors."""


class InvalidPatchError(JsonPatchError):
    """The patch, an operation or a JSON Pointer is malformed."""


class InvalidDocumentError(JsonPatchError):
    """The target document is not plain JSON data."""


class PatchConflictError(JsonPatchError):
    """An operation cannot be applied to the document."""

    def __init__(self, index: int, message: str) -> None:
        super().__init__(f"operation {index}: {message}")
        self.index = index


class PatchTestFailedError(PatchConflictError):
    """A ``test`` operation found a different value."""


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` is the whole document and ``"/"`` is the key ``""``.  Raises
    :class:`InvalidPatchError` for non-strings, pointers not starting with
    ``/`` and ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise InvalidPatchError("JSON pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError("JSON pointer must be empty or start with '/'")
    if _BAD_ESCAPE_RE.search(pointer):
        raise InvalidPatchError("JSON pointer contains an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~")
        for token in pointer[1:].split("/")
    )


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    :data:`MISSING` for ``remove``.  The value is copied on construction, so
    later changes to the caller's object do not affect the operation.
    """

    op: Literal["add", "remove", "replace", "test"]
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise InvalidPatchError(
                f"unsupported op; expected one of {', '.join(OPERATIONS)}"
            )
        tokens = parse_pointer(self.path)
        if self.op in _VALUE_OPERATIONS:
            if self.value is MISSING:
                raise InvalidPatchError(f"{self.op!r} operation requires a value")
            object.__setattr__(self, "value", _clone(self.value, InvalidPatchError))
        else:
            if self.value is not MISSING:
                raise InvalidPatchError("'remove' operation must not have a value")
            if not tokens:
                raise InvalidPatchError("cannot remove the document root")

    @property
    def tokens(self) -> tuple[str, ...]:
        """Return the unescaped reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def parse_patch(patch: Sequence[object]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return its operations in order.

    ``patch`` must be a list or tuple whose items are operation dicts or
    :class:`PatchOperation` instances.  An empty patch is valid.  Raises
    :class:`InvalidPatchError` naming the index of the first bad operation.
    """
    if not isinstance(patch, (list, tuple)):
        raise InvalidPatchError("patch must be a list of operation objects")
    operations: list[PatchOperation] = []
    for index, raw in enumerate(patch):
        try:
            operations.append(_parse_operation(raw))
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"operation {index}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Sequence[object]) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    The patch is fully validated before any operation runs and ``document``
    is never modified.  If any operation fails, no partial result escapes.
    Raises :class:`InvalidPatchError`, :class:`InvalidDocumentError`,
    :class:`PatchConflictError` or :class:`PatchTestFailedError`.
    """
    operations = parse_patch(patch)
    result = _clone(document, InvalidDocumentError)
    for index, operation in enumerate(operations):
        result = _apply_operation(result, operation, index)
    return result


def _parse_operation(raw: object) -> PatchOperation:
    if isinstance(raw, PatchOperation):
        return raw
    if not isinstance(raw, dict):
        raise InvalidPatchError("operation must be an object")
    unexpected = sorted(str(key) for key in raw if key not in _MEMBERS)
    if unexpected:
        raise InvalidPatchError(f"unexpected member(s): {', '.join(unexpected)}")
    for member in ("op", "path"):
        if member not in raw:
            raise InvalidPatchError(f"missing {member!r} member")
    return PatchOperation(raw["op"], raw["path"], raw.get("value", MISSING))


def _apply_operation(document: Any, operation: PatchOperation, index: int) -> Any:
    tokens = operation.tokens
    path = operation.path
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens, index, path), operation.value):
            raise PatchTestFailedError(index, f"value at {path!r} does not match")
        return document
    if not tokens:
        return _clone(operation.value, InvalidPatchError)

    parent = _resolve(document, tokens[:-1], index, path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise PatchConflictError(index, f"path {path!r} does not exist")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = _clone(operation.value, InvalidPatchError)
    elif isinstance(parent, list):
        position = _array_index(parent, key, operation.op == "add", index, path)
        if operation.op == "remove":
            del parent[position]
        elif operation.op == "add":
            parent.insert(position, _clone(operation.value, InvalidPatchError))
        else:
            parent[position] = _clone(operation.value, InvalidPatchError)
    else:
        raise PatchConflictError(index, f"parent of {path!r} is not a container")
    return document


def _resolve(document: Any, tokens: tuple[str, ...], index: int, path: str) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchConflictError(index, f"path {path!r} does not exist")
            node = node[token]
        elif isinstance(node, list):
            node = node[_array_index(node, token, False, index, path)]
        else:
            raise PatchConflictError(index, f"path {path!r} does not exist")
    return node


def _array_index(
    array: list[Any], token: str, allow_end: bool, index: int, path: str
) -> int:
    if allow_end and token == "-":
        return len(array)
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise PatchConflictError(index, f"invalid array index in {path!r}")
    position = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if position > limit:
        raise PatchConflictError(index, f"array index out of range in {path!r}")
    return position


def _clone(
    value: Any, error: type[JsonPatchError], active: set[int] | None = None
) -> Any:
    """Return a deep copy of ``value``, raising ``error`` if it is not JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise error("JSON numbers must be finite")
        return value
    if not isinstance(value, (dict, list)):
        raise error(f"unsupported JSON value type {type(value).__name__}")
    active = set() if active is None else active
    if id(value) in active:
        raise error("JSON value must not contain cycles")
    active.add(id(value))
    try:
        if isinstance(value, list):
            return [_clone(item, error, active) for item in value]
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise error("JSON object keys must be strings")
            result[key] = _clone(item, error, active)
        return result
    finally:
        active.discard(id(value))


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    return left is None and right is None
