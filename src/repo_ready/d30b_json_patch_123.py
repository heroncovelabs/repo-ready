"""Apply a subset of RFC 6902 JSON Patch (variant d30b-123).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers: ``""`` addresses the whole document,
every other pointer starts with ``/`` and escapes ``~`` as ``~0`` and ``/``
as ``~1``.  Array indices must be ``0`` or a decimal number without a
leading zero; ``-`` (one past the end) is only accepted by ``add``.

Validation is strict:

* a patch is a list of objects, each holding exactly the members its
  operation needs (``op``, ``path`` and, except for ``remove``, ``value``);
  unknown members are rejected rather than ignored;
* documents and values must be JSON data: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys;
* removing the whole document is refused.

Patches are atomic: the operations run against a deep copy of the
document, and the input is never mutated.  If any operation fails, a
:class:`JsonPatchError` is raised and no partial result is exposed.

The ``test`` operation compares with JSON semantics: numbers are equal by
value (``1 == 1.0``), but booleans never equal numbers, and objects compare
by member set regardless of order.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS = ("add", "remove", "replace", "test")

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class _Missing:
    """Sentinel type marking an operation without a ``value`` member."""

    def __repr__(self) -> str:
        return "MISSING"


_MISSING: Any = _Missing()


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _ESCAPE_RE.search(token):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
    return tuple(token.replace("~1", "/").replace("~0", "~") for token in tokens)


def _check_json(value: object, where: str) -> None:
    """Raise unless ``value`` is plain JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite number {value!r}")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where}: object key {key!r} is not a string")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    omitted for ``remove``.
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if self.op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {self.op!r}; expected one of {OPERATIONS}")
        tokens = parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not _MISSING:
                raise JsonPatchError("'remove' does not take a value")
            if not tokens:
                raise JsonPatchError("'remove' cannot target the whole document")
        else:
            if self.value is _MISSING:
                raise JsonPatchError(f"{self.op!r} requires a value")
            _check_json(self.value, f"{self.op!r} value")

    @property
    def tokens(self) -> tuple[str, ...]:
        """The unescaped reference tokens of :attr:`path`."""
        return parse_pointer(self.path)


def _parse_operation(raw: object) -> PatchOperation:
    if isinstance(raw, PatchOperation):
        return raw
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"operation must be an object, got {type(raw).__name__}")
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError("operation is missing 'op'")
    if not isinstance(op, str):
        raise JsonPatchError(f"'op' must be a string, got {type(op).__name__}")
    if "path" not in raw:
        raise JsonPatchError("operation is missing 'path'")
    allowed = {"op", "path"} if op == "remove" else {"op", "path", "value"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s) for {op!r}: {', '.join(unknown)}")
    return PatchOperation(op=op, path=raw["path"], value=raw.get("value", _MISSING))


def parse_patch(patch: object) -> list[PatchOperation]:
    """Validate a raw patch (a list of operation objects) and return it typed.

    Elements may already be :class:`PatchOperation` instances.  Errors name
    the zero-based index of the offending operation.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    operations = []
    for index, raw in enumerate(patch):
        try:
            operations.append(_parse_operation(raw))
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from None
    return operations


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    return type(left) is type(right) and left == right


def _array_index(array: list, token: str, *, allow_end: bool) -> int:
    """Resolve ``token`` to an index into ``array``.

    With ``allow_end`` (used by ``add``) the index may equal ``len(array)``
    and ``-`` means "append"; otherwise it must address an existing item.
    """
    if token == "-" and allow_end:
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {len(array)})")
    return index


def _resolve(document: object, tokens: Sequence[str]) -> object:
    """Return the value at ``tokens`` inside ``document``."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"member {token!r} not found")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token, allow_end=False)]
        else:
            raise JsonPatchError(f"cannot descend into {type(current).__name__} with {token!r}")
    return current


def _container(document: object, tokens: tuple[str, ...]) -> object:
    parent = _resolve(document, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of {tokens[-1]!r} is not an object or array")
    return parent


def _apply_one(document: object, operation: PatchOperation) -> object:
    """Apply one operation in place where possible; return the new root."""
    tokens = operation.tokens
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    value = None if operation.op == "remove" else copy.deepcopy(operation.value)
    if not tokens:
        # add/replace on the root replaces the whole document.
        return value
    parent = _container(document, tokens)
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"member {key!r} not found")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    else:
        index = _array_index(parent, key, allow_end=operation.op == "add")
        if operation.op == "add":
            parent.insert(index, value)
        elif operation.op == "remove":
            del parent[index]
        else:
            parent[index] = value
    return document


def apply_patch(document: object, patch: object) -> object:
    """Apply ``patch`` to ``document`` atomically and return the result.

    The input document is never modified.  If validation or any operation
    fails, :class:`JsonPatchError` is raised naming the operation index and
    nothing is returned, so a failed patch leaves no partial state behind.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(
                f"operation {index} ({operation.op} {operation.path!r}): {exc}"
            ) from None
    return result
