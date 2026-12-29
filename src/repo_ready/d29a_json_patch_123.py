"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library.  :func:`apply_patch` applies a list of operations to a
JSON-like document and returns a new document; the input is never modified.
Operations run in list order against a private copy, so when any operation
fails the whole patch is rolled back and the caller sees only the exception.

Public API:

- :class:`PatchOperation`: one validated operation (frozen dataclass).
- :func:`parse_operations`: validate raw ``{"op", "path", "value"}`` records.
- :func:`parse_pointer`: split an RFC 6901 JSON Pointer into tokens.
- :func:`apply_patch`: apply operations atomically and return the result.
- :class:`JsonPatchError` (base), :class:`InvalidPatchError` (malformed input)
  and :class:`PatchApplyError` (operation could not be applied, including a
  failed ``test``).

JSON-like values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys.  Tuples, sets, NaN, infinities and
nesting deeper than :data:`MAX_DEPTH` are rejected.  ``test`` compares values
by JSON semantics: booleans never equal numbers, and ``1`` equals ``1.0``.

Array indices must be canonical (``0`` or no leading zeros).  ``add`` accepts
``-`` to append.  Removing the whole document (path ``""``) is rejected.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "InvalidPatchError",
    "JsonPatchError",
    "PatchApplyError",
    "PatchOperation",
    "apply_patch",
    "parse_operations",
    "parse_pointer",
]

#: Maximum nesting depth accepted for documents and operation values.
MAX_DEPTH = 128

#: Supported operation names.
OPERATIONS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_RECORD_KEYS = frozenset({"op", "path", "value"})


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation, pointer or JSON value is malformed."""


class PatchApplyError(JsonPatchError):
    """An operation cannot be applied to the document (including ``test``)."""


class _Missing:
    """Type of the :data:`_MISSING` sentinel: no ``value`` was given."""

    def __repr__(self) -> str:
        return "<no value>"


_MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` must be given (and is validated as JSON) for ``add``,
    ``replace`` and ``test``, and must be left unset for ``remove``.
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op: {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is _MISSING:
                raise InvalidPatchError(f"{self.op!r} requires a value")
            _check_json(self.value, "value", 1)
        elif self.value is not _MISSING:
            raise InvalidPatchError("'remove' must not carry a value")


def parse_pointer(path: Any) -> tuple[str, ...]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` refers to the whole document and yields ``()``.  Any other pointer
    must start with ``/``; ``~`` may only be written as ``~0`` or ``~1``.
    """
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be a str, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise InvalidPatchError(f"invalid escape in path token: {raw!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_operations(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch (a list of mappings) into :class:`PatchOperation`s.

    Each record must be a mapping whose keys are exactly ``op`` and ``path``,
    plus ``value`` for ``add``/``replace``/``test``.  Anything else is an
    :class:`InvalidPatchError`.
    """
    if not isinstance(patch, list):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(record, Mapping):
            raise InvalidPatchError(f"{where} must be a mapping")
        if not all(isinstance(key, str) for key in record):
            raise InvalidPatchError(f"{where} has non-str keys")
        keys = set(record)
        if "op" not in keys or "path" not in keys:
            raise InvalidPatchError(f"{where} requires 'op' and 'path'")
        op = record["op"]
        if not isinstance(op, str) or op not in OPERATIONS:
            raise InvalidPatchError(f"{where} has unsupported op: {op!r}")
        allowed = _RECORD_KEYS if op in _VALUE_OPS else {"op", "path"}
        extra = keys - allowed
        if extra:
            raise InvalidPatchError(f"{where} has unexpected keys: {sorted(extra)}")
        if op in _VALUE_OPS and "value" not in keys:
            raise InvalidPatchError(f"{where} ({op}) requires 'value'")
        try:
            operations.append(
                PatchOperation(
                    op=op,
                    path=record["path"],
                    value=record["value"] if op in _VALUE_OPS else _MISSING,
                )
            )
        except InvalidPatchError as exc:
            raise InvalidPatchError(f"{where}: {exc}") from None
    return tuple(operations)


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    ``patch`` is a list of records (see :func:`parse_operations`) or of
    :class:`PatchOperation` objects.  Operations run in order on a private
    copy; if any operation fails, :class:`PatchApplyError` is raised and the
    caller's ``document`` is left unchanged.  The result shares no mutable
    objects with the inputs.
    """
    _check_json(document, "document", 1)
    operations = _as_operations(patch)
    result = _clone(document)
    for position, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except PatchApplyError as exc:
            raise PatchApplyError(
                f"operation {position} ({operation.op} {operation.path!r}): {exc}"
            ) from None
    return result


def _as_operations(patch: Any) -> tuple[PatchOperation, ...]:
    if not isinstance(patch, list):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    if all(isinstance(item, PatchOperation) for item in patch):
        return tuple(patch)
    if any(isinstance(item, PatchOperation) for item in patch):
        raise InvalidPatchError("patch mixes PatchOperation and raw records")
    return parse_operations(patch)


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        found = _resolve(document, tokens)
        if not _json_equal(found, operation.value):
            raise PatchApplyError("test value does not match")
        return document
    if not tokens:
        if operation.op == "remove":
            raise PatchApplyError("cannot remove the whole document")
        # add and replace at the root both replace the document.
        return _clone(operation.value)
    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    if not isinstance(parent, (dict, list)):
        raise PatchApplyError("parent of target is a scalar")
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[last] = _clone(operation.value)
        elif operation.op == "replace":
            if last not in parent:
                raise PatchApplyError(f"no member {last!r}")
            parent[last] = _clone(operation.value)
        else:
            if last not in parent:
                raise PatchApplyError(f"no member {last!r}")
            del parent[last]
        return document
    # parent is a list
    if operation.op == "add" and last == "-":
        parent.append(_clone(operation.value))
        return document
    index = _list_index(parent, last, allow_end=operation.op == "add")
    if operation.op == "add":
        parent.insert(index, _clone(operation.value))
    elif operation.op == "replace":
        parent[index] = _clone(operation.value)
    else:
        del parent[index]
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchApplyError(f"no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_list_index(node, token, allow_end=False)]
        else:
            raise PatchApplyError(f"cannot step into scalar at {token!r}")
    return node


def _list_index(items: list[Any], token: str, *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplyError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(items) if allow_end else len(items) - 1
    if index > limit:
        raise PatchApplyError(f"array index {index} out of range")
    return index


def _check_json(value: Any, where: str, depth: int) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{where} nests deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidPatchError(f"{where} contains a non-finite number")
        return
    if isinstance(value, list):
        for position, item in enumerate(value):
            _check_json(item, f"{where}[{position}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidPatchError(f"{where} has a non-str key: {key!r}")
            _check_json(item, f"{where}.{key}", depth + 1)
        return
    raise InvalidPatchError(f"{where} is not JSON-like: {type(value).__name__}")


def _clone(value: Any) -> Any:
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    return value


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return False
