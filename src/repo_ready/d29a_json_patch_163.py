"""RFC 6902 JSON Patch subset (variant d29a-163): add, remove, replace, test.

Pure standard library.  Paths are RFC 6901 JSON Pointers.

- :func:`parse_pointer` splits a JSON Pointer into reference tokens.
- :func:`parse_patch` validates a patch document (a sequence of operation
  mappings or :class:`PatchOperation` objects) and returns a tuple of
  :class:`PatchOperation`.
- :func:`apply_patch` applies the operations in order to a deep copy of the
  document and returns the patched copy.  The input document is never
  modified, so a failing operation leaves the caller's data untouched
  (atomic rollback).

Errors:

- :class:`InvalidPatchError` (a ``ValueError``): a malformed patch, operation,
  path or value.
- :class:`PatchApplicationError` (a ``ValueError``): a well-formed operation
  that cannot be applied (missing target, bad index, failed ``test``).
- ``TypeError`` / ``ValueError`` from :func:`apply_patch` when the document
  itself is not JSON data (wrong type, non-finite float, non-str key).

JSON values are ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with ``str`` keys.  Equality for ``test`` is JSON
equality: ``true`` never equals ``1``, while ``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JsonPatchError",
    "InvalidPatchError",
    "PatchApplicationError",
    "PatchOperation",
    "SUPPORTED_OPS",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_OPERATION_KEYS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Base class for JSON Patch errors."""


class InvalidPatchError(JsonPatchError):
    """The patch, one of its operations, a path or a value is malformed."""


class PatchApplicationError(JsonPatchError):
    """A well-formed operation cannot be applied to the document."""


class _Missing:
    """Sentinel for an omitted ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __reduce__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


def _check_json(value: Any, where: str) -> None:
    """Raise ``TypeError``/``ValueError`` unless *value* is JSON data."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: non-finite float is not JSON")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item, where)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where}: object key must be str, not {type(key).__name__}")
            _check_json(item, where)
        return
    raise TypeError(f"{where}: unsupported JSON value type {type(value).__name__}")


def _unescape(token: str) -> str:
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1 : i + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise InvalidPatchError(f"invalid escape '~{nxt}' in pointer token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` is the whole document and returns ``()``.  Any other pointer must
    start with ``/``.
    """
    if not isinstance(path, str):
        raise InvalidPatchError(f"path must be str, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {path!r}")
    return tuple(_unescape(tok) for tok in path[1:].split("/"))


def _parse_index(token: str, allow_dash: bool) -> int | None:
    """Return the array index for *token*, or ``None`` for ``-`` when allowed."""
    if allow_dash and token == "-":
        return None
    if not _INDEX_RE.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r}")
    return int(token)


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    omitted (left as :data:`MISSING`) for ``remove``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise InvalidPatchError(f"op must be str, not {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPS:
            raise InvalidPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op in _VALUE_OPS:
            if self.value is MISSING:
                raise InvalidPatchError(f"op {self.op!r} requires a 'value'")
            try:
                _check_json(self.value, "value")
            except (TypeError, ValueError) as exc:
                raise InvalidPatchError(str(exc)) from None
        elif self.value is not MISSING:
            raise InvalidPatchError("op 'remove' must not have a 'value'")


def _operation_from_mapping(record: Any, index: int) -> PatchOperation:
    if not isinstance(record, Mapping):
        raise InvalidPatchError(f"operation {index} must be a mapping, not {type(record).__name__}")
    unknown = set(str(k) for k in record) - _OPERATION_KEYS
    if unknown:
        raise InvalidPatchError(f"operation {index} has unknown members {sorted(unknown)}")
    for key in ("op", "path"):
        if key not in record:
            raise InvalidPatchError(f"operation {index} is missing '{key}'")
    op = record["op"]
    path = record["path"]
    if not isinstance(op, str):
        raise InvalidPatchError(f"operation {index}: 'op' must be str")
    if not isinstance(path, str):
        raise InvalidPatchError(f"operation {index}: 'path' must be str")
    value = record["value"] if "value" in record else MISSING
    try:
        return PatchOperation(op=op, path=path, value=value)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"operation {index}: {exc}") from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch and return its operations as a tuple.

    *patch* must be a list or tuple of mappings (``{"op", "path", "value"}``)
    or of :class:`PatchOperation` objects.  An empty patch is valid.
    """
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Sequence):
        raise InvalidPatchError(f"patch must be a list of operations, not {type(patch).__name__}")
    operations: list[PatchOperation] = []
    for index, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            operations.append(record)
        else:
            operations.append(_operation_from_mapping(record, index))
    return tuple(operations)


def json_equal(left: Any, right: Any) -> bool:
    """JSON equality: booleans only equal booleans; numbers compare by value."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def _resolve(root: Any, tokens: Sequence[str]) -> Any:
    """Return the value at *tokens*; raise if any step is missing."""
    current = root
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplicationError(f"path not found: missing key {token!r}")
            current = current[token]
        elif isinstance(current, list):
            index = _parse_index(token, allow_dash=False)
            if index >= len(current):
                raise PatchApplicationError(f"path not found: index {index} out of range")
            current = current[index]
        else:
            raise PatchApplicationError(f"path not found: cannot descend into {type(current).__name__}")
    return current


def _apply_one(root: Any, operation: PatchOperation) -> Any:
    """Apply one operation to *root* (mutated in place) and return the new root."""
    tokens = parse_pointer(operation.path)
    op = operation.op

    if op == "test":
        target = _resolve(root, tokens)
        if not json_equal(target, operation.value):
            raise PatchApplicationError(f"test failed at {operation.path!r}")
        return root

    if not tokens:
        if op == "remove":
            raise PatchApplicationError("cannot remove the document root")
        return copy.deepcopy(operation.value)

    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]
    new_value = copy.deepcopy(operation.value)

    if isinstance(parent, dict):
        if op == "add":
            parent[key] = new_value
        elif key not in parent:
            raise PatchApplicationError(f"{op} target missing: key {key!r}")
        elif op == "replace":
            parent[key] = new_value
        else:
            del parent[key]
        return root

    if not isinstance(parent, list):
        raise PatchApplicationError(f"cannot {op} inside {type(parent).__name__}")

    if op == "add":
        index = _parse_index(key, allow_dash=True)
        if index is None:
            index = len(parent)
        if index > len(parent):
            raise PatchApplicationError(f"add index {index} out of range")
        parent.insert(index, new_value)
    else:
        index = _parse_index(key, allow_dash=False)
        if index >= len(parent):
            raise PatchApplicationError(f"{op} index {index} out of range")
        if op == "replace":
            parent[index] = new_value
        else:
            del parent[index]
    return root


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a patched deep copy of *document*; *document* is never modified.

    Operations run in order.  If any operation fails, the error propagates and
    no partial result escapes, so the caller's document stays unchanged.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for operation in operations:
        result = _apply_one(result, operation)
    return result
