"""RFC 6902 JSON Patch subset (variant d30b-093): ``add``, ``remove``, ``replace``, ``test``.

``apply_patch`` never mutates its inputs.  It works on a deep copy of the
document and returns the patched copy only when every operation succeeds; on
any failure a :class:`PatchError` is raised and the caller's document is left
untouched (atomic rollback).

Pointers follow RFC 6901: ``""`` addresses the whole document, otherwise the
pointer is ``/``-separated reference tokens with ``~1`` meaning ``/`` and
``~0`` meaning ``~``.  Array indices must be canonical decimal integers
(no leading zeros, no signs); ``-`` addresses the end of an array and is only
valid for ``add``.

Errors:

* :class:`TypeError` - an argument or a value has a Python type that is not
  JSON-compatible (or the patch container is not a list/tuple).
* :class:`PatchError` (a ``ValueError``) - a malformed operation record, an
  invalid pointer, an unsupported operation, or an operation that cannot be
  applied (missing target, out-of-range index, failed ``test``).

Only the standard library is used.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Final, Sequence

__all__ = [
    "SUPPORTED_OPS",
    "PatchError",
    "PatchOperation",
    "apply_patch",
    "parse_operation",
    "parse_pointer",
]

SUPPORTED_OPS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_OPS_REQUIRING_VALUE: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_RECORD_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_MAX_DEPTH: Final[int] = 512


class _Missing:
    """Sentinel type for an absent ``value`` member."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"

    def __reduce__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


class PatchError(ValueError):
    """Raised for malformed patches and for operations that cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """A validated JSON Patch operation.

    ``value`` is :data:`MISSING` for ``remove`` and is a JSON-compatible value
    otherwise.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise PatchError(f"op must be a string, not {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPS:
            raise PatchError(f"unsupported op: {self.op!r}")
        if not isinstance(self.path, str):
            raise PatchError(f"path must be a string, not {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op in _OPS_REQUIRING_VALUE:
            if self.value is MISSING:
                raise PatchError(f"op {self.op!r} requires a value")
            _check_json(self.value)
        elif self.value is not MISSING:
            raise PatchError("op 'remove' must not have a value")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 JSON pointer."""
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a string, not {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"invalid pointer {pointer!r}: must be empty or start with '/'")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        i = 0
        out: list[str] = []
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                if i + 1 >= len(raw) or raw[i + 1] not in "01":
                    raise PatchError(f"invalid escape in pointer {pointer!r}")
                out.append("/" if raw[i + 1] == "1" else "~")
                i += 2
            else:
                out.append(ch)
                i += 1
        tokens.append("".join(out))
    return tokens


def parse_operation(record: Any) -> PatchOperation:
    """Validate one patch record (a dict) and return it as a :class:`PatchOperation`."""
    if not isinstance(record, dict):
        raise PatchError(f"patch operation must be an object, not {type(record).__name__}")
    for key in record:
        if not isinstance(key, str):
            raise PatchError("operation member names must be strings")
    unknown = set(record) - _RECORD_KEYS
    if unknown:
        raise PatchError(f"unknown operation member(s): {sorted(unknown)!r}")
    if "op" not in record:
        raise PatchError("operation is missing 'op'")
    if "path" not in record:
        raise PatchError("operation is missing 'path'")
    op = record["op"]
    if not isinstance(op, str):
        raise PatchError(f"op must be a string, not {type(op).__name__}")
    if op not in SUPPORTED_OPS:
        raise PatchError(f"unsupported op: {op!r}")
    value = record["value"] if "value" in record else MISSING
    return PatchOperation(op=op, path=record["path"], value=value)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply a JSON Patch to ``document`` and return the new document.

    ``patch`` must be a list or tuple of operation objects (dicts or
    :class:`PatchOperation` instances).  The input document and patch are not
    modified.  If any operation fails, :class:`PatchError` is raised and no
    partial result is returned.
    """
    if not isinstance(patch, (list, tuple)):
        raise TypeError(f"patch must be a list, not {type(patch).__name__}")
    _check_json(document)
    operations = [
        item if isinstance(item, PatchOperation) else parse_operation(item)
        for item in patch
    ]
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            working = _apply_one(working, operation)
        except PatchError as exc:
            raise PatchError(f"operation {index} ({operation.op} {operation.path!r}): {exc}") from None
    return working


def _apply_one(doc: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    if operation.op == "test":
        target = _resolve(doc, tokens)
        if not _json_equal(target, operation.value):
            raise PatchError("test failed: value differs")
        return doc
    if not tokens:
        if operation.op == "remove":
            raise PatchError("cannot remove the whole document")
        return copy.deepcopy(operation.value)
    parent = _resolve(doc, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[key] = copy.deepcopy(operation.value)
        elif key not in parent:
            raise PatchError(f"no member {key!r} to {operation.op}")
        elif operation.op == "remove":
            del parent[key]
        else:
            parent[key] = copy.deepcopy(operation.value)
        return doc
    if not isinstance(parent, list):
        raise PatchError(f"cannot {operation.op} into a scalar parent")
    if operation.op == "add":
        if key == "-":
            index = len(parent)
        else:
            index = _array_index(key, len(parent), allow_end=True)
        parent.insert(index, copy.deepcopy(operation.value))
        return doc
    if key == "-":
        raise PatchError(f"'-' is not a valid index for {operation.op}")
    index = _array_index(key, len(parent), allow_end=False)
    if operation.op == "remove":
        del parent[index]
    else:
        parent[index] = copy.deepcopy(operation.value)
    return doc


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    if len(token) > 18:  # far beyond any possible list length; avoids huge int parsing
        raise PatchError(f"array index {token!r} out of range")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range (length {length})")
    return index


def _resolve(doc: Any, tokens: list[str]) -> Any:
    current = doc
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchError(f"path not found at member {token!r}")
            current = current[token]
        elif isinstance(current, list):
            if token == "-":
                raise PatchError("'-' cannot be traversed")
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise PatchError(f"cannot traverse into scalar at {token!r}")
    return current


def _check_json(value: Any, _stack: frozenset[int] = frozenset(), _depth: int = 0) -> None:
    """Raise TypeError/ValueError unless ``value`` is JSON-compatible and acyclic."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float is not JSON-compatible")
        return
    if isinstance(value, (list, dict)):
        if _depth > _MAX_DEPTH:
            raise ValueError("value nested too deeply")
        if id(value) in _stack:
            raise ValueError("cyclic value is not JSON-compatible")
        stack = _stack | {id(value)}
        if isinstance(value, list):
            for item in value:
                _check_json(item, stack, _depth + 1)
        else:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"object keys must be strings, not {type(key).__name__}")
                _check_json(item, stack, _depth + 1)
        return
    raise TypeError(f"value of type {type(value).__name__} is not JSON-compatible")


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and not math.isfinite(a):
            return False
        if isinstance(b, float) and not math.isfinite(b):
            return False
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return False
