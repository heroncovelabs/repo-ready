"""RFC 6902 JSON Patch subset (variant d30b-133) with atomic application.

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
``move`` and ``copy`` are rejected as unsupported.  Paths are JSON Pointers
(RFC 6901).

Public API
----------
``PatchOperation``
    Frozen dataclass describing one validated operation.  ``value`` is
    :data:`UNSET` for ``remove`` operations.
``parse_pointer(path) -> tuple[str, ...]``
    Split a JSON Pointer into unescaped reference tokens.
``parse_patch(patch) -> tuple[PatchOperation, ...]``
    Validate a patch document (a list of operation objects) strictly.
``apply_patch(document, patch) -> Any``
    Apply a patch and return a new document.  The input document is never
    modified.  Application is atomic: if any operation fails, a
    :class:`JsonPatchApplyError` is raised and no partial result is returned.

Errors
------
``JsonPatchError`` (a ``ValueError``) is the base class.
``JsonPatchFormatError`` is raised for malformed patches, pointers, or
documents (wrong types, non-finite numbers, non-string keys, excessive
nesting, unknown members, invalid operation names).
``JsonPatchApplyError`` is raised when a well-formed operation cannot be
applied (missing target, index out of range, failed ``test``).

Values are JSON data: ``None``, ``bool``, ``int``, finite ``float``, ``str``,
``list`` and ``dict`` with string keys.  Tuples and other types are rejected.
Equality for ``test`` is JSON equality: ``true`` never equals ``1`` and
``1`` equals ``1.0``.

Only the Python standard library is used; behavior is deterministic.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "SUPPORTED_OPS",
    "UNSET",
    "JsonPatchApplyError",
    "JsonPatchError",
    "JsonPatchFormatError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH = 200
SUPPORTED_OPS = ("add", "remove", "replace", "test")

_OP_MEMBERS = frozenset({"op", "path", "value"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Base class for all JSON Patch errors."""


class JsonPatchFormatError(JsonPatchError):
    """A patch, pointer or document is malformed."""


class JsonPatchApplyError(JsonPatchError):
    """A well-formed operation could not be applied to the document."""


class _Unset:
    """Sentinel type marking an absent ``value`` member."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``tokens`` holds the unescaped reference tokens of ``path``; ``value`` is
    :data:`UNSET` when the operation carries no value (``remove``).
    """

    op: str
    path: str
    value: Any = UNSET

    @property
    def tokens(self) -> tuple[str, ...]:
        return parse_pointer(self.path)


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------


def _check_json_value(value: Any, where: str, depth: int = 0) -> None:
    """Raise :class:`JsonPatchFormatError` unless ``value`` is JSON data."""
    if depth > MAX_DEPTH:
        raise JsonPatchFormatError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchFormatError(f"{where}: non-finite float")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, f"{where}[{index}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchFormatError(
                    f"{where}: object key {key!r} is not a string"
                )
            _check_json_value(item, f"{where}.{key}", depth + 1)
        return
    raise JsonPatchFormatError(
        f"{where}: unsupported type {type(value).__name__}"
    )


def _json_equal(left: Any, right: Any) -> bool:
    """Compare two validated JSON values with JSON semantics."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left is right
    if left is None or right is None:
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            return False
        return all(_json_equal(left[k], right[k]) for k in left)
    return False


def _check_pointer_text(path: Any, where: str) -> str:
    if type(path) is not str:
        raise JsonPatchFormatError(f"{where}: path must be a string")
    if path != "" and not path.startswith("/"):
        raise JsonPatchFormatError(f"{where}: path must be empty or start with '/'")
    return path


def parse_pointer(path: str) -> tuple[str, ...]:
    """Return the unescaped reference tokens of a JSON Pointer.

    ``""`` denotes the whole document and yields ``()``.  ``~1`` decodes to
    ``/`` and ``~0`` to ``~``; any other ``~`` escape is an error.
    """
    _check_pointer_text(path, "pointer")
    if path == "":
        return ()
    tokens = []
    for raw in path[1:].split("/"):
        if "~" in raw:
            chars = []
            i = 0
            while i < len(raw):
                ch = raw[i]
                if ch == "~":
                    nxt = raw[i + 1 : i + 2]
                    if nxt == "0":
                        chars.append("~")
                    elif nxt == "1":
                        chars.append("/")
                    else:
                        raise JsonPatchFormatError(
                            f"pointer {path!r}: invalid escape '~{nxt}'"
                        )
                    i += 2
                else:
                    chars.append(ch)
                    i += 1
            tokens.append("".join(chars))
        else:
            tokens.append(raw)
    return tuple(tokens)


def _parse_operation(entry: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(entry, dict):
        raise JsonPatchFormatError(f"{where}: must be an object")
    for key in entry:
        if type(key) is not str:
            raise JsonPatchFormatError(f"{where}: member name is not a string")
    unknown = set(entry) - _OP_MEMBERS
    if unknown:
        raise JsonPatchFormatError(
            f"{where}: unknown member(s) {', '.join(sorted(unknown))}"
        )
    if "op" not in entry or "path" not in entry:
        raise JsonPatchFormatError(f"{where}: 'op' and 'path' are required")
    op = entry["op"]
    if type(op) is not str:
        raise JsonPatchFormatError(f"{where}: 'op' must be a string")
    if op not in SUPPORTED_OPS:
        raise JsonPatchFormatError(f"{where}: unsupported op {op!r}")
    path = _check_pointer_text(entry["path"], where)
    parse_pointer(path)  # validates escapes
    if op == "remove":
        if "value" in entry:
            raise JsonPatchFormatError(f"{where}: 'remove' takes no value")
        return PatchOperation(op=op, path=path)
    if "value" not in entry:
        raise JsonPatchFormatError(f"{where}: '{op}' requires a value")
    value = entry["value"]
    _check_json_value(value, f"{where}.value")
    return PatchOperation(op=op, path=path, value=value)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch document and return its operations in order.

    The patch must be a list (or tuple) of operation objects.  An empty patch
    is valid and yields an empty tuple.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchFormatError("patch must be a list of operations")
    return tuple(_parse_operation(entry, i) for i, entry in enumerate(patch))


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------


def _resolve_container(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    """Return the value addressed by ``tokens`` or raise JsonPatchApplyError."""
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchApplyError(
                    f"path {path!r}: member {token!r} not found"
                )
            current = current[token]
        elif isinstance(current, list):
            if not _INDEX_RE.fullmatch(token):
                raise JsonPatchApplyError(
                    f"path {path!r}: invalid array index {token!r}"
                )
            position = int(token)
            if position >= len(current):
                raise JsonPatchApplyError(
                    f"path {path!r}: index {position} out of range"
                )
            current = current[position]
        else:
            raise JsonPatchApplyError(
                f"path {path!r}: cannot descend into scalar at depth {depth}"
            )
    return current


def _apply_add(document: Any, op: PatchOperation) -> Any:
    tokens = op.tokens
    if not tokens:
        return copy.deepcopy(op.value)
    parent = _resolve_container(document, tokens[:-1], op.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = copy.deepcopy(op.value)
    elif isinstance(parent, list):
        if last == "-":
            parent.append(copy.deepcopy(op.value))
        elif not _INDEX_RE.fullmatch(last):
            raise JsonPatchApplyError(f"path {op.path!r}: invalid array index {last!r}")
        else:
            position = int(last)
            if position > len(parent):
                raise JsonPatchApplyError(
                    f"path {op.path!r}: index {position} out of range"
                )
            parent.insert(position, copy.deepcopy(op.value))
    else:
        raise JsonPatchApplyError(f"path {op.path!r}: parent is not a container")
    return document


def _apply_remove(document: Any, op: PatchOperation) -> Any:
    tokens = op.tokens
    if not tokens:
        raise JsonPatchApplyError("cannot remove the whole document")
    parent = _resolve_container(document, tokens[:-1], op.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchApplyError(f"path {op.path!r}: member {last!r} not found")
        del parent[last]
    elif isinstance(parent, list):
        if not _INDEX_RE.fullmatch(last) or int(last) >= len(parent):
            raise JsonPatchApplyError(f"path {op.path!r}: index {last!r} out of range")
        del parent[int(last)]
    else:
        raise JsonPatchApplyError(f"path {op.path!r}: parent is not a container")
    return document


def _apply_replace(document: Any, op: PatchOperation) -> Any:
    tokens = op.tokens
    if not tokens:
        return copy.deepcopy(op.value)
    parent = _resolve_container(document, tokens[:-1], op.path)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchApplyError(f"path {op.path!r}: member {last!r} not found")
        parent[last] = copy.deepcopy(op.value)
    elif isinstance(parent, list):
        if not _INDEX_RE.fullmatch(last) or int(last) >= len(parent):
            raise JsonPatchApplyError(f"path {op.path!r}: index {last!r} out of range")
        parent[int(last)] = copy.deepcopy(op.value)
    else:
        raise JsonPatchApplyError(f"path {op.path!r}: parent is not a container")
    return document


def _apply_test(document: Any, op: PatchOperation) -> Any:
    target = _resolve_container(document, op.tokens, op.path)
    if not _json_equal(target, op.value):
        raise JsonPatchApplyError(f"test failed at path {op.path!r}")
    return document


_HANDLERS = {
    "add": _apply_add,
    "remove": _apply_remove,
    "replace": _apply_replace,
    "test": _apply_test,
}


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the resulting document.

    The patch is validated completely before anything is applied.  Operations
    run in order on a private copy; the input ``document`` is never mutated,
    and on any failure the exception propagates with no partial result.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for op in operations:
        working = _HANDLERS[op.op](working, op)
    return working
